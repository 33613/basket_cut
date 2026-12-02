"""Notebook controls for reviewing one BARD tracklet against the original video."""

from __future__ import annotations

from collections import Counter
from html import escape
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2


def _checked_frame(video_path: Path, frame_idx: int):
    capture = cv2.VideoCapture(str(video_path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = capture.read()
        return frame if ok else None
    finally:
        capture.release()


def _mark_track(frame, bbox):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    p1 = (max(0, x1), max(0, y1))
    p2 = (min(w - 1, x2), min(h - 1, y2))
    if p2[0] > p1[0] and p2[1] > p1[1]:
        cv2.rectangle(frame, p1, p2, (0, 0, 0), 5)
        cv2.rectangle(frame, p1, p2, (64, 255, 255), 2)


def _jpeg(frame, *, rgb: bool = False) -> bytes:
    if frame is None or frame.size == 0:
        return b""
    if rgb:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 94])
    return data.tobytes() if ok else b""


def _track_replay(video_path: Path, tracklet, frame_idx: int) -> bytes:
    """Return a short H.264 replay around the selected source frame."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("当前运行时缺少 FFmpeg，可继续逐帧查看原视频画面。")

    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError("原视频无法打开。")
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        start = max(0, frame_idx - round(2 * fps))
        stop = frame_idx + round(2 * fps)
        capture.set(cv2.CAP_PROP_POS_FRAMES, start)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("原视频无法读取所选时段。")

        h, w = frame.shape[:2]
        scale = min(1.0, 960 / w)
        size = (max(2, int(w * scale) // 2 * 2), max(2, int(h * scale) // 2 * 2))
        by_frame = {o.frame_idx: o.bbox_xyxy for o in tracklet.observations}
        with TemporaryDirectory() as folder:
            output = Path(folder) / "replay.mp4"
            command = [
                ffmpeg, "-loglevel", "error", "-nostdin", "-f", "rawvideo",
                "-pixel_format", "bgr24", "-video_size", f"{size[0]}x{size[1]}",
                "-framerate", str(fps), "-i", "-", "-an", "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-preset", "ultrafast", "-crf", "23",
                "-movflags", "+faststart", str(output),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL) as encoder:
                try:
                    for index in range(start, stop + 1):
                        if not ok:
                            break
                        box = by_frame.get(index)
                        if box is None and index - 1 in by_frame and index + 1 in by_frame:
                            # Fill a single skipped frame from stride-2 tracking.
                            box = tuple((a + b) / 2 for a, b in zip(by_frame[index - 1], by_frame[index + 1]))
                        if box is not None:
                            _mark_track(frame, box)
                        encoder.stdin.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA).tobytes())
                        ok, frame = capture.read()
                except BrokenPipeError:
                    pass
                finally:
                    try:
                        encoder.stdin.close()
                    except BrokenPipeError:
                        pass
                if encoder.wait() or not output.is_file():
                    raise RuntimeError("回放编码失败，可继续逐帧查看原视频画面。")
            return output.read_bytes()
    finally:
        capture.release()


def build_scorer_review(pipe, gallery, selected_clips, report_path, scorer_clip_ids, *, live_report=None):
    """Build a pending-track review panel with source imagery and explicit confirmation."""
    import ipywidgets as widgets

    videos = {clip.clip_id: Path(clip.video_path) for clip in selected_clips}
    scorer_clip_ids = tuple(scorer_clip_ids)
    cluster_picker = widgets.Dropdown(description="待审簇", layout=widgets.Layout(width="360px"))
    track_picker = widgets.Dropdown(description="轨迹", layout=widgets.Layout(width="360px"))
    frame_picker = widgets.Dropdown(description="观察帧", layout=widgets.Layout(width="360px"))
    track_info = widgets.HTML()
    frame_info = widgets.HTML()
    message = widgets.HTML()
    whole = widgets.Image(format="jpeg", layout=widgets.Layout(width="100%", max_width="960px"))
    body = widgets.Image(format="jpeg", layout=widgets.Layout(width="260px", max_width="100%"))
    torso = widgets.Image(format="jpeg", layout=widgets.Layout(width="260px", max_width="100%"))
    video = widgets.Video(format="mp4", autoplay=False, loop=False, layout=widgets.Layout(display="none", width="100%", max_width="960px"))
    replay = widgets.Button(description="加载带框回放")
    team_options = [("请选择队伍", None)]
    for team_id in (0, 1):
        colors = Counter(
            p.color_name for p in gallery.teams.values()
            if p.team_id == team_id and not p.is_referee and p.color_name != "unknown"
        )
        suffix = f" · {colors.most_common(1)[0][0]}" if colors else ""
        team_options.append((f"Team {team_id}{suffix}", team_id))
    team = widgets.Dropdown(options=team_options, description="队伍", layout=widgets.Layout(width="225px"))
    number = widgets.Text(description="球衣号", placeholder="例如 8 或 00", layout=widgets.Layout(width="195px"))
    confirm = widgets.Button(description="仅确认当前轨迹", button_style="success")
    exclude = widgets.Button(description="标记非球员")
    retry_save = widgets.Button(description="重新保存报告", layout=widgets.Layout(display="none"))

    from reid_light.review_model import EBARDReviewModel
    reviewer = EBARDReviewModel()
    read_number = widgets.Button(description="EBQwen 读号")
    verify_role = widgets.Button(description="EBQwen 辨认裁判")
    opinion = widgets.HTML()
    model_cache = {}
    reference_views = widgets.HBox(layout=widgets.Layout(flex_flow="row wrap"))
    mark_shooter = widgets.Button(description="将当前轨迹标记为射手")

    def note(text):
        message.value = escape(text)

    def row(*children):
        return widgets.HBox(children, layout=widgets.Layout(flex_flow="row wrap"))

    def selected():
        return gallery.tracklets.get(track_picker.value)

    def scorer_clusters():
        return sorted({
            d.pending_cluster_id for uid, d in gallery.decisions.items()
            if gallery.tracklets[uid].is_target_scorer and d.status == "pending_review" and d.pending_cluster_id
        })

    def show_frame(_=None):
        video.value = b""
        video.layout.display = "none"
        track = selected()
        index = frame_picker.value
        path = videos.get(track.clip_id) if track else None
        replay.disabled = path is None or index is None
        if track is None or index is None:
            whole.value = body.value = torso.value = b""
            frame_info.value = ""
            return
        obs = track.observations[index]
        frame = _checked_frame(path, obs.frame_idx) if path is not None else None
        if frame is not None:
            _mark_track(frame, obs.bbox_xyxy)
        whole.value = _jpeg(frame)
        body.value = _jpeg(obs.crop_rgb, rgb=True)
        torso.value = _jpeg(obs.torso_rgb, rgb=True)
        if obs.crop_rgb is None or not obs.crop_rgb.size:
            size = "无球员裁剪"
        else:
            h, w = obs.crop_rgb.shape[:2]
            size = f"全身裁剪原始尺寸 {w} × {h} px"
        context = "黄框为当前轨迹" if frame is not None else "无法读取原视频帧"
        frame_info.value = f"{obs.timestamp_s:.2f} s · 帧 {obs.frame_idx} · {size} · {context}"

    def show_track(_=None):
        track = selected()
        number.value = ""
        team.value = None
        reference_views.children = ()
        opinion.value = ""
        read_number.disabled = verify_role.disabled = track is None
        mark_shooter.disabled = track is None or track.is_target_scorer
        confirm.disabled = exclude.disabled = track is None or gallery.decisions[track.track_uid].status != "pending_review"
        if track is None:
            frame_picker.options = []
            track_info.value = "当前没有待审轨迹。"
            show_frame()
            return

        decision = gallery.decisions[track.track_uid]
        ocr = gallery.numbers.get(track.track_uid)
        ocr_guess = max(ocr.posterior, key=ocr.posterior.get) if ocr and ocr.posterior else None
        readings = {
            reading.frame_idx: reading.weight * reading.top_prob
            for reading in ocr.frame_readings
            if reading.weight > 0 and reading.top_number == ocr_guess
        } if ocr_guess is not None else {}
        candidates = ", ".join(
            f"{gallery.profiles[pid].color_name} #{gallery.profiles[pid].jersey_number} ({dist:.3f})"
            for pid, dist in decision.candidate_rankings[:3] if pid in gallery.profiles
        )
        track_info.value = (
            f"<b>{escape(track.track_uid)}</b>"
            + (" · 出手时段双手偏低，请回看动作" if track.metadata.get("release_pose") == "both_wrists_low" else "")
            + (" · 位置提示可能为裁判或场边人员，请回看原视频" if track.metadata.get("review_referee") else "")
            + (f" · 读号候选 #{escape(ocr_guess)}（{len(readings)} 帧支持）" if readings else "")
            + (f" · 外观候选 {escape(candidates)}" if candidates else "")
        )
        reference_cards = []
        for pid, dist in decision.candidate_rankings[:3]:
            profile = gallery.profiles.get(pid)
            if profile is None or profile.best_thumbnail_rgb is None:
                continue
            image = widgets.Image(value=_jpeg(profile.best_thumbnail_rgb, rgb=True), format="jpeg",
                                  layout=widgets.Layout(width="150px", max_height="225px"))
            label = f"库内参考 · {profile.color_name} #{profile.jersey_number} · 距离 {dist:.3f}"
            reference_cards.append(widgets.VBox([widgets.HTML(escape(label)), image]))
        reference_views.children = tuple(reference_cards)
        indices = sorted(range(len(track.observations)), key=lambda i: track.observations[i].frame_idx)
        clean_frames = {o.frame_idx for o in track.clean_observations(fallback_to_all=False)}
        def evidence_rank(i):
            obs = track.observations[i]
            kps = obs.keypoints_xyc
            torso_visible = kps is not None and len(kps) >= 13 and all(kps[j, 2] >= 0.35 for j in (5, 6, 11, 12))
            return (obs.frame_idx in clean_frames, readings.get(obs.frame_idx, 0.0), torso_visible, obs.quality_score)

        best = max(indices, key=evidence_rank, default=None)
        score_frame = track.metadata.get("score_change_frame")
        if isinstance(cluster_picker.value, tuple) and score_frame is not None:
            fps = track.metadata.get("fps", 30)
            window = [i for i in indices if score_frame - 3*fps <= track.observations[i].frame_idx < score_frame]
            if window:
                best = max(window, key=evidence_rank)
            track_info.value += f" · 比分栏变化 {score_frame/fps:.2f} 秒，可回看之前的出手"
        bucket_count = min(len(indices), 3)
        recommended = {
            max(indices[k * len(indices) // bucket_count : (k + 1) * len(indices) // bucket_count], key=evidence_rank)
            for k in range(bucket_count)
        }
        frame_picker.unobserve(show_frame, names="value")
        frame_picker.options = [
            (
                f"{'★ ' if i in recommended else ''}{track.observations[i].timestamp_s:.2f} s"
                f" · 帧 {track.observations[i].frame_idx}", i,
            )
            for i in indices
        ]
        frame_picker.value = best
        frame_picker.observe(show_frame, names="value")
        show_frame()

    def show_cluster(_=None):
        members = gallery.pending_clusters.get(cluster_picker.value, [])
        if isinstance(cluster_picker.value, tuple):
            _, clip_id = cluster_picker.value
            members = [uid for uid, t in gallery.tracklets.items() if t.clip_id == clip_id
                       and gallery.decisions[uid].status != "referee_filtered"]
        ordered = sorted(members, key=lambda uid: (not gallery.tracklets[uid].is_target_scorer, uid))
        track_picker.unobserve(show_track, names="value")
        track_picker.options = [
            (f"{'候选射手 · ' if gallery.tracklets[uid].is_target_scorer else ''}{uid}", uid)
            for uid in ordered
        ]
        track_picker.value = ordered[0] if ordered else None
        track_picker.observe(show_track, names="value")
        show_track()

    def refresh_clusters(preferred=None):
        scorer_ids = set(scorer_clusters())
        cluster_ids = sorted(gallery.pending_clusters, key=lambda cid: (
            cid not in scorer_ids, -len(gallery.pending_clusters[cid]), cid,
        ))
        cluster_picker.unobserve(show_cluster, names="value")
        assigned = {t.clip_id for t in gallery.tracklets.values() if t.is_target_scorer}
        clip_options = [(("复查片段" if clip in assigned else "待定位射手") + f" · {clip}", ("clip", clip))
                        for clip in scorer_clip_ids]
        options = [
            (f"{'射手待审 · ' if cid in scorer_ids else ''}{cid} · {len(gallery.pending_clusters[cid])} 条", cid)
            for cid in cluster_ids
        ] + clip_options
        cluster_picker.options = options
        values = [v for _, v in options]
        cluster_picker.value = preferred if preferred in values else next(iter(values), None)
        cluster_picker.observe(show_cluster, names="value")
        show_cluster()

    def play(_):
        track = selected()
        if track is None or frame_picker.value is None:
            return
        path = videos.get(track.clip_id)
        if path is None:
            return
        replay.disabled = True
        try:
            video.value = _track_replay(path, track, track.observations[frame_picker.value].frame_idx)
            video.layout.display = ""
            note("回放已就绪，点击播放器播放。黄框标出当前轨迹，并补齐隔帧跟踪跳过的单帧。")
        except (OSError, RuntimeError) as exc:
            note(str(exc))
        finally:
            replay.disabled = False

    def save_report(_=None):
        try:
            saved = pipe.export_gallery_report(gallery, report_path, scorer_clip_ids=scorer_clip_ids)
        except OSError as exc:
            retry_save.layout.display = ""
            note(f"确认已记录，报告保存失败，可重试。{exc}")
            return False
        if live_report is not None:
            live_report.update(saved)
        retry_save.layout.display = "none"
        note("建库报告已保存。")
        return True

    def assign(_):
        track = selected()
        if track is None or team.value is None or not number.value.strip():
            note("请先选队伍并填写球衣号。看不清时可保留待审。")
            return
        try:
            gallery.assign_manual(
                track.track_uid, team_id=team.value, jersey_number=number.value, cascade_rematch=False,
            )
        except (KeyError, ValueError) as exc:
            note(str(exc))
            return
        refresh_clusters(cluster_picker.value)
        if save_report():
            note(f"已确认 {track.track_uid}，并保存建库报告。")

    def select_shooter(_):
        track = selected()
        if track is None:
            return
        for candidate in gallery.tracklets.values():
            if candidate.clip_id == track.clip_id:
                candidate.is_target_scorer = candidate.track_uid == track.track_uid
        refresh_clusters(("clip", track.clip_id))
        if save_report():
            note(f"已将 {track.track_uid} 标记为此片段的射手。")

    def exclude_non_player(_):
        track = selected()
        if track is None:
            return
        try:
            gallery.mark_pending_non_player(track.track_uid)
        except (KeyError, ValueError) as exc:
            note(str(exc))
            return
        refresh_clusters(cluster_picker.value)
        if save_report():
            note(f"已把 {track.track_uid} 标记为非球员。")

    def model_opinion(task):
        track = selected()
        if track is None:
            return
        key = (track.track_uid, task)
        try:
            if key not in model_cache:
                model_cache[key] = reviewer.predict(track, task)
            answer = model_cache[key]
            if task == "number" and answer is not None:
                answer = f"#{answer}"
            opinion.value = "EBQwen 参考判断 · " + escape(answer or "无法判定")
        except (OSError, RuntimeError, ImportError, ValueError) as exc:
            opinion.value = "模型复核未完成 · " + escape(str(exc))

    read_number.on_click(lambda _: model_opinion("number"))
    verify_role.on_click(lambda _: model_opinion("role"))
    mark_shooter.on_click(select_shooter)
    frame_picker.observe(show_frame, names="value")
    track_picker.observe(show_track, names="value")
    cluster_picker.observe(show_cluster, names="value")
    replay.on_click(play)
    confirm.on_click(assign)
    exclude.on_click(exclude_non_player)
    retry_save.on_click(save_report)
    refresh_clusters()
    crops = row(
        widgets.VBox([widgets.HTML("全身特写"), body]),
        widgets.VBox([widgets.HTML("球衣区域"), torso]),
    )
    return widgets.VBox([
        widgets.HTML("选中轨迹后可切换原视频帧或加载回放。看不清身份时可保留待审。"),
        row(cluster_picker, track_picker),
        track_info,
        row(frame_picker, replay),
        frame_info,
        whole,
        crops,
        video,
        row(team, number, confirm, exclude, retry_save),
        reference_views,
        row(mark_shooter, read_number, verify_role),
        opinion,
        message,
    ])
