"""A reviewable top-1 track even when automatic attribution abstains.

The tiers are NOT comparable probabilities. A fallback never changes the
ranker's selected shooter, acceptance status, or accuracy denominator.
"""
from collections import defaultdict
import math


def recommend(result,event,source,tracks,actions,options,*,limit=5):
    from pipeline.player_link.evidence import SHOT_LABELS,track_segment
    by_track=defaultdict(list)
    for r in tracks:
        if r.video_id!=event['event_id']:
            raise ValueError('Proposal track belongs to another event')
        by_track[r.track_id].append(r)
    fps=source['fps']; offset=event['window_start_frame']
    before=event.get('goal_interval_end_s',event.get('goal_time_s',event.get('window_end_s')))
    if before is None:before=(event['window_end_frame_exclusive'])/fps
    start=event.get('goal_interval_start_s',before)-options.max_lookback_s
    result_rows=[]; used=set()

    def add(tid,basis,candidate=None):
        if tid is None or tid in used or tid not in by_track:return
        candidate=candidate or {}
        rows=sorted(by_track[tid],key=lambda r:r.frame_idx)
        preferred=[r for r in rows if start<=(r.frame_idx+offset)/fps<=before]
        available=preferred or rows
        wanted=candidate.get('peak_frame')
        peak=next((r for r in available if r.frame_idx==wanted),None)
        if peak is None:
            peak=max(available,key=lambda r:(r.det_score,r.frame_idx))
        times=[(r.frame_idx+offset)/fps for r in available]
        interval=candidate.get('action_interval_source_s') or [min(times),max(times)]
        seed=dict(candidate,track_id=tid,peak_frame=peak.frame_idx,action_interval_source_s=interval)
        # The bounded contiguous segment limits accidental reused-ID spans.
        span=track_segment(seed,tracks,fps,event,options)
        if basis=='selected_target' and result.get('trajectory'):
            span=result['trajectory']
        result_rows.append(dict(track_id=tid,track_uid=f"{event['event_id']}:T{tid:04d}",basis=basis,
            peak_frame=peak.frame_idx,peak_source_frame=offset+peak.frame_idx,
            peak_source_time_s=(offset+peak.frame_idx)/fps,trajectory=span,
            score=candidate.get('score'),observed_frames=len(rows),pre_goal_observation=bool(preferred),
            acceptance_status='selected' if basis=='selected_target' else 'proposal_only',
            verified=False))
        used.add(tid)

    primary=result.get('candidates',[])
    chosen=result.get('shooter_track_id')
    add(chosen,'selected_target',next((c for c in primary if c['track_id']==chosen),None))
    basis='ball_evidence' if result.get('ball_evidence_used') else 'action_evidence'
    for candidate in primary:add(candidate['track_id'],basis,candidate)
    for candidate in result.get('action_only_reference',{}).get('candidates',[]):
        add(candidate['track_id'],'action_reference',candidate)
    observed={(r.track_id,r.frame_idx) for r in tracks}
    weak=defaultdict(list)
    for action in actions:
        if action.get('video_id')!=event['event_id']:
            raise ValueError('Proposal action belongs to another event')
        tid,frame=int(action['track_id']),int(action['frame_idx'])
        time=(frame+offset)/fps
        if (tid,frame) not in observed or not start<=time<=before or action.get('proposal_frame_offset',0)!=0:
            continue
        for c in action.get('action_candidates',[])+action.get('selected_actions',[]):
            if c['label'] in SHOT_LABELS:
                score=float(c['score'])
                if not math.isfinite(score) or not 0<=score<=1:raise ValueError('Invalid proposal action score')
                weak[tid].append((score,frame,time))
    ranked=[]
    for tid,points in weak.items():
        best=max(points)
        ranked.append((best[0],best[1],tid,best[2]))
    for score,frame,tid,time in sorted(ranked,key=lambda r:(-r[0],-r[1],r[2])):
        add(tid,'weak_shot_action',dict(score=score,peak_frame=frame,action_interval_source_s=[time,time]))
    def visibility(tid):
        rows=by_track[tid]
        preferred=[r for r in rows if start<=(r.frame_idx+offset)/fps<=before]
        evidence=preferred or rows
        return (-bool(preferred),-len(evidence),-sum(r.det_score for r in evidence)/len(evidence),tid)
    for tid in sorted(by_track,key=visibility):add(tid,'visible_track_only')
    return dict(event_id=event['event_id'],track_id=result_rows[0]['track_id'] if result_rows else None,
        status='available' if result_rows else 'no_observed_person_track',
        candidates=result_rows[:limit],policy='review_candidate_tiers_v1',
        automatic_assignment_changed=False,accuracy_evaluated=False)


def attach(result,event,source,tracks,actions,options):
    proposal=recommend(result,event,source,tracks,actions,options)
    first=proposal['candidates'][0] if proposal['candidates'] else {}
    return dict(result,event_id=event['event_id'],video_id=event.get('video_id'),
        candidate_track_id=proposal['track_id'],candidate_status=proposal['status'],
        candidate_basis=first.get('basis'),candidate_trajectory=first.get('trajectory'),
        review_candidates=proposal['candidates'],candidate_policy=proposal['policy'])


def force_target(result,event,source,tracks,actions,options):
    """Closed-set top-1 decision. Weak evidence is an output, not abstention."""
    if result.get('event_id') not in (None,event['event_id']):
        raise ValueError('Target result belongs to another event')
    if result.get('decision_rule')=='forced_top1':
        if result.get('shooter_track_id') is not None and not any(r.track_id==result['shooter_track_id'] for r in tracks):
            raise ValueError('Forced target is absent from the cached tracks')
        return dict(result)
    result=attach(result,event,source,tracks,actions,options)
    previous=result.get('shooter_track_id')
    original_status=result.get('status')
    first=result['review_candidates'][0] if result['review_candidates'] else None
    result.update(original_shooter_track_id=previous,original_status=original_status,
        decision_rule='forced_top1',shooter_track_id=first['track_id'] if first else None,
        track_uid=first['track_uid'] if first else None,
        status='candidate' if previous is not None else 'forced_top1_target' if first else 'no_observed_person_track',
        selection_basis=first['basis'] if first else 'no_observed_person_track',
        requires_review=True,accuracy_evaluated=False)
    if first:result['trajectory']=first['trajectory']
    else:result.pop('trajectory',None)
    return result
