# CourtVision · 篮球射手定位与同场球员重识别

给定篮球比赛视频和粗略进球时刻，先定位每个事件的射手，再用该射手的连续轨迹建立或匹配同场球员档案。输出包含局部轨迹、来源帧、选人证据及身份归档或待复核决定。

## 方法

1. **提取证据。** MOTIP 生成逐帧人物轨迹，RF-DETR 检测球、篮筐和持球等角色，SlowFast 为人物轨迹提供投篮动作分数。三路证据使用同一原视频帧时钟。
2. **选出射手。** Link Player 按进筐球路、接触和离手、角色支持与动作证据排序。Shot 用实际观测到的筐口时刻重锚定，对弱提名补查局部球接触，再用 `visual_contact_or_free_throw` 核查同轨证据。其他球员的轨迹为选人和遮挡判断提供上下文。
3. **截取并清洗射手轨迹。** `through-rim-precontact` 在连续轨迹内扩展取样范围，覆盖出手前至进筐附近的可见帧。清洗阶段处理疑似轨迹跳变、遮挡和低质量画面。
4. **建库与匹配。** 按球衣颜色分队。EBQwen 对两组画面分别读号，只有两组给出一致的有效号码时才建立强身份线索。SigLIP 在同队档案中进行外观匹配，使用距离和候选间隔过滤结果。证据不足时保留待复核。

身份键限定在同一场比赛内，由球队和号码共同确定。`0` 与 `00` 分别保留。

## 本地复现

- [Link Player](docs/link-player.md)说明视频、事件时间、三路模型输出及原始选人接口。
- [Shot 算法与回放](docs/shot-algorithm.md)说明选人策略、裁剪、双组读号、SigLIP 和 KPR 对照，以及预测与评测的边界。
- [环境与权重接口](docs/gpu.md)列出本地算法所需的依赖和模型文件。模型、视频、标注和推理输出由运行方在本地提供。

## 代码入口

| 路径 | 用途 |
| --- | --- |
| `cli/link_player.py`、`pipeline/player_link/` | 生成或复用人物、球路和动作证据，输出基础提名 |
| `cli/shot_select.py`、`reid_light/shot_nomination.py` | 从已保存的证据生成 Shot 提名 |
| `reid_light/`、`configs/shot_reid.yaml` | 射手轨迹清洗、分队、读号、外观匹配和图库归档 |
| `cli/shot_m01.py`、`reid_light/eval/` | 本地离线复现与评测方法 |

算法参考由 Link Player 的 `0c0ee373` 和 Shot 的 `48384b7` 组成。`1ef4d57` 提供 KPR 确认门控对照。

## 独立评测入口

BARD/E-BARD 的数据读取、划分及模块复现见 [ReID Notebook](notebooks/reid_light_full_pipeline.ipynb)。[SportsMOT](docs/sportsmot.md)、[TeamTrack](docs/teamtrack.md)、[TrackID](docs/trackid.md) 和 [TCEI](docs/tcei.md) 提供独立的追踪评测方法。
