# 射手定位与同场球员库

## 输入与输出

每个事件需要视频标识、事件标识和视频内的粗略进球时间。Link Player 将窗口帧映射回原视频帧，并保存人物轨迹、投篮动作和球、篮筐及角色检测。Shot 在这些证据上输出射手轨迹 ID、来源帧区间、选择依据和输入校验值。

MOTIP 轨迹 ID 的作用域是当前视频窗口。球员身份限定在同一场比赛内，由球队和球衣号码共同确定。尚未获得充分证据的射手片段保留待复核。

## 选人与裁剪

1. 有穿筐观测支持时，以筐口时刻重锚定，再执行 Link Player 的球路、角色和动作排序。球接触证据来自实际检测帧。
2. 对弱提名检查篮筐前的局部球接触，要求候选轨迹的接触与动作证据一致。随后应用 `visual_contact_or_free_throw`。同轨球接触与稳定角色支持可触发补选。罚球回退要求唯一连续的 `scorer` 证据与同轨罚球动作支持。强球路提名优先保留。
3. `through-rim-precontact` 在选中轨迹的连续观测区间内取出手前和筐口附近帧。按遮挡、画面质量和疑似换人跳变进一步清洗。裁剪和跟踪观测均保留原视频帧号。

## 球员库

- 按球衣颜色估计球队，选取可读的躯干裁剪。EBQwen 在两组独立取样的画面上分别读号，两组输出一致且号码有效时形成号码锚点。号码以字符串保存，区分 `0` 与 `00`。
- SigLIP 生成外观向量。号码证据不足时，在同队已有档案内按外观距离和领先幅度匹配。证据不足、身份冲突或匹配不明确时进入待复核。
- KPR 可在冻结相同选人、裁剪和读号结果的条件下作为独立外观对照。

## 本地复现

按 [Link Player](link-player.md) 生成或复用证据。回放只读取该运行目录中的协议、跟踪、动作、球检测与基础提名。

```bash
python -m cli.shot_select \
  --link-run path/to/link-run \
  --output path/to/new-shot-links.json \
  --include-audit
```

离线评测入口为 `python -m cli.shot_m01 --help`。使用 `--cached-link-run` 指定原始缓存根目录，`--replayed-links` 指定选人清单，`--segment-policy through-rim-precontact` 指定裁剪方法，`--compare-ebqwen` 与 `--ebqwen-processor` 指定本地读号模型和处理器。精确的数据布局和各参数以入口代码为准。KPR 对照可用 `--cached-ebqwen-run` 固定读号结果。

先将预测和归档决定落盘，再读取人工标注计算各阶段指标。人工进球时间、轨迹、球队、号码和身份均留在评测侧。评测时分别统计选人命中、有效射手段、自动归档覆盖、已归档精度和端到端正确率，并为每个指标记录分母。

## 算法版本

- [`0c0ee373`](https://github.com/33613/basket_cut/commit/0c0ee3738b4176f7902405c23b421b5ea18d5558) 为 Link Player 基线。
- [`48384b7`](https://github.com/33613/basket_cut/commit/48384b71cae0a9306b26ffd20245ddf775944df4) 为 Shot 选人与重识别参考。
- [`1ef4d57`](https://github.com/33613/basket_cut/commit/1ef4d5720df61c249b7c9cd3ac1cdb961b216e34) 提供 KPR 确认门控对照。
