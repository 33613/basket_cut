# 单卡 GPU 算法环境与验证

本页列出运行算法所需的模型环境与文件。MOTIP 算子编译示例使用计算能力 8.9，其他 GPU 按实际架构调整。

## 1. 系统与控制环境

准备 NVIDIA 驱动、与编译环境匹配的 CUDA toolkit（包含 `nvcc`）、C/C++ 编译器、Conda 和 ffmpeg。PyTorch 的 CUDA wheel 只带运行库，不能代替 MOTIP 自定义算子编译需要的 toolkit。

```bash
nvidia-smi
nvcc --version
ffmpeg -version
# 在仓库根目录执行；控制环境推荐 Python 3.10 或 3.11。
bash tools/setup_control.sh
```

可按模型隔离 Python 环境，避免 MMCV、KPR 和 Transformers 的依赖冲突。KPR 环境用于外观对照。

## 2. MOTIP

依据 [仓库上游安装说明](../MOTIP/docs/INSTALL.md)：

```bash
conda create -n basket-motip python=3.12 -y
conda install -n basket-motip pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia -y
conda run -n basket-motip python -m pip install 'numpy<2' pyyaml tqdm matplotlib scipy pandas wandb accelerate einops opencv-python-headless
# 确认 CUDA_HOME 指向与 PyTorch 12.1 匹配的 toolkit，nvcc 可用。
# 从仓库根目录进入算子目录；4090 的 compute capability 为 8.9。
cd MOTIP/models/ops
TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4 conda run -n basket-motip python setup.py build install
conda run -n basket-motip python test.py
cd ../../..
```

从 [MOTIP 模型说明](../MOTIP/docs/MODEL_ZOO.md) 获取适配当前源码的 SportsMOT 权重，保存为 `runtime/models/motip/r50_deformable_detr_motip_sportsmot.pth`。使用上游可信权重，不修改预期校验值或关闭 TLS。

## 3. KPR

从官方仓库安装，目录 `KPR/` 已被 Git 忽略：

```bash
git clone https://github.com/VlSomers/keypoint_promptable_reidentification.git KPR
```

遵循 KPR 检出版本 README 中的 Installation。上游基线是 Python 3.10、PyTorch 1.13、torchvision 0.14、CUDA 11.7；该环境与 MOTIP 和 Qwen 隔离。先检查所选 PyTorch 在机器上能实际执行 CUDA 操作；若需要换用较新 CUDA/PyTorch 组合，必须重新验证 KPR，不能仅凭 import 成功认定兼容。

```bash
conda create -n basket-kpr python=3.10 pytorch==1.13.0 torchvision==0.14.0 pytorch-cuda=11.7 -c pytorch -c nvidia -y
conda run -n basket-kpr python -m pip install 'numpy<2' 'Cython<3'
# 安装时保持 numpy<2，避免旧 PyTorch 与 NumPy 2 ABI 不兼容。
mkdir -p runtime
printf 'numpy<2\nCython<3\ntorch==1.13.0\ntorchvision==0.14.0\nmonai<1.4\n' > runtime/kpr-constraints.txt
conda run -n basket-kpr python -m pip install -c runtime/kpr-constraints.txt -r KPR/requirements.txt
cd KPR
conda run -n basket-kpr python setup.py develop
cd ..
```

约束文件保存在忽略的 `runtime/`；不要提交本地安装产物。KPR 的上游依赖未完整锁定，若安装后版本发生冲突，按照其安装说明诊断，并保留可工作的版本清单。

下载项目原有的多数据集权重并验证已知 SHA-256：

```bash
.venv/bin/python -m pip install 'huggingface_hub>=0.25,<1'
.venv/bin/python -m cli.download_kpr --output-dir runtime/models/kpr
```

默认不使用关键点提示。没有外部关键点时，不需要额外部署姿态网络。

## 4. SlowFast / MMAction2

保留当前 MultiSports 配置，必须安装带 CUDA 算子的 **mmcv**，不是 `mmcv-lite`。当前 MMAction2 要求 `mmcv<2.2`、`mmengine<1`；动作检测还需要 MMDetection。

以下是隔离环境的安装起点，需在 GPU 机器验证算子和权重加载：

```bash
conda create -n basket-action python=3.10 -y
conda run -n basket-action python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
conda run -n basket-action python -m pip install 'numpy<2' 'mmengine>=0.7.1,<1' 'mmcv==2.1.0' --only-binary=mmcv -f https://download.openmmlab.com/mmcv/dist/cu118/torch2.1/index.html
conda run -n basket-action python -m pip install 'mmdet>=3.1,<3.3' decord einops matplotlib opencv-python-headless Pillow scipy
conda run -n basket-action python -m pip install --no-deps -e MMAction2
```

如果没有匹配的 MMCV wheel，安装会明确失败；根据 [MMAction2 安装说明](../MMAction2/docs/en/get_started/installation.md)选择支持的组合或在匹配 toolkit 下编译，不替换为没有算子的包。

从 [SlowFast MultiSports 模型说明](../MMAction2/configs/detection/slowfast/README.md) 获取相应动作检测权重，保存为 `runtime/models/action/slowfast_multisports.pth`。不是仅有 Kinetics 预训练的动作分类权重。

## 5. RF-DETR 与射手重识别

- RF-DETR 的 Python 依赖见 [requirements-ball.txt](../requirements-ball.txt)。将篮球检测权重通过 `--ball-checkpoint` 传给 [Link Player](link-player.md)。独立解释器由 `--ball-python` 指定。
- 重识别依赖见 [requirements-shot.txt](../requirements-shot.txt)，需配套可运行的 PyTorch。运行方本地提供 SigLIP、可读性模型、号码识别模型和配置所需权重。EBQwen 双组读号需要 EBQwen 权重与对应的 Qwen2.5-VL 处理器，参数见 [Shot 回放](shot-algorithm.md)。

## 6. 本地运行参数

[环境变量示例](../.env.example)用于指定算法资源目录。MOTIP 和 SlowFast 可分别使用 `BASKET_MOTIP_PYTHON` 和 `BASKET_ACTION_PYTHON` 指定解释器。权重和动作配置可通过 `BASKET_MOTIP_CHECKPOINT`、`BASKET_ACTION_CHECKPOINT` 和 `BASKET_ACTION_CONFIG` 指定。将这些路径保存在本地环境或忽略的 `.env` 中。

先使用一个事件检查 [Link Player](link-player.md) 的时间对齐、球路、人物轨迹与动作输出，再运行 Shot 选人与重识别。CPU 自检覆盖协议和模拟输入，实际权重加载与 GPU 推理需在对应的模型环境中验证。
