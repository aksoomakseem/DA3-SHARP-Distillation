# DA3-SHARP-Distillation

给定一张照片与相机信息，DA3 生成一组三维高斯，再从相邻位置渲染图像。我们用 SHARP 的渲染结果和 Hypersim 多视角真值共同监督，只训练 DA3 原生高斯头。**推理只需要官方 DA3 和第 6 轮高斯头，无需 SHARP、Hypersim、教师缓存或目标图。**

[方法和训练代码导读](docs/training.md) · [相机和推理说明](docs/inference.md) · [第三方许可](THIRD_PARTY_NOTICES.md)

### 先跑一张自己的照片

以下命令在仓库根目录执行。私有仓库的成员可从仓库页面复制克隆地址。请使用自己的 GitHub 账号，不要把访问令牌写入代码或配置。准备一张横向室内照片，保存为本机的 `photo.jpg`，也可以传入自己的文件名。仓库不附带图片。

**1. 创建环境。** 建议用 Linux、Python 3.12 和一个干净环境。以下是 CPU 预览安装方式。使用 GPU 时用下文的 CUDA 命令替换 PyTorch 这一步。

~~~bash
conda env create -f environment.yml
conda activate da3-sharp
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install --no-deps https://github.com/ByteDance-Seed/Depth-Anything-3/archive/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4.tar.gz
python scripts/check_environment.py
~~~

DA3 使用与实验源码一致的固定版本。这里通过 requirements.txt 安装推理所需依赖，跳过上游未用到的应用、可视化和训练套件。CPU 预览不需要安装 gsplat，导入上游 DA3 时可能看到其可选渲染器的提示。

**2. 获取权重。** 用 GitHub CLI 登录有仓库读取权限的账号，然后运行下载脚本。脚本先取私有 Release 的 E6 附件，再从官方 Hugging Face 下载指定版本的 DA3。它会核对 SHA-256，已验证的文件可复用。默认推理权重合计约 6.43 GiB，下载缓存和临时文件另占空间。

~~~bash
gh auth login
python scripts/download_weights.py
python scripts/download_weights.py --verify-only
~~~

已登录 GitHub CLI 可跳过第一行。没有 GitHub CLI 时，从仓库的 **Releases → v1.0.0** 下载 `da3_gs_head_e6.pt`，原名放入 `weights/`，然后运行以下命令。

~~~bash
python scripts/download_weights.py --model da3
python scripts/download_weights.py --verify-only
~~~

已经有官方权重的组员可直接使用自己的 `config.json` 与 `model.safetensors`。目录结构及校验方法见[推理说明](docs/inference.md)。

**3. 渲染。** 下面的命令让相机向右移动 5 厘米。若没有标定，程序会用近似内参。先用小幅位移观察近景和背景的相对移动。

~~~bash
python infer.py --image photo.jpg --device cpu --shift-x 0.05
~~~

打开 `outputs/ours/rgb.png` 查看结果。同目录的 `alpha.png` 是覆盖图，`depth_m.npy` 是渲染期望深度，`view.json` 记录相机与分辨率。CPU 使用缩小的输入及近似光栅化，仅用于预览，不能用来复算下表。

### GPU、视频与官方头对照

从干净环境安装时，以下两条命令替换第 1 步里 CPU 版 PyTorch 的安装命令。保留其余安装步骤。需要支持所选 CUDA 版本的 NVIDIA 驱动、对应的 CUDA 工具链和 C++ 编译器。若 gsplat 需要即时编译，首次启动会花较长时间。

~~~bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-cuda.txt
~~~

~~~bash
python scripts/check_environment.py --cuda --check-files
python infer.py --image photo.jpg --device cuda --model ours
python infer.py --image photo.jpg --device cuda --model da3
python render_video.py --image photo.jpg --device cuda --frames 60 --fps 24 --shift-x 0.12
~~~

同一张图、相同相机设置下比较 `outputs/ours/rgb.png` 和 `outputs/da3/rgb.png`。视频保存在 `outputs/ours/views.mp4`，每段只计算一次高斯。没有 CUDA 时，也可用 `--device cpu` 运行后面三条。详情见[相机和推理说明](docs/inference.md)。

### 为什么发布第 6 轮

训练共完成 9 轮、45,963 次更新。根据 39 个验证场景的平均 LPIPS 选中第 6 轮第 30,642 步。发布文件仅含 66 个高斯头参数张量和模型元数据。先加载预训练 DA3，再完整替换高斯头。没有修改底层深度头。

| 独立测试 | LPIPS ↓ | DISTS ↓ | PSNR ↑ | SSIM ↑ |
|---|---:|---:|---:|---:|
| 原始 DA3 | 0.50240 | 0.20947 | 14.90 | 0.51450 |
| 本项目 E6 | 0.28860 | 0.12063 | 17.71 | 0.65833 |
| SHARP | 0.26188 | 0.11726 | 17.30 | 0.64573 |

以上来自原实验的 42 个独立 Hypersim 场景、298 条有向配对，先在场景内取均值，再对场景等权。E6 在本项目的单图标定流程中比原始 DA3 的平均 LPIPS 低 42.6%。SHARP 的平均感知误差仍更低。训练同时使用教师与数据集监督，未单独测量教师损失的贡献。

### 只想看训练流程

直接读 [train.py](train.py) → [训练循环](src/training/loop.py) → [双视角渲染](src/training/step.py) → [11 项损失](src/losses/objective.py)。原实验数据、教师权重与缓存均不随仓库发布。以下命令不进行训练。

~~~bash
python train.py --show-plan
python -m unittest discover -s tests -v
~~~
