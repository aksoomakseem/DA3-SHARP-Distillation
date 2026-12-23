# 如何阅读训练代码

[返回首页](../README.md)

**训练要解决的问题**　只给模型一张 A 图，它能否在附近另一个相机位置 B 渲染出接近真值的画面？教师和学生生成的高斯数量不同，所以把它们投影到同一个 B，再监督颜色与覆盖。

~~~text
                     源图 A、标定 K
                   /                  \
       冻结 SHARP                       冻结 DA3 几何网络
            |                                   |
       教师高斯                         原生高斯头（更新）
            |                                   |
       渲染 B 并缓存                         学生高斯
            |                            /             \
            └─────────── 教师监督 ← 渲染 B              渲染 A
                                       ↑                 ↑
                               B 图像与深度真值    A 图像与深度真值
~~~

### 按执行顺序读

1. [训练配置](../configs/train.yaml)与[采样和学习率](../src/training/schedule.py)。每轮以种子 20260817 加零基轮次打乱有向配对，按进程序号分片。前 766 步线性预热到 0.00001，第 15,321 步降到 0.000002，后六轮固定该学习率。
2. [数据加载与视锥掩码](../src/datasets/hypersim.py)。RGB 双线性插值，深度和有效性最近邻采样。原始 1024×768 图像校正偏斜后保留全画幅。源网格 1176×882，目标在 1536×1536 画布渲染，去掉上下各 192 行。目标的深度支持域使用有效 GT 回投，不依赖学生输出的透明度，也没有做完整的遮挡剔除。
3. [冻结教师](../src/models/teacher.py)。SHARP 首次遇到源图时为它的各个目标相机渲染标签，再按配对缓存。教师 RGB 取有效源视锥内且累积不透明度至少 0.5 的位置。视锥外至少 0.95 的位置附加 Alpha 约束。教师深度用于构造掩码。
4. [学生](../src/models/da3.py)与[渲染](../src/rendering/gaussians.py)。加载官方 DA3，固定标定内参和米制换算。只允许原生高斯头的 35,628,486 个参数更新。每个源像素生成一个高斯，保留二阶球谐颜色。目标平移除以源图的预测米制比例，渲染深度乘回该比例。
5. [训练步骤](../src/training/step.py)与[损失](../src/losses/objective.py)。渲染 A 和 B，将下表中各项乘权重后求和并反向传播。DDP 同步高斯头梯度，裁剪范数至 1，使用 AdamW 进行更新。训练时感知损失在目标支持域外填入目标真值，正式验证则在整幅校正有效画面评价。
6. [训练循环](../src/training/loop.py)。每轮在新场景上验证，比较场景等权的 LPIPS，同分以目标 MAE 决定。推理只需要[导出的高斯头](../src/training/checkpoints.py)及 DA3，不需要训练用的 AdamW 状态。

| 位置 | 监督内容 | 对应权重 |
|---|---|---|
| 源相机 A | RGB、Alpha、GT 对数深度 | 0.50、0.10、0.05 |
| 目标相机 B | RGB、边缘、LPIPS、DISTS、GT 对数深度 | 1.00、0.10、0.10、0.20、0.05 |
| 教师 | B 的 RGB、Alpha、视锥外 Alpha | 0.50、0.20、0.10 |

### 训练数据接口

仓库只提供可读的训练实现，不提供 Hypersim 原始文件、处理后的配对清单或教师缓存。组员查看代码和运行学生推理都不需要准备这些文件。

若自行准备数据，在配置的 data 目录放 `paired_manifest.json`、`pairs_train.csv`、`pairs_validation.csv`。JSON 的 records 是帧对象列表，CSV 每行至少有 scene、source、target 三列，后两列引用 sample_id。需要的帧字段如下。

| 字段 | 约定 |
|---|---|
| sample_id、scene_id、split | 唯一帧 ID、场景 ID、train 或 validation，两组场景互斥 |
| K、T_c2w、rgb_wh | 3×3 已校正内参，整数像素中心，4×4 相机到世界矩阵，米制，尺寸为 [1024, 768] |
| rgb_path、depth_path、valid_mask_path | RGB 文件、相机 Z 深度 float32 数组与有效掩码。数组为 H×W 的 NPY |
| image_mask_path | 可空，校正后图像支持掩码的 NPY 文件 |

所有帧路径都相对于 data 目录。原训练集共 359 个场景、6,574 张不同源图、10,214 条有向配对。验证为 39 个场景的 250 对。原配对筛选要求相机平移大于 1 毫米且不超过 60 厘米，旋转不超过 15°，两方向的几何重叠比例都至少 60%。数据应预先按相同几何约定完成校正。

### 运行参考

在首页的 Linux CUDA 环境中另外安装训练依赖。训练需要自行准备的已处理数据、SHARP 权重、LPIPS 和 DISTS 所需的预训练特征网络。首次加载特征网络时可能需要联网。原始实验使用两张 RTX A6000。教师缓存可由代码生成，原实验约占 118 GiB。

~~~bash
python -m pip install -r requirements-train.txt
python scripts/download_weights.py --model da3
python scripts/download_weights.py --model sharp
python scripts/check_environment.py --training --check-files
torchrun --standalone --nproc-per-node=2 train.py --config configs/train.yaml
~~~

训练以官方高斯头初始化。不要把成品 E6 当成初始化或断点。重整后的循环把原先两次任务的学习率合并为连续计划，每轮保存验证摘要、高斯头和最近的训练状态。中断后可给同一条训练命令加 `--resume` 从最后一个完整轮次恢复。它不读取原服务器的历史运行目录。此版本用于课程交接，未用这套独立入口重新训练九轮。
