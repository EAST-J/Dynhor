# Dynhor 3DGS 重建与位姿优化设计

从多帧 RGB 和已知物体位姿拟合一套共享的物体坐标系 3D Gaussians。用 GT 位姿建立基线，再依次测试估计位姿、可微位姿精化、TRELLIS 高斯初始化和表面重建。前四步的产物是高斯模型、位姿和渲染结果。第 5 步用同一数据与位姿比较 mesh 方案。

## 起始代码与渲染后端

第 1 步固定使用 `gsplat v1.5.3` 的 3D Gaussian 光栅化。训练循环沿用 `examples/image_fitting.py` 的规模，按 `simple_trainer.py` 组织高斯参数、逐参数 Adam 和 `DefaultStrategy`。首版是单卡、每步一帧，包含 RGB／alpha 监督、留出帧评估、checkpoint 和 PLY 导出。 [最小渲染循环](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/image_fitting.py) · [训练示例](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/simple_trainer.py) · [增密接口](https://docs.gsplat.studio/versions/1.5.3/apis/strategy.html)

`gsplat` 标准 3DGS 路径的 `viewmats` 可以接收梯度，适合在 Python 中用 SE(3) 残差构造外参。内参 `K` 在这条路径中固定。官方相机优化示例用 3 维平移和 6 维旋转表示，Dynhor 已有的六维 Lie 代数参数可独立沿用。 [渲染 API](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html) · [外参梯度测试](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/tests/test_basic.py#L250) · [官方相机参数化](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/utils.py#L12) · [Dynhor SE(3) 实现](../../instant-nsr-pl/utils/camera.py#L59)

`diff-gaussian-rasterization-w-pose` 是 MonoGS 的光栅器。它为局部旋转和平移输入返回解析梯度，位姿的优化与增量更新由 MonoGS 上层完成。在所查实现里，forward 返回 opacity 图，backward 却没有把 `grad_out_opacity` 传入 CUDA。第 3 步如果用 silhouette 监督位姿，这个差异值得核对。原版 Graphdeco 可用于对照固定 pose 和增密行为，其标准光栅器接口把外参放在 `raster_settings`，backward 未返回外参梯度。 [w-pose Python 封装](https://github.com/rmurai0610/diff-gaussian-rasterization-w-pose/blob/main/diff_gaussian_rasterization/__init__.py#L103) · [MonoGS 位姿更新](https://github.com/muskie82/MonoGS/blob/main/utils/pose_utils.py#L76) · [原版光栅器反传](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/diff_gaussian_rasterization/__init__.py#L101)

## 数据与渲染约定

- **GT 数据**从 `HO3D_v3/train/<seq>` 读取。按 frame ID 配对 `rgb/`、`sam_seg/` 和 `meta/`，以 `HO3D_v3/train.txt` 的有效帧为准。从 `meta/*.pkl` 读取 `objRot`、`objTrans`、`camMat` 和序列级的物体包围盒 `objCorners3DRest`。 [HO3D 标注说明](../../../data/HO3D_v3/README.txt#L29)
- **物体坐标系作为场景坐标系。** 用 Rodrigues 将 `objRot` 转为矩阵，再把 HO3D 标注的 object-to-camera 外参左乘 `diag(1, -1, -1, 1)`，由 OpenGL 相机轴换到 GSplat 针孔相机轴。保留 HO3D 的 canonical 坐标和米制单位。每帧直接以 `T_co` 作 `viewmats`。缩放 RGB 时同步调整像素内参 `K`，掩码用最近邻。用已知三维点核对 `u ∼ K(RX + t)`。 [渲染 API](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html)
- **监督区域**按实际 RGB 通道解释 `sam_seg`。绿色标物体，蓝色标手，黑色为确定背景。可见物体用于 RGB L1，可见物体与确定背景用于 alpha L1。手、重叠标签和其他未知区域都从两项损失中忽略。 [现有掩码读取](../../ObjTracker/run_corres.py#L76)

## 第 1 步的代码结构

| 文件 | 职责 |
| --- | --- |
| `datasets/hoi_dataset.py` | 先对排序后的 RGB 序列应用 `[start_idx:end_idx:step]`，再按原始帧号匹配 GT 和掩码。每个样本包含 `frame_id, rgb, K, T_co, visible_mask, background_mask`。数据读取、坐标转换和初始化所需的序列级 canonical 包围盒都在这层处理。 |
| `models/gaussian_model.py` | 从 canonical 初始点和颜色创建共享的 `nn.ParameterDict`，包含 `means / scales / quats / opacities / sh0`。使用更高阶的 SH 时，用 `shN` 保存高阶系数，初始值为零。参数内部保存 log-scale 和 opacity logit，在构造渲染输入时做 `exp` 和 `sigmoid`。 |
| `renderer/gsplat_renderer.py` | 用一个函数包装 `gsplat.rasterization`，接收高斯渲染参数、`T_co`、`K` 和尺寸，返回 RGB、alpha 和原始 `info`。 |
| `train.py` | 管理帧划分、随机初始化、每个参数键对应的 Adam、带掩码的损失、可选 `DefaultStrategy`、checkpoint 和评估导出。 |

每步依次执行 `render → step_pre_backward → backward → optimizer.step → step_post_backward`。Strategy 接收模型持有的同一个 `ParameterDict`、对应优化器和原始渲染 `info`，跨迭代累计各帧的投影梯度，并在增密与裁剪时更新参数及优化器状态。 [参数组织](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/simple_trainer.py#L211) · [训练更新顺序](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/simple_trainer.py#L842)

## 五步实验

### 1. GT pose 下拟合 3DGS

从 `ND2` 开始。用固定 seed 在标注的 canonical 包围盒内随机生成约 2,000 个初始点，先用 `0000`、`0200`、`0495` 三帧固定高斯数量，验证正深度、投影、渲染和梯度。正式运行沿用前 500 帧、步长 5 的采样范围，取其中 97 个有效帧。将 `0100–0119`、`0250–0269`、`0400–0419` 三段内的 11 个有效帧留出，用其余 86 帧训练。该划分可以复用于估计位姿对照。正式运行可打开 `DefaultStrategy`，保存可续训 checkpoint、GSplat PLY 与留出帧渲染对比，记录前景 PSNR、忽略手区域的 silhouette IoU、高斯数量和耗时。 [原 NeuS 配置](../../NeuS/ho3d_confs_new/exp_ND2.conf#L9)

### 2. 换成已有估计位姿并冻结

只替换位姿来源，其余沿用第 1 步的帧划分、高斯初值、损失和训练预算。先对齐 GT 和估计位姿使用的物体坐标轴、原点及尺度，记录对齐方式和允许的自由度，并核对估计阶段使用的内参。比较固定估计 pose 与固定 GT pose 下的位姿或重投影误差及留出帧渲染，得到第 3 步的对照组。 [Dynhor 位姿初始化](../../ObjTracker/run_corres.py#L182)

### 3. 用可微渲染精化位姿

新 GSplat 训练默认从第一步优化位姿，可用 `--no-pose-opt` 冻结。Inria 使用固定位姿，续训默认读取 checkpoint 的设置。每个训练帧有一组零初始化的 3 维平移和 6 维旋转残差，按照 GSplat 示例的约定计算 `T_co = Delta.inverse() @ T_co_init`。残差由独立的 Adam 更新，checkpoint 保存残差与优化器状态，残差行顺序对应 `settings.train_ids`。显式留出帧使用原始标注位姿。 [GSplat 位姿模块](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/utils.py#L12)

从低分辨率开始对齐，再逐步恢复分辨率。RGB、alpha 和可信匹配的收益可分开测。记录初始和精化后的旋转、平移或重投影误差，同时看留出视角，避免把形状吸收位姿误差误判成改进。留出帧若有可信位姿，评估时统一用已对齐的可信外参。若单独拟合留出帧位姿，另行报告这组结果。只用物体像素时，可观测的是相机与物体的相对运动。 [gsplat pose 示例](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/simple_trainer.py#L397) · [BARF](https://arxiv.org/abs/2104.06405) · [SPARF 的对应点约束](https://github.com/google-research/sparf) · [Dynhor pose 参数](../../instant-nsr-pl/systems/sdf_barf.py#L37)

### 4. 用 TRELLIS 高斯作为初始化

先在 GT pose 下比较普通初始化与 TRELLIS 初始化，再在相同估计位姿上比较固定 pose 和可优化 pose 的结果。TRELLIS 的资产需先与 Dynhor 物体坐标系对齐。读取导出 PLY 时，按 `save_ply()` 核对默认轴变换、log-scale、opacity logit 和零阶 SH。若对齐含全局缩放，高斯中心与尺度都应使用相同单位。若旋转资产，中心和高斯朝向也要同步变换。记录初始高斯数和训练预算，以便解释收敛速度和最终几何的差异。 [TRELLIS PLY 导出](../../../../learning/TRELLIS/trellis/representations/gaussian/gaussian_model.py#L126)

### 5. 比较面向表面的高质量 mesh 方案

#### 方案 A：现有 3DGS checkpoint + 期望深度 TSDF

先从现有 checkpoint 渲染训练视角。用 GSplat `rasterization(render_mode="RGB+ED")` 取得 RGB、alpha 和相机坐标系下的期望 Z 深度。融合时为每帧传入对应的像素内参 `K` 和 `T_co`，用 Open3D 的有界 TSDF 融合在 canonical 物体坐标系中导出 mesh。若 checkpoint 开启了 `pose-opt`，按 `settings.train_ids` 恢复训练帧的位姿残差，并在渲染和融合中使用同一个精化后的 `T_co`。 [GSplat 深度接口](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html) · [Open3D TSDF 融合示例](https://github.com/hbb1/2d-gaussian-splatting/blob/main/utils/mesh_utils.py#L160)

首轮仅融合可见物体掩码内、alpha 足够高且深度有效的像素，按米制物体尺度设置体素大小和 TSDF 截断距离。手遮挡处的伪影可通过掩码排除，长期遮挡的把手区域可能留下孔洞。期望深度是沿视线对高斯 Z 深度的加权平均，表面前后都有高斯时，融合结果可能出现厚表面、重影或漂浮片。把这条路线做成独立的 mesh 导出入口，先用 ND2 的已有结果验证深度和融合。

从仓库根目录用保存的 checkpoint 做五帧验证。

```bash
/miniconda/envs/trellis/bin/python 3dgs/train.py \
    --export-checkpoint 3dgs/exps/nd2_gt_sh3/checkpoint.pt \
    --output-dir /tmp/dynhor-nd2-mesh \
    --mesh-frame-ids 0000 0200 0270 0395 0495
```

省略 `--mesh-frame-ids` 会融合所有保存的训练帧。训练命令可加 `--export-mesh`，结束时调用同一 `renderer.mesh_export.export_mesh()`。默认 alpha 阈值为 0.5，最大深度为 0.70 m，体素为 1 mm，TSDF 截断距离为 4 mm。

结果保存在 `mesh_export/`。`mesh.ply` 使用 canonical 米制坐标，`metadata.json` 记录设置和帧列表。每个 `frames/<帧号>.npz` 包含米制相机 Z `depth_m`、从深度差分估计的相机坐标系单位法线 `normals_camera`、渲染和 Open3D 各自的像素中心内参 `K` 和 `K_open3d`，以及共同的 `T_co`。无效深度和无效法线均为零。

#### 方案 B：GSplat 2DGS + 中值深度 TSDF

在同一项目中加入 `rasterization_2dgs()` 训练分支，复用 Dynhor 的 RGB、内参、掩码和物体坐标系。用这些输入重新训练定向平面高斯，参考 `simple_trainer_2dgs.py` 加入法线一致性和深度畸变损失。导出时使用 `render_median` 返回的中值深度，沿用方案 A 的可见像素筛选和有界 TSDF 融合。如果后续要在 2DGS 分支优化位姿，先验证所选渲染路径的外参梯度。 [GSplat 2DGS 接口](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html) · [GSplat 2DGS 训练示例](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/simple_trainer_2dgs.py) · [2DGS 有界 mesh 导出](https://github.com/hbb1/2d-gaussian-splatting#bounded-mesh-extraction)

从仓库根目录运行固定标注位姿、SH3 的 2DGS 基线。

```bash
/miniconda/envs/trellis/bin/python 3dgs/train.py \
    --data-root ../data/HO3D_v3 --output-dir 3dgs/exps/nd2_2dgs_sh3 \
    --representation 2dgs --downscale 1 --sh-degree 3 --densify --steps 20000 --no-pose-opt --export-mesh
```

两项几何损失的权重默认为零。可加 `--normal-loss-weight 0.05 --distortion-loss-weight 0.01` 做对照，默认分别在完成 7,000 和 3,000 步后启用。用 `--export-checkpoint` 导出时从 checkpoint 读取表征类型。2DGS 默认融合中值深度，可在另一输出目录指定 `--mesh-depth-mode expected` 导出同一模型的期望深度。两条导出路线都继续保存所选深度推导的相机法线。本机 GSplat 1.5.3 的中值深度是选中面元的中心 Z。

对照实验为两条路线使用同一组冻结位姿、帧、掩码及 TSDF 设置。如果采用精化位姿，先固定一套共同外参再训练对照模型。用 ND2 官方电钻模板比较表面误差和完整度，并单独检查把手区域。后续可再参考 Gaussian Opacity Fields（GOF），从三维高斯的不透明度场等值面提取 mesh。 [GOF](https://github.com/autonomousvision/gaussian-opacity-fields)

#### Inria 2DGS 光栅器

从 Dynhor 根目录在独立目录构建扩展。以下命令使用 CUDA 11.8 和 H100。补丁补齐低通分支的交点深度梯度，并将扩展版本标为 `0.0.1+e0ed020.dynhor1`。

```bash
inria_build=$(mktemp -d)
git clone https://github.com/hbb1/diff-surfel-rasterization.git "$inria_build/src"
git -C "$inria_build/src" checkout --detach e0ed0207b3e0669960cfad70852200a4a5847f61
git -C "$inria_build/src" submodule update --init --recursive
git -C "$inria_build/src" apply "$PWD/3dgs/renderer/patches/inria-ray-depth-backward.patch"
CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST=9.0 \
    /miniconda/envs/trellis/bin/python -m pip install --no-build-isolation --no-deps \
    --target "$inria_build/python" "$inria_build/src"
```

用 `--rasterizer inria` 选择后端。训练用期望交点深度计算法线，TSDF 默认用中值交点深度。以下短训提前启用法线与畸变损失，并融合六个训练视角以验证导出。

```bash
PYTHONPATH="$inria_build/python${PYTHONPATH:+:$PYTHONPATH}" \
    /miniconda/envs/trellis/bin/python 3dgs/train.py \
    --data-root ../data/HO3D_v3 --output-dir /tmp/dynhor-nd2-inria-smoke \
    --representation 2dgs --rasterizer inria --downscale 1 --sh-degree 3 \
    --densify --steps 650 --normal-loss-weight 0.05 --normal-loss-start 50 \
    --distortion-loss-weight 1 --distortion-loss-start 50 --export-mesh \
    --mesh-frame-ids 0000 0080 0200 0320 0430 0495
```

独立导出时保留同一个 `PYTHONPATH`，用 `--export-checkpoint` 指定模型。导出后端由 checkpoint 决定。

## 第 1 步的验证

- 已用 `ND2` 帧 `0000` 核对官方标注的 8 个包围盒角点，转换后相机深度约为 `0.37–0.53 m`，投影范围覆盖可见物体掩码。
- 以 `py310` 的 PyTorch `2.1.0+cu118` 和本机 CUDA toolkit `11.8` 为起点，记录实际运行的 GSplat、PyTorch 和 CUDA 版本。
- 从单帧投影和前向开始，用 `ipdb` 检查 RGB、alpha 和梯度；再用上述三帧短训，检查 checkpoint 恢复与 Strategy 启用后的高斯数量。

在 Dynhor 仓库根目录运行三帧短训。要单步检查训练循环，可将 `python` 换成 `python -m ipdb`。

```bash
python 3dgs/train.py --data-root ../data/HO3D_v3 --sequence ND2 \
    --train-ids 0000 0200 0495 --val-ids 0100 --steps 8 \
    --output-dir /tmp/dynhor-nd2-smoke
```

正式基线默认对 `ND2` 使用 `[0:500:5]`，并通过 `--densify` 打开 `DefaultStrategy`。可用 `--start-idx`、`--end-idx`、`--frame-step` 指定其他切片，切片位置按排序后的 RGB 列表计数，结束位置不包含在内。

```bash
python 3dgs/train.py --data-root ../data/HO3D_v3 --sequence ND2 \
    --densify --output-dir /tmp/dynhor-nd2
```

输出目录包含 `checkpoint.pt`、`gaussians.ply`、`renders/` 和 `metrics.json`。续训时沿用原有数据、初始化和增密参数，加 `--resume <checkpoint.pt>`，并用 `--steps` 指定续训后的总步数。

`--sh-degree` 支持 0 到 4 阶，默认 0。选定阶数在训练和评估中全程生效，并保存在 checkpoint 和指标中。续训使用 checkpoint 对应的阶数，旧版 checkpoint 按 0 阶读取。
