# Dynhor 物体中心高斯重建交接 Prompt

你将接手 Dynhor 的物体中心 3D Gaussian Splatting 实验。工作目录是 `/remote-home/jiangshijian/new_exp/Dynhor`。当前系统已用 HO3D 的 RGB、掩码和逐帧物体位姿训练出共享的 canonical 3D Gaussians。下一阶段要比较两种 mesh 输出路线，并弄清 ND2 把手区域的问题来自深度融合、可见性、位姿还是表示本身。工作树已有用户改动，请保留。

## 接手后的第一轮

1. 先读设计文档第 1、3、5 步，再沿 `HOIDataset → train.py → ObjectPoseRefiner → gsplat_renderer.render()` 跟一遍实际代码。需要对照旧管线时，查看 NeuS 的 HO3D loader 和位姿优化入口。 [设计文档](DYNHOR_3DGS_DESIGN.md) · [NeuS 数据接入](../../NeuS/models/dataset_ho3d_correspondence.py) · [NeuS 训练入口](../../NeuS/exp_runner_c2f.py)
2. 读三个实验目录的 `metrics.json`，看对应的 `renders/`，再用 `map_location="cpu"` 检查 checkpoint 字段、训练帧顺序和位姿残差。重点对照 `0100` 的错位、`0260` 的钻头和 `0400–0415` 的把手区域。
3. 第一轮先和我讨论。请说明数据到渲染的坐标与位姿约定，哪些实验结论已有证据，两个方案分别复用哪些模块，以及方案 A 的最小验证怎么做。等讨论确定后再实现或安装依赖。

## 现有代码和坐标约定

| 文件 | 当前职责 |
| --- | --- |
| [datasets/hoi_dataset.py](../datasets/hoi_dataset.py) | 在排序后的 RGB 列表上应用 `[start_idx:end_idx:step]`，再按原始帧号匹配 `train.txt` 中的有效 GT、RGB 和 `sam_seg`。返回 `frame_id`、RGB、像素内参 `K`、`T_co`、可见物体与确定背景掩码。 |
| [models/gaussian_model.py](../models/gaussian_model.py) | 管理共享的 canonical 3D Gaussians。初始化点在 `objCorners3DRest` 的轴对齐包围盒内均匀采样。渲染前对 log-scale 和 opacity logit 应用 `exp` 和 `sigmoid`。`--sh-degree` 支持 0–4 阶，默认 0。 |
| [models/object_pose.py](../models/object_pose.py) | 新 GSplat 训练默认从第一步优化位姿，`--no-pose-opt` 可冻结。每个训练帧有一组零初始化的 3 维平移和 6 维旋转残差。沿用 GSplat 的相机局部增量约定，`T_oc' = T_oc @ Delta`，因此渲染使用 `T_co' = Delta.inverse() @ T_co`。 |
| [renderer/gsplat_renderer.py](../renderer/gsplat_renderer.py) | 用 GSplat 针孔路径渲染单帧，把 `T_co` 直接传给 `viewmats`，当前返回 RGB、alpha 和增密所需的 `info`。 |
| [train.py](../train.py) | 每步渲染一帧并更新共享高斯。可见物体上计算 RGB L1，可见物体与确定背景上计算 alpha L1。两项都跳过手和未知区域。`--densify` 使用 `DefaultStrategy`，位姿使用独立 Adam。 |

数据根目录是 `/remote-home/jiangshijian/new_exp/data/HO3D_v3`，主序列为 `train/ND2`，对应 YCB 电钻 `035_power_drill`。HO3D 的 `objRot`、`objTrans` 给出 OpenGL 约定下的物体到相机变换。loader 左乘 `diag(1, -1, -1, 1)` 得到针孔相机约定的 `T_co`，保持物体 canonical 坐标和米制单位。ND2 的 `objCorners3DRest` 与官方简化模板顶点的包围盒完全一致。缩放图像时 loader 同步缩放 `K`。现有 `sam_seg` 在 RGB 中以绿色标物体、蓝色标手、黑色标确定背景。 [HO3D 标注说明](../../../data/HO3D_v3/README.txt) · [ND2 官方模板](../../../data/HO3D_v3/models/035_power_drill/textured_simple.obj)

实验运行环境是 `/miniconda/envs/trellis/bin/python`，PyTorch `2.4.0+cu118`、CUDA 11.8、GSplat `1.5.3+pt24cu118`。当前 3DGS 路径已在 H100 验证 CUDA 前向、反传、增密、PLY 导出和续训。已有实验的高斯参数在 `checkpoint["gaussians"]`，旧 checkpoint 省略的 `sh_degree` 和 `pose_opt` 分别按 0 和关闭处理。启用位姿优化时，`pose_refiner` 中残差的行顺序对应 `settings.train_ids`，同时保存 `pose_optimizer`。按保存的帧 ID 恢复位姿，留出帧沿用原始标注。

## 已完成的 ND2 实验

三组均用 `640×480`、切片 `[0:500:5]` 后的 97 个有效帧、86 帧训练和 11 帧留出、2,000 个初始高斯、seed 0、增密开启、20,000 步。所有留出指标均用原始 HO3D 外参。每组有 `checkpoint.pt`、`gaussians.ply`、`metrics.json` 和 `renders/`，渲染图按输入 RGB、输出 RGB、alpha 横向排列。

| 实验 | 位姿 | SH | 留出前景 PSNR | 留出轮廓 IoU | 最终高斯数 |
| --- | --- | ---: | ---: | ---: | ---: |
| [nd2_gt](../exps/nd2_gt/metrics.json) | 固定 HO3D 标注 | 0 | 25.89 dB | 0.9005 | 284,752 |
| [nd2_gt_sh3](../exps/nd2_gt_sh3/metrics.json) | 固定 HO3D 标注 | 3 | 26.00 dB | 0.9031 | 200,349 |
| [nd2_gt_sh3_poseopt](../exps/nd2_gt_sh3_poseopt/metrics.json) | 从 HO3D 标注出发联合精化 | 3 | 23.99 dB | 0.8984 | 209,686 |

- SH0 和 SH3 在本次对照的留出指标很接近。开启 pose-opt 后，把手附近的彩色外溢减少，手掩码内、GT 模板投影外且 `alpha >= 0.5` 的像素平均少约 41%。这个统计受模板投影误差影响。当前 PSNR 只测可见物体，轮廓 IoU 跳过手部区域。
- `0100` 用 HO3D 标注投影官方模板时，轮廓已经偏离 RGB。冻结 3DGS 后单独拟合几个留出帧的位姿，可恢复一部分 PSNR 差距。这些拟合使用了对应帧的 RGB 和掩码，只用于诊断。现有结果能说明视觉伪影和像素指标的变化，几何精度和精化位姿的绝对精度仍待评估。
- 当前阶段完成的是 HO3D 标注位姿下的固定 pose、SH 对照和从标注出发的 pose-opt 对照。ObjTracker 估计位姿接入、TRELLIS 高斯初始化及 mesh 提取仍在后续路线中。上面的 `trellis` 是 Conda 环境名。

## 待探索的 mesh 输出

### 方案 A  现有 3DGS checkpoint 和期望深度 TSDF

优先从 `nd2_gt_sh3/checkpoint.pt` 做最小导出。沿用现有高斯参数激活和训练帧，在 GSplat 中用 `render_mode="RGB+ED"` 渲染 RGB、alpha 和期望相机 Z 深度。筛选可见物体、足够高的 alpha 和有限正深度，将其余深度设为无效。对 `pose-opt` checkpoint，按 `settings.train_ids` 还原精化外参，并在渲染与 Open3D TSDF 融合里使用同一个 `T_co` 和 `K`。按米设置体素大小、最大融合深度和 TSDF 截断距离，输出 canonical mesh。 [GSplat 深度 API](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html) · [Open3D 有界 TSDF 参考](https://github.com/hbb1/2d-gaussian-splatting/blob/main/utils/mesh_utils.py#L160)

先验证少量视角的深度反投影能在 canonical 坐标中对齐，再融合整组训练帧。期望深度会混合视线上的多层高斯，可能产生重影、厚表面和漂浮片。手部遮挡过滤能减少错误融合，长期不可见的把手可能留下孔洞。用独立的 mesh 导出入口跑这条路线。

### 方案 B  GSplat 2DGS 和中值深度 TSDF

在同一项目内用 `rasterization_2dgs()` 重新训练定向平面高斯，复用 RGB、掩码、内外参和 canonical 坐标，参考 `simple_trainer_2dgs.py` 的法线一致性和深度畸变损失。用 `render_median` 输出中值深度，接方案 A 的筛选和 TSDF 融合。首轮对照固定同一组外参。如果后续要在 2DGS 上联合优化位姿，单独验证所选路径的外参梯度。 [GSplat 2DGS API](https://docs.gsplat.studio/versions/1.5.3/apis/rasterization.html) · [官方 2DGS 训练示例](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/simple_trainer_2dgs.py) · [有界 mesh 导出](https://github.com/hbb1/2d-gaussian-splatting#bounded-mesh-extraction)

两条路线应在相同帧、冻结位姿、掩码和 TSDF 设置下做表面对照。若使用精化位姿，先确定共同的一套外参。用 ND2 官方模板比较表面误差和完整度，单独看把手，并记录所用阈值与单位。确定最小验证能回答的问题后，再讨论是否值得扩展 2DGS 训练分支。
