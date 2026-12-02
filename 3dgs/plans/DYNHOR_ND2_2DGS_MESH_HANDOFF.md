# Dynhor ND2 2DGS Mesh 重建交接 Prompt

你将接手 `/remote-home/jiangshijian/new_exp/Dynhor` 的 ND2 电钻重建。**目标是在现有 Dynhor 训练和导出框架里，用 2DGS 得到尽量好的 mesh。** 先看钻身、夹头台阶、接缝、散热槽和电池壳，握柄暂时排除。用户以 NeuS 的结果作为几何质量参照，因为原版 2DGS 论文在 DTU 上报告了与 NeuS 相当的表面精度。第一轮先只读核对并和用户讨论实现选择。设计确定后，再按用户指示派子代理修改和验收。工作树已有用户改动，请保留。

## 现状与已验证结果

- 环境是 `/miniconda/envs/trellis/bin/python`，PyTorch `2.4.0+cu118`，GSplat `1.5.3+pt24cu118`，Open3D 0.19.0，现有路径已在 H100 运行。数据根目录是 `../data/HO3D_v3`。ND2 用排序后的 RGB 切片 `[0:500:5]`，过滤后 86 帧训练、11 帧留出，分辨率 `640×480`。loader 将 HO3D 的 OpenGL 物体到相机位姿换为针孔 `T_co`，保留物体 canonical 坐标和米制单位。2DGS 训练目前冻结 HO3D 标注位姿。 [数据加载](../datasets/hoi_dataset.py) · [设计文档](DYNHOR_3DGS_DESIGN.md)
- `train.py --representation 2dgs` 共用现有高斯参数、训练循环和评估。RGB 在可见物体上监督，alpha 在可见物体与确定背景上监督。手和未知区跳过。几何项是法线一致性和深度畸变。渲染器当前用 `RGB+ED` 的期望深度生成训练用法线，增密读 `gradient_2dgs`，默认在 15k 停止增密。训练后导出和 checkpoint 直接导出共用 `export_mesh()`。输出是 canonical 米制 PLY 和逐帧相机 Z、深度派生法线、`K`、`K_open3d`、`T_co`。默认用中值深度，筛选可见物体与 `alpha ≥ 0.5`，最大深度 0.70 m，体素 2 mm，TSDF 截断 8 mm。Open3D 的内参换算与后端像素中心约定绑定。 [训练入口](../train.py) · [现有 2DGS 渲染器](../renderer/gsplat_2dgs_renderer.py) · [共享导出](../renderer/mesh_export.py)
- 从 AABB 内 2,000 个随机点起训，SH3、seed 0、法线权重 0.05。畸变权重从 0.01 增到 1.0，钻身跨视角深度更一致，但没有恢复台阶。从 1.0 权重的 20k checkpoint 原样续到 25k 和 30k，钻身 mesh 到官方模板的距离中位数由 2.21 mm 降至 2.17 mm，夹头中央截面厚度误差由 6.25 mm 降至 5.62 mm，仍是一段圆滑过渡。同一份深度把体素减到 0.5 mm 也没有恢复台阶。相反，官方模板深度用同样相机、共同有效像素和 2 mm / 8 mm TSDF 能保住更多细节。初始化 AABB 不裁切最终几何。 [0.01 权重](../exps/nd2_2dgs_sh3_geom/mesh_export/mesh.ply) · [1.0 权重](../exps/nd2_2dgs_sh3_geom_/mesh_export/mesh.ply) · [30k mesh](../exps/nd2_2dgs_sh3_geom_w1_30k/mesh_export/mesh.ply) · [三个阶段的夹头截面](../exps/nd2_2dgs_sh3_geom_w1_30k/chuck-profile-20k-25k-30k.png)
- 质量参照是 `NeuS/exp_new/ND2_c2f/handscanner_fine/meshes/00100000_org.ply`。该 PLY 的坐标尺度不同于当前米制 canonical，直接并排看形状即可，算毫米误差前需要对齐坐标。定量参考使用 HO3D 官方 `../data/HO3D_v3/models/035_power_drill/textured_simple.obj`。论文的 DTU Chamfer 为 2DGS 0.80 mm、NeuS 0.84 mm，支持沿原版路线追求这个质量水平。 [NeuS mesh](../../NeuS/exp_new/ND2_c2f/handscanner_fine/meshes/00100000_org.ply) · [2DGS 论文，表 1 和表 6](https://www.cvlibs.net/publications/Huang2024SIGGRAPH.pdf)

## 已确认的深度问题

本机 GSplat 1.5.3 用面元的**中心 Z**计算期望深度、中值深度和畸变。原版 Inria 光栅器在每个像素上用**射线与面元交点的 Z**，并让交点深度参与反传。现有模型的两项几何 loss 因此都受影响。在 H100 上已复现，一个倾斜 45° 的合成面元，解析交点深度在有效像素上变化 25.46 mm，而当前 GSplat 的期望与中值深度几乎是常数。以前对旧 checkpoint 离线改用交点深度没有改善 ND2，现有证据仍缺少用正确深度从头训练的结果。上游 PR #932 的 `d948d5c` 包含深度、畸变和反向修复。上次核对时 PR 仍开放，基于较新源码，当前环境的编译兼容性尚未验证。上游报告了倾斜面元测试，ND2 的改善幅度仍待测。 [Issue 回复](https://github.com/nerfstudio-project/gsplat/issues/863#issuecomment-4309139992) · [早期报告 #477](https://github.com/nerfstudio-project/gsplat/issues/477) · [修复 PR](https://github.com/nerfstudio-project/gsplat/pull/932) · [修复提交](https://github.com/nerfstudio-project/gsplat/commit/d948d5c)

## 以重建质量为目标的方案

1. **首选把原版 Inria 2DGS 光栅器接进现有 `train.py` 和共享 mesh 导出。** 直接采用论文对应的交点深度、畸变和反传路径，对有界电钻使用交点中值深度做法线一致性与 TSDF。复用 HO3D loader、canonical 参数和掩码逻辑。训练、评估和 checkpoint 导出要按同一后端选择，记录后端及版本。保持已有 3DGS 和 GSplat 2DGS checkpoint 可用。 [原版光栅器](https://github.com/hbb1/diff-surfel-rasterization/blob/main/cuda_rasterizer/forward.cu#L321) · [原版深度与法线](https://github.com/hbb1/2d-gaussian-splatting/blob/main/gaussian_renderer/__init__.py#L110)
2. **接入时先解决真实内参和增密。** 本机 `rasterization_2dgs_inria_wrapper()` 只用焦距构造居中投影。ND2 `0000` 主点为 `(312.42, 241.42)`，相差约 7.6 像素。因此需要支持完整 `K` 的投影，并用已知点核对投影、深度反投影和 Open3D 像素中心没有重复换算。核对近裁剪与 ND2 米制深度。增密应适配实际 screen-space 梯度和可见半径，并优先沿用原版的切平面分裂。法线一致性只施加一次约定的 alpha 权重。 [本机 wrapper 参考](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/gsplat/rendering.py#L1630) · [原版面元分裂](https://github.com/hbb1/2d-gaussian-splatting/blob/main/scene/gaussian_model.py#L315)
3. **用原版训练日程从头跑一组质量实验。** 以 30k 步、逐级启用 SH、衰减中心学习率、畸变和法线分别在 3k 和 7k 后启用为起点。原版 DTU 的畸变权重和当前 GSplat 的 `1.0` 对应不同的损失公式与深度尺度，权重应结合实际后端及米制近远平面核定。如果已有可靠的物体中心稀疏表面点，优先用于初始化。用 ND2 多帧像素做初始化时，应按物体相对位姿和可见物体掩码计算，官方模板保留为评估参考。若讨论后暂不接点云初始化，可以用现有 AABB 初始化尽快得到正确深度下的第一版。当前范围是原版 2DGS 的训练配置，额外几何 loss 留给后续另议。 [原版训练循环](https://github.com/hbb1/2d-gaussian-splatting/blob/main/train.py#L49) · [原版 DTU 配置](https://github.com/hbb1/2d-gaussian-splatting/blob/main/scripts/dtu_eval.py#L18)
4. **如果原版后端在当前环境的接入成本明显更高，采用 PR #932 的修复 GSplat 作为后备。** 在独立构建中核验前向、反向和 TSDF 输入，使用已验证的交点深度从头训练。最终交付选一条可稳定产出最好 mesh 的路径。当前重点是质量结果，中心 Z 训练的旧产物足够作为参考。

## 接手后先与用户确认

先说清楚推荐后端、完整 `K` 的接法、初始化来源和准备修改的文件，再确定子代理的实现任务。最小验收是倾斜面元前向及有限差分梯度、ND2 已知点投影、实际短训和 checkpoint 导出。随后跑完整 ND2 训练并交付 mesh、训练命令、后端版本、灰模及夹头截面对照。结果重点看钻身和电池壳的模板表面误差、5 mm 覆盖率和夹头厚度，图像 PSNR 作为辅助读数。
