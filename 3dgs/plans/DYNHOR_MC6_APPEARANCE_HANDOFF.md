# Dynhor 交接 Prompt · MC6 逐帧外观与物体表面重建

在 `/remote-home/jiangshijian/new_exp/Dynhor` 接手物体中心重建。实现 GSplat v1.5.3 官方示例风格的 `AppearanceOptModule`，接入现有 `gsplat-ray` 训练和导出，跑完一组真实 MC6。目标是把逐帧曝光、光照和反光变化更多交给颜色分支解释，检查纸盒大面和边缘的几何是否随之改善。以 mesh 质量和覆盖率为交付依据，RGB 拟合只作辅助。

保留工作树现有改动。可以派子代理核对官方外观 API 或独立验收；由一个 agent 负责主代码和训练，复用已有结果。首轮范围限于外观模块和一组 MC6。CoTracker、跨视角损失、SDF、其他序列和超参数扫描留待下一轮。沿用现有 checkpoint、优化器和增密路径，只加当前调用所需的检查。

## 已有结论和基线

- 已有独立编译的 `gsplat 1.5.3+dynhor.raydepth1`，PyTorch `2.4.0+cu118`、CUDA 11.8、H100。交点 Z、位姿梯度以及 RGB-only 路径均已验收。合成 ND2 证明这个后端可稳定重建，交点 Z 的跨视角深度波动约为中心 Z 的三分之一。直接复用已编译版本和已有验收。 [后端、补丁与结果](DYNHOR_ND2_GSPLAT_RAY_DEPTH.md)
- MC6 主基线是 `gsplat-ray + SH3 + 从第 1 步 pose-opt`，使用 `[0:100:2]` 的全部 50 帧，跑到 30k。相较 7k 后开启位姿优化，mesh 到模板 P50 / P90 由 2.58 / 10.79 mm 降到 2.28 / 8.49 mm，大面平面残差 P90 由 3.58 mm 降到 2.37 mm，5 mm 覆盖率由 83.05% 降到 82.18%。大面仍有局部凹陷和细波纹，边缘仍有破损。 [基线命令](../exps/mc6_real_gsplat_ray_pose_sh3_from_start_all50_20261202/train.sh) · [基线 mesh](../exps/mc6_real_gsplat_ray_pose_sh3_from_start_all50_20261202/pose_opt/mesh_export/mesh.ply) · [灰模与指标](../exps/mc6_real_gsplat_ray_pose_sh3_from_start_all50_20261202/pose_schedule_comparison.json)
- 训练未用的 CoTracker 轨迹给出相对位姿诊断。标注和从头优化的对极残差 P50 / P90 分别为 2.41 / 7.12 px 和 0.64 / 2.03 px。早期开启位姿优化已有实测收益，剩余伪影在单帧深度里也可见。此前用模板射线深度替换 SH0 预测深度，保持相同位姿、有效像素和 TSDF 参数，融合误差 P90 从 9.41 mm 降到 0.09 mm。这个对照定位到融合前的深度，未分离真实光照、残余位姿和几何表征的贡献。旧 SH0 用 44 帧，主对照用上述 50 帧 SH3 基线。 [轨迹指标](../exps/mc6_real_gsplat_ray_pose_sh3_from_start_all50_20261202/track_pose_diagnostic.json) · [深度诊断](../exps/mc6_real_gsplat_ray_pose_20261201/artifact_analysis/summary.json)
- HHOR 的 MC6 固定 HO3D 位姿 NeuS 用同样的 50 帧，100k checkpoint 中位姿残差全为零，逐帧 10 维外观参数均为非零。灰模的主体大面细碎起伏少于旧固定 GSplat，仍有大片弯折。它同时使用共享 SDF、Eikonal、不同掩码和轮廓损失；外观模块是否改善 GSplat 几何由本轮直接检验。 [HHOR runner](../../../HHOR/NeuS/exp/mc6_gt/handscanner/recording/exp_runner_ho3d_gt.py) · [HHOR 外观网络](../../../HHOR/NeuS/exp/mc6_gt/handscanner/recording/models/fields.py) · [灰模对照](../exps/mc6_real_gsplat_ray_pose_sh3_from_start_all50_20261202/hhor_gt_gsplat_fixed_faces.png)

## 外观模块怎么接

1. 增加可选的 `--app-opt`。参考本机 `/tmp/dynhor-gsplat-v153/examples/utils.py` 的 `AppearanceOptModule` 和 `examples/simple_trainer_2dgs.py`。沿用官方默认的逐面元 32 维特征、逐训练帧 16 维 embedding、宽 64 的两层隐藏 MLP，以及最高 3 阶视向基。颜色头最后一层零初始化。外观模式采用官方的 `sigmoid(base_color_logits + color_residual)`，直接预计算 RGB。常规路径继续使用原有逐面元 SH 系数。正式对照记录清楚，外观模式采用官方颜色头及其视向基，而基线用原有逐面元 SH3 系数，因此对照衡量的是整个外观分支的收益。 [官方模块](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/utils.py#L51) · [官方 2DGS 示例](https://github.com/nerfstudio-project/gsplat/blob/v1.5.3/examples/simple_trainer_2dgs.py#L352)
2. 在几何、初始 RGB 和四元数完成初始化后，再创建外观特征，保持 seed 0 下基线的初始几何和基础颜色。逐面元 `features` 和 `colors` logits 放入同一个高斯 `ParameterDict`，各用现有的独立 Adam 模式，按官方示例取 `2.5e-3`。让 `DefaultStrategy` 同步增密、裁剪和优化器状态。帧 embedding 和颜色头是独立模块，按现有 pose refiner 的方式接入 optimizer、checkpoint 和 resume。官方单视图设置的 embedding LR 为 `1e-2`、weight decay 为 `1e-6`，颜色头 LR 为 `1e-3`。按 `settings.train_ids` 的顺序索引 embedding，恢复时沿用已保存的帧顺序。旧 checkpoint 缺少外观设置时走原 SH 路径。 [高斯参数](../models/gaussian_model.py) · [训练与 checkpoint](../train.py)
3. 在 Python 共用渲染入口准备颜色。相机中心由当前优化后的 `T_co` 求出，视向采用官方示例的相机中心指向面元中心，坐标在物体 canonical 空间。单视图向光栅器传 `[N, 3]` 或 `[1, N, 3]` 的直接颜色，并显式传 `sh_degree=None`，训练配置的 `--sh-degree 3` 仍供外观 MLP 计算视向基。训练使用当前帧 embedding。新视角和所有 mesh 导出向外观头传零 embedding（官方 `embed_ids=None`），得到一套统一外观约定。这个约定仍允许视向相关颜色。复用 `gsplat-ray` 的 `use_intersection_depth=True` 和像素中心换算，颜色模块只提供 RGB，仍由同一渲染与融合路径处理 alpha、深度和法线。 [渲染入口](../renderer/gsplat_2dgs_renderer.py) · [TSDF 导出](../renderer/mesh_export.py)
4. 同时接通训练中周期 mesh、最终 mesh 和 `--export-checkpoint`，统一还原保存的外观模块和精化位姿。现有 `gsplat.export_splats` 接收 `sh0/shN`。外观模式保留这份 PLY 时，用共享 `sigmoid(base_color_logits)` 转为 DC SH 和空高阶项，作为基础色预览，完整外观状态以 checkpoint 为准。按 exporter 的签名传入几何与 SH 字段，避免将训练用的 feature/logit 字段直接展开传入。

## 跑这一组 MC6

从仓库根目录运行。使用已编译的 `/tmp/dynhor-gsplat-v153/gsplat/csrc.so` 和一张空闲 H100；`CUDA_VISIBLE_DEVICES=3` 是示例，先用 `nvidia-smi` 确认。训练使用真实 MC6、全分辨率、全部 50 帧、零留出、2,000 初始点、seed 0、近零第三轴、固定中心学习率、15k 停止增密。位姿从第一步优化，LR 固定 `1e-5`。沿用基线的两个几何损失与融合设置。

```bash
run=3dgs/exps/mc6_real_gsplat_ray_pose_appopt_all50
mkdir -p "$run"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
PYTHONPATH=/tmp/dynhor-gsplat-v153 /miniconda/envs/trellis/bin/python -u 3dgs/train.py \
  --data-root ../data/HO3D_v3 --sequence MC6 --start-idx 0 --end-idx 100 --frame-step 2 \
  --downscale 1 --val-ids --representation 2dgs --rasterizer gsplat-ray --sh-degree 3 \
  --num-points 2000 --seed 0 --densify --means-lr-final-ratio 1 \
  --pose-opt --pose-lr 1e-5 --app-opt --steps 30000 \
  --normal-loss-weight 0.05 --normal-loss-start 7000 \
  --distortion-loss-weight 0.15 --distortion-loss-start 3000 \
  --export-mesh --mesh-export-every 10000 --mesh-depth-mode expected \
  --mesh-voxel-size 0.001 --mesh-sdf-trunc 0.004 --output-dir "$run" \
  > "$run/train.log" 2>&1
```

做一次同配置短训，跨过首次实际增密并验证新外观参数有更新、状态能续训、同一 checkpoint 可导出。短训通过后可从该 checkpoint 继续到总计 30k，沿用相同训练设置，无需另起一组正式训练。已有交点深度、位姿有限差分和 TSDF 验收直接复用。新输出目录不要覆盖已有基线。

报告 10k / 20k 的 PLY 路径、最终 mesh、checkpoint、运行命令和简短结果。中途只保留周期 mesh PLY，最终沿用现有导出。对照已完成的 SH3 基线，用同视角灰模看纸盒大面波纹、局部凹陷以及边角，再用共同有效视角的平面残差、模板覆盖率和全局表面误差佐证。优先复用已有评估口径，保存一张对照图与一份指标即可。

## 后续考虑

外观模块的首要问题是能否减轻真实图像驱动的几何伪影。后续若要改善相对位姿，使用可见、位于物体掩码内部且有足够基线的 CoTracker 轨迹，先建立可靠的跨帧约束。PGSR 一类的深度与法线跨视角一致性依赖足够准确的相对位姿，可用估计外参。位姿稳定后，再用可靠匹配监督交点深度的反投影与重投影，并按遮挡关系筛选。 [PGSR §IV-B](https://arxiv.org/html/2406.06521#S4.SS2) · [SPARF](https://prunetruong.com/sparf.github.io/)
