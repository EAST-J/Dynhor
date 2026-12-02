# ND2 GSplat 2DGS 交点深度

Dynhor 入口为 `--representation 2dgs --rasterizer gsplat-ray`。它显式调用
`gsplat.rasterization_2dgs(..., use_intersection_depth=True)`。历史 GSplat checkpoint
继续使用其保存的 `rasterizer=gsplat` 和原来的内参路径。

候选版本为 `1.5.3+dynhor.raydepth1`，基于 GSplat v1.5.3
`937e29912570c372bed6747a5c9bf85fed877bae`。在现有 PyTorch 2.4.0+cu118、
CUDA Toolkit 11.8 和 H100 上独立构建。补丁从 PR #932 的
`d948d5c0344bbba11569d610a9b77fee55c18ca4` 移植了
相机 Z 的构造 `w_M · (u,v,1)`、深度通道识别，以及期望深度、中值和畸变的
交点 Z 梯度路由。 [GSplat 补丁](../renderer/patches/gsplat-1.5.3-ray-depth.patch) · [PR #932](https://github.com/nerfstudio-project/gsplat/pull/932)

按 Inria 前向，面元的屏幕低通权重也使用同一个交点 Z，前后向一致地检查
交点的有限性和近裁剪。裁剪阈值取 GSplat 的 `near_plane`，本实验使用默认 0.01 m。
按 Dynhor 的 Inria 反向补丁，低通时的深度梯度仍通过 `(u,v)` 和 `w_M`
回到交点几何。alpha 饱和仅限制权重梯度，交点深度仍有梯度。
RGB-only 的每个输入颜色通道参与合成。 [Inria 前向](https://github.com/hbb1/diff-surfel-rasterization/blob/main/cuda_rasterizer/forward.cu) · [Inria 反向补丁](../renderer/patches/inria-ray-depth-backward.patch)

图块排序使用相机空间中心 Z。期望深度是 `ΣwᵢZᵢ / alpha`，中值取入射透射率
仍大于 0.5 的最后一个有效贡献层。TSDF 中值导出要求最终 alpha 至少 0.5。
畸变保留 GSplat 的 `2ΣᵢΣⱼ<ᵢ wᵢwⱼ(Zᵢ−Zⱼ)`。该式在交点次序和中心次序交叉时
会给出负贡献。Inria 使用在映射深度上的平方差。

全分辨率 HO3D 的 `K` 和导出的 `K_open3d` 均用整数像素中心。候选 wrapper
在栅格化前把主点各加 0.5，GSplat 在半整数像素上采样，训练法线和 TSDF
因此使用相同物理射线。降采样沿用 loader 的 PIL 像素中心换算。

## 回放和梯度

六个视角 `0000 0100 0200 0260 0350 0485` 共用同一组衰减版 Inria SH0 面元与物理射线。
深度统计取可见模板前景、两边 alpha 均至少 0.5、两边深度均有效的像素。

| 汇总误差 | Inria | 旧 GSplat | GSplat 交点深度 |
|---|---:|---:|---:|
| 对模板期望深度 P50 / P90，mm | 0.704 / 2.157 | 0.700 / 2.600 | 0.705 / 2.160 |
| 对模板中值深度 P50 / P90，mm | 0.712 / 2.312 | 0.665 / 2.500 | 0.713 / 2.313 |
| 对 Inria 期望深度差 P90，mm | — | 2.917 | 0.00551 |
| 对 Inria 中值深度差 P90，mm | — | 2.871 | 0.000030 |

两次回放的可见前景 RGB/alpha 绝对差 P90 均为约 `6.82e-4 / 3.00e-5`。
钻身与电池壳的旧版期望深度对 Inria 差 P90 分别为 3.41 和 3.10 mm，
候选分别为 0.0060 和 0.0038 mm。回放用于比较固定面元的渲染。
旧 GSplat 的深度相关损失和对应的梯度使用中心 Z。六视角回放先于两组独立训练。
[旧版回放](../exps/nd2_2dgs_gsplat_ray_20261201/replay_legacy/summary.json) · [候选回放](../exps/nd2_2dgs_gsplat_ray_20261201/replay_candidate/summary.json)

H100 上通过倾斜面元主体、低通面元、混合重叠和交叉重叠的解析值，
以及 RGB、alpha、期望深度、中值和畸变对 `T_co` 六个自由度的中心有限差分。
低通分支期望深度对 Y 旋转的自动梯度与有限差分分别为
`0.372639 / 0.372579 m/rad`。RGB-only 的颜色、alpha 和位姿梯度
与 RGB+ED 对应通道一致。公开 API 另验收了 D/ED、带背景的补齐通道、
alpha 饱和时的中值梯度和旧版中心 Z。上游 pytest 套件因环境缺少 pytest 未跑。
[位姿梯度数据](../exps/nd2_2dgs_gsplat_ray_20261201/acceptance.json) · [公开 API 验收](../exps/nd2_2dgs_gsplat_ray_20261201/public_api.log)

## 构建和训练

以下命令从 Dynhor 根目录执行。构建命令使用尚未存在的 checkout 路径。
实际构建位于 `/tmp/dynhor-gsplat-v153`。

```bash
repo="$PWD"
gsplat_src=/tmp/dynhor-gsplat-v153
py=/miniconda/envs/trellis/bin/python
git clone --branch v1.5.3 --recurse-submodules https://github.com/nerfstudio-project/gsplat.git "$gsplat_src"
(
  cd "$gsplat_src"
  test "$(git rev-parse HEAD)" = 937e29912570c372bed6747a5c9bf85fed877bae
  git apply "$repo/3dgs/renderer/patches/gsplat-1.5.3-ray-depth.patch"
  CUDA_HOME=/usr/local/cuda-11.8 TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=10 "$py" setup.py build_ext --inplace
)
```

畸变权重取 `0.15`。固定面元回放中，两后端可见前景畸变绝对值均值分别为
Inria `1.614e-6` 与 GSplat `3.202e-4`，因此用
`30 × 1.614e-6 / 3.202e-4 ≈ 0.15` 匹配初始损失量级。
候选回放约 14.8% 的前景像素出现负畸变值。
短训提前启用两项几何损失，1,100 步导出六视角 mesh，
从 checkpoint 独立重导得到逐字节相同的 mesh。

```bash
run=3dgs/exps/nd2_2dgs_gsplat_ray_20261201
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=8 PYTHONPATH="$gsplat_src" \
  "$py" -u 3dgs/train.py \
  --data-root /tmp/dynhor-nd2-synthetic.VRvSiWwu --sequence ND2 --downscale 1 \
  --start-idx 0 --end-idx 97 --frame-step 1 --val-ids \
  --representation 2dgs --rasterizer gsplat-ray --no-pose-opt --sh-degree 0 --num-points 2000 --seed 0 \
  --densify --means-lr-final-ratio 1 --steps 30000 \
  --normal-loss-weight 0.05 --normal-loss-start 7000 \
  --distortion-loss-weight 0.15 --distortion-loss-start 3000 \
  --export-mesh --mesh-depth-mode expected --mesh-voxel-size 0.001 --mesh-sdf-trunc 0.004 \
  --output-dir "$run/formal"
```

训练使用冻结的 `T_co`、随机 AABB 初始化、近零第三轴和 15k 停止增密。
复现脚本包含回放、梯度验收、短训、checkpoint 重导和几何对照的调用命令。
[复现脚本](../exps/nd2_2dgs_gsplat_ray_20261201/reproduce.sh) · [短训日志](../exps/nd2_2dgs_gsplat_ray_20261201/short.log)

## 30k 合成重建验收

候选从随机点完成 30k，训练用时 1,740 秒。15k 后面元数固定在 547,109，
最终 checkpoint 的高斯参数均为有限值。期望深度 TSDF 为 1 mm 体素、4 mm 截断，
97 帧均有有效深度，得到 66,118 个顶点和 128,082 个三角面。
逐帧验证候选与固定学习率 Inria 的 `K_open3d`、`T_co` 完全相同。

| 对模板误差，mm | 固定学习率 Inria | GSplat 交点深度 |
|---|---:|---:|
| 钻身表面 P50 / P90 | 0.443 / 1.116 | 0.451 / 1.243 |
| 夹头表面 P50 / P90 | 0.471 / 1.240 | 0.427 / 1.030 |
| 电池壳表面 P50 / P90 | 0.497 / 1.097 | 0.466 / 1.072 |
| 夹头截面厚度 P50 / P90 | 0.509 / 1.337 | 0.460 / 1.259 |

候选的夹头截面在 canonical X 约 −72 mm 处消除了固定学习率 Inria 的局部凸起，
靠近 −65 mm 的模板转折仍偏平滑。钻身表面 P90 比 Inria 高 0.127 mm，
5 mm 模板覆盖率为 96.11%，Inria 为 96.79%。这组结果通过合成重建、导出和位姿反传验收。
本轮训练保持标注位姿固定，真实数据上的位姿优化效果待后续测量。
[最终 mesh](../exps/nd2_2dgs_gsplat_ray_20261201/formal/mesh_export/mesh.ply) · [训练 checkpoint](../exps/nd2_2dgs_gsplat_ray_20261201/formal/checkpoint.pt) · [夹头截面](../exps/nd2_2dgs_gsplat_ray_20261201/chuck_profile.png) · [完整几何对照](../exps/nd2_2dgs_gsplat_ray_20261201/mesh_comparison.json) · [30k 日志](../exps/nd2_2dgs_gsplat_ray_20261201/formal.log)

## 原装 GSplat 中心 Z 对照

补丁改动位于独立的 GSplat v1.5.3 checkout，训练环境的
`1.5.3+pt24cu118` wheel 仍可直接加载。使用 `--rasterizer gsplat-center`，
Dynhor 仅在 wrapper 中按相同规则给整数中心主点加 0.5，并将原装 wheel 的
期望深度交给 TSDF。历史 `--rasterizer gsplat` 保留原来的内参路径。

原装中心 Z 对照沿用候选的 97 帧、seed 0、随机 AABB 初始化、冻结位姿、
SH0、固定学习率、增密日程、法线权重 0.05 和畸变权重 0.15。相同的畸变权重
使训练配置一致，而深度输入的改变也会改变实际畸变量级。两份 checkpoint
均可用另一种深度模式重导，以观察固定面元时导出深度本身带来的差异。

```bash
run=3dgs/exps/nd2_2dgs_gsplat_ray_20261201
bash "$run/reproduce.sh" center
bash "$run/reproduce.sh" ray-trained-center-export
bash "$run/reproduce.sh" center-trained-ray-export
bash "$run/reproduce.sh" compare-center
```

两份独立训练均完成 30k。中心 Z 训练用时 1,702 秒，15k 后固定在 550,985 个面元，
得到 66,778 个顶点和 129,112 个三角面。两份 30k checkpoint 的训练配置除
`rasterizer` 外完全相同，所有对照逐帧验证了相同的帧 ID、`K_open3d` 与
`T_co`。每份导出均使用期望深度与 1 mm / 4 mm TSDF。

| 对模板误差，mm | 中心 Z 训练及导出 | 交点 Z 训练及导出 | 中心 Z 训练、交点 Z 导出 | 交点 Z 训练、中心 Z 导出 |
|---|---:|---:|---:|---:|
| 钻身表面 P50 / P90 | 0.499 / 2.262 | 0.451 / 1.243 | 0.519 / 1.621 | 0.622 / 2.676 |
| 夹头表面 P50 / P90 | 0.378 / 0.980 | 0.427 / 1.030 | 0.450 / 1.029 | 0.448 / 1.158 |
| 电池壳表面 P50 / P90 | 0.421 / 1.245 | 0.466 / 1.072 | 0.533 / 1.139 | 0.569 / 1.999 |
| 夹头截面厚度 P50 / P90 | 0.958 / 1.703 | 0.460 / 1.259 | 0.470 / 1.244 | 1.263 / 2.334 |

原装中心 Z 在合成数据上也能重建出亚毫米中位误差的主体。交点 Z 明显降低钻身 P90，
钻身 2 mm 模板覆盖率由 84.92% 提到 91.40%。夹头的最近表面距离略高，截面
厚度更接近模板。固定中心 Z checkpoint 改用交点深度导出已降低钻身 P90，
用交点深度完整训练还能继续降低钻身 P90。两种光栅器在相同的冻结合成相机下
仍有几何差异。此前真实 ND2 与合成数据同时改变了图像、光照、模糊和部分掩码，
这一对照未估计真实数据中位姿误差的单独贡献。
[中心 Z mesh](../exps/nd2_2dgs_gsplat_ray_20261201/center/mesh_export/mesh.ply) · [中心 Z checkpoint](../exps/nd2_2dgs_gsplat_ray_20261201/center/checkpoint.pt) · [四组导出指标](../exps/nd2_2dgs_gsplat_ray_20261201/center_comparison/mesh_comparison.json) · [截面对照](../exps/nd2_2dgs_gsplat_ray_20261201/center_comparison/chuck_profile.png)

## 真实 ND2 的位姿优化

两组使用相同的真实 HO3D RGB、掩码和标注位姿，86 帧训练、11 帧留出。
使用 `gsplat-ray`、SH0 和相同的固定中心学习率、几何损失与增密日程。
从同一份 7k 固定位姿 checkpoint 分叉，一组继续冻结 `T_co`，另一组开启
`--pose-opt --pose-lr 1e-5`，各跑到 30k。采用训练位姿与期望深度做 1 mm / 4 mm TSDF。

| 指标 | 固定标注位姿 | 联合优化位姿 |
|---|---:|---:|
| 钻身对模板 P50 / P90，mm | 2.060 / 6.094 | 1.565 / 5.159 |
| 夹头对模板 P50 / P90，mm | 2.816 / 6.106 | 2.753 / 5.894 |
| 电池壳对模板 P50 / P90，mm | 3.014 / 5.285 | 2.916 / 5.689 |
| 留出前景 PSNR，dB | 26.03 | 23.19 |
| 留出轮廓 IoU | 0.897 | 0.880 |

优化组的钻身误差降幅最大，夹头小幅改善，电池壳 P90 和覆盖率退化。
86 帧均更新了位姿，相对标注的平移变化 P50 / P90 为 4.806 / 8.282 mm，
旋转为 0.333 / 0.934°。两组留出指标均使用原始标注外参，因此下降也可能受
学习后的几何与这些外参错位影响。这些改变量衡量相对标注的位姿更新。
绝对位姿准确度仍缺少独立实测参照。

优化后的真实 mesh 与官方模板仍有毫米级差距。三个部位的中位误差为
1.565–2.916 mm，合成 30k 交点 Z 的对应范围为 0.427–0.466 mm。
真实和合成实验的帧划分、图像外观和掩码也有差异，这两个范围只用来说明当前
可见的质量差距。 [真实 ND2 指标](../exps/nd2_real_gsplat_ray_pose_20261201/comparison.json) · [训练命令](../exps/nd2_real_gsplat_ray_pose_20261201/train_pair.sh)

### 后续改进顺序

1. 先复查位姿更新较大的帧在时间上的连续性，以及真实 RGB、掩码和渲染轮廓的对齐。
   报告原标注外参的留出指标，并对少数留出帧单独拟合位姿后诊断，冻结高斯，
   将诊断结果与常规留出评估分开报告。
2. 若逐帧残差存在明显漂移或跳变，优先对比有约束的位姿更新。以标注为软先验，
   分别按米和弧度约束平移与旋转，检查学习率和更新幅度。对连续且观测可靠的
   帧再考虑相邻残差约束，保留物体真实的快速转动。
3. 若真实 RGB 和遮挡边界仍主导误差，先冻结已建立的高斯形状做一段位姿精化，
   再以较小学习率联合微调。位姿监督优先使用可靠的可见轮廓和跨帧对应，
   降低手部遮挡、反光、模糊及低置信掩码边界的权重。
4. 每次只改一个因素，继续比较同口径 mesh、模板覆盖率、位姿改变量及留出表现。
   MC6 先复用现有配置检查这套位姿优化在另一个物体上的表现。

### MC6 复验

按 `[0:100:2]` 取 50 帧，沿用 loader 的每八帧留一规则，44 帧训练、6 帧留出。
其余训练和导出配置沿用真实 ND2。两组从同一份 7k checkpoint 在两张 H100
并行训练到 30k。使用 HO3D 的 `003_cracker_box` 模板，在原标注物体坐标系直接评估。

| 指标 | 固定标注位姿 | 联合优化位姿 |
|---|---:|---:|
| Mesh 对模板表面误差 P50 / P90，mm | 3.541 / 13.025 | 2.627 / 9.524 |
| 可见模板表面 5 mm 覆盖率 | 88.87% | 87.69% |
| 最大连通分量之外的面积 | 2.38% | 1.12% |
| 留出前景 PSNR，dB | 20.89 | 17.81 |
| 留出轮廓 IoU | 0.954 | 0.950 |

优化组相对标注位姿的平移变化中位数为 4.285 mm，旋转为 0.390°。
MC6 复现了优化后表面误差降低、使用原始外参的留出指标下降这一趋势。
同时，可见模板覆盖率下降了 1.18 个百分点，说明几何误差和覆盖率需要一起比较。
[MC6 训练命令](../exps/mc6_real_gsplat_ray_pose_20261201/train_pair.sh) · [固定位姿 mesh](../exps/mc6_real_gsplat_ray_pose_20261201/fixed/mesh_export/mesh.ply) · [优化位姿 mesh](../exps/mc6_real_gsplat_ray_pose_20261201/pose_opt/mesh_export/mesh.ply) · [完整 MC6 指标](../exps/mc6_real_gsplat_ray_pose_20261201/comparison.json)

### MC6 从头优化与剩余伪影

在相同 50 帧、SH3、30k 和 `gsplat-ray` 下，从第一步开启位姿优化相较 7k 后开启，
mesh 到模板的 P50 / P90 由 2.58 / 10.79 mm 降至 2.28 / 8.49 mm，
47 个共同有效视角的大面平面残差 P90 由 3.58 mm 降至 2.37 mm，5 mm 覆盖率
由 83.05% 降至 82.18%。新 GSplat 训练据此默认从第一步开启。该对照改变的是
开启时机和累计更新步数。 [正反面灰模](../exps/mc6_real_gsplat_ray_pose_sh3_from_start_all50_20261202/pose_schedule_mesh_faces.png) · [完整指标](../exps/mc6_real_gsplat_ray_pose_sh3_from_start_all50_20261202/pose_schedule_comparison.json)

现成的 CoTracker 轨迹给出了独立于 Dynhor 光度损失的相对位姿诊断。
取相隔 8 个原始帧的 23 个有足够基线的帧对，只统计两端可见且落在腐蚀后的物体掩码内的
43,478 条匹配。用各方法自己的内参和外参计算 Sampson 距离的平方根，标注、
7k 后优化、从头优化、已有 NeuS 100k 位姿的汇总 P50 / P90 分别为
2.41 / 7.12、0.79 / 2.77、0.64 / 2.03、0.46 / 1.51 px。
这衡量的是这些可见短基线帧对的相对对齐，受轨迹误差影响，对全局尺度和共同刚体变换不敏感。
Dynhor 训练中未使用这些轨迹，NeuS 历史运行的匹配数据来源未完整复核。
[轨迹诊断](../exps/mc6_real_gsplat_ray_pose_sh3_from_start_all50_20261202/track_pose_diagnostic.json)

从头优化后，单帧大面仍会弯折。刚体变换只会移动深度点组，无法消除同一张深度图内部
相对最佳拟合平面的起伏。之前的 SH0 诊断，在相同外参、像素支持与 TSDF 参数下
用模板射线深度替换渲染深度，融合 P90 由 9.41 mm 降到 0.09 mm。
这定位了融合前的深度形变，早期位姿误差、光照与遮挡仍可通过训练影响该形变。
纸盒转动时相对灯光改变，SH3 以视向为输入，无法显式表示手影、帧间曝光和物体相对灯光的变化。
[深度与融合对照](../exps/mc6_real_gsplat_ray_pose_20261201/artifact_analysis/mesh_faces.png) · [Ref-NeRF](https://openaccess.thecvf.com/content/CVPR2022/html/Verbin_Ref-NeRF_Structured_View-Dependent_Appearance_for_Neural_Radiance_Fields_CVPR_2022_paper.html)

HO-3D v3 的标注来自自动优化。HOnnotate 原论文单相机与多相机标注的物体平均
mesh 差异为 4.5 mm，这是不同设置间的差异，MC6 单序列的绝对位姿误差仍未知。
原版 2DGS 在已标定的 DTU 上报告 0.80 mm Chamfer，NeuS 为 0.84 mm。
这说明高斯表面能在该设置下达到类似精度，论文数据也未建立两种方法对同等位姿噪声的敏感度排序。
PoRF 在 DTU 的 NeuS 系位姿消融中，直接联合优化将旋转误差由 0.65° 降至 0.38°，
平移误差却由 1.03 mm 升至 2.67 mm，加入共享残差和对极约束后为 0.14° 和 1.02 mm。
[HO-3D v3](https://arxiv.org/html/2107.00887) · [HOnnotate 表 3](https://openaccess.thecvf.com/content_CVPR_2020/papers/Hampali_HOnnotate_A_Method_for_3D_Annotation_of_Hand_and_Object_CVPR_2020_paper.pdf#page=8) · [2DGS 表 1](https://arxiv.org/html/2403.17888#S6) · [PoRF 表 6](https://arxiv.org/html/2310.07449#A1.SS5)

本仓库的 MC6 NeuS 对照用估计位姿文件初始化，训练目标配置了对应重投影、单目法线
和 Eikonal，且预算为 100k。比较表征时应使用共同的冻结外参、帧和监督。
当前 GSplat 的优先改进是用可信物体匹配约束相对位姿，弱约束绝对漂移与尺度，
并用未参与优化的帧对衡量对齐。若对齐变好但大面仍起伏，再在同一组冻结位姿下
验证跨视角深度或法线一致性。3R-GS 使用共享位姿残差和早期对极损失，
PGSR 则在 2DGS 上验证了多视图一致性对几何的增益。
[NeuS MC6 配置](../../NeuS/ho3d_confs_new/exp_MC6.conf) · [3R-GS](https://arxiv.org/html/2504.04294v1) · [PGSR 多视角消融](https://arxiv.org/html/2406.06521)
