"""Fit canonical 3D or 2D Gaussians to HO3D using annotated object poses."""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from datasets.hoi_dataset import HOIDataset
from models.appearance import AppearanceOptModule
from models.gaussian_model import initialize_gaussians, rgb_to_sh
from models.object_pose import ObjectPoseRefiner
from renderer.backend import get_renderer, rasterizer_version, render_gaussians, uses_integer_pixel_centers
from renderer.gsplat_renderer import render
from renderer.mesh_export import DEFAULT_SDF_TRUNC, DEFAULT_VOXEL_SIZE, EmptyMeshError, export_mesh


def frame_split(dataset, train_ids, val_ids):
    available = dataset.frame_ids
    val_ids = [] if val_ids is None else val_ids
    if train_ids is None:
        train_ids = [frame_id for frame_id in available if frame_id not in val_ids]
    if not train_ids:
        raise ValueError("The training split is empty")
    if set(train_ids) & set(val_ids):
        raise ValueError("Training and validation frames must be disjoint")
    missing = set(train_ids + val_ids) - set(available)
    if missing:
        raise ValueError(f"Requested frames outside the selected RGB, SAM, and GT set: {sorted(missing)}")
    return train_ids, val_ids


def resolve_pose_opt(requested, rasterizer, checkpoint_settings=None):
    if requested is not None:
        return requested
    if checkpoint_settings is not None:
        return checkpoint_settings.get("pose_opt", False)
    return rasterizer != "inria"


def render_frame(gaussians, frame, device, sh_degree=0, *, rasterize=render, **render_options):
    height, width = frame["rgb"].shape[:2]
    return render_gaussians(
        gaussians,
        frame["T_co"].to(device),
        frame["K"].to(device),
        width,
        height,
        sh_degree=sh_degree,
        rasterize=rasterize,
        **render_options,
    )


def masked_l1(prediction, target, mask):
    error = (prediction - target)[mask]
    return error.abs().sum() / max(error.numel(), 1)


def normal_consistency_loss(info, depth, alpha, visible):
    # The depth-based normal uses the four neighbors of each interior pixel.
    valid = visible & (alpha >= 0.5) & depth.isfinite() & (depth > 0)
    normal_mask = (
        valid[1:-1, 1:-1]
        & valid[:-2, 1:-1] & valid[2:, 1:-1]
        & valid[1:-1, :-2] & valid[1:-1, 2:]
    )
    render_normals = info["render_normals"][1:-1, 1:-1][normal_mask]
    surface_normals = info["surface_normals"][1:-1, 1:-1][normal_mask]
    confidence = alpha.detach()[1:-1, 1:-1][normal_mask]
    error = 1 - (render_normals * surface_normals).sum(dim=-1) * confidence
    return error.sum() / max(error.numel(), 1)


def monocular_normal_loss(render_normals, target, T_co, alpha, visible):
    interior = F.avg_pool2d(visible[None, None].float(), 3, stride=1, padding=1)[0, 0] == 1
    target_length = target.norm(dim=-1)
    # Quantized unit vectors have length near one. This also excludes blank pixels.
    valid = interior & (alpha.detach() >= 0.5) & (target_length > 0.9) & (target_length < 1.1)
    prediction = render_normals[valid]
    length = prediction.norm(dim=-1)
    usable = length.isfinite() & (length > 1e-6)
    # GSplat returns camera-facing normals in canonical axes.
    prediction = F.normalize(prediction[usable] @ T_co[:3, :3].T, dim=-1)
    target = F.normalize(target[valid][usable], dim=-1)
    error = 1 - (prediction * target).sum(dim=-1).clamp(-1, 1)
    return error.sum() / max(error.numel(), 1)


@torch.no_grad()
def evaluate(gaussians, dataset, indices, output_dir, device, sh_degree=0, *, rasterize=render, appearance=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    scores = {}
    for index in indices:
        frame = dataset[index]
        rgb, alpha, _ = render_frame(
            gaussians, frame, device, sh_degree, rasterize=rasterize, appearance=appearance,
        )
        rgb, alpha = rgb.cpu(), alpha.cpu()
        visible = frame["visible_mask"]
        valid = visible | frame["background_mask"]
        squared_error = (rgb[visible] - frame["rgb"][visible]).square()
        psnr = None
        if squared_error.numel():
            psnr = (-10 * squared_error.mean().clamp_min(1e-10).log10()).item()
        silhouette = (alpha >= 0.5) & valid
        union = (silhouette | visible).sum().item()
        iou = (silhouette & visible).sum().item() / union if union else 1.0
        scores[frame["frame_id"]] = {"psnr": psnr, "iou": iou}

        comparison = torch.cat((frame["rgb"], rgb, alpha[..., None].expand_as(rgb)), dim=1)
        image = (comparison.clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        Image.fromarray(image).save(output_dir / f"{frame['frame_id']}.png")

    averages = {}
    for key in ("psnr", "iou"):
        values = [score[key] for score in scores.values() if score[key] is not None]
        averages[key] = sum(values) / len(values) if values else None
    return {"frames": scores, "mean": averages}


def save_checkpoint(
    path, gaussians, optimizers, strategy_state, step, settings, seconds,
    *, pose_refiner=None, pose_optimizer=None, appearance=None, app_optimizers=None,
):
    checkpoint = {
        "gaussians": gaussians.state_dict(),
        "optimizers": {name: opt.state_dict() for name, opt in optimizers.items()},
        "strategy_state": strategy_state,
        "step": step,
        "settings": settings,
        "rasterizer_version": rasterizer_version(settings["rasterizer"]),
        "seconds": seconds,
        "cuda_rng": torch.cuda.get_rng_state(),
    }
    if pose_refiner is not None:
        checkpoint["pose_refiner"] = pose_refiner.state_dict()
        checkpoint["pose_optimizer"] = pose_optimizer.state_dict()
    if appearance is not None:
        checkpoint["appearance"] = appearance.state_dict()
        checkpoint["app_optimizers"] = {name: opt.state_dict() for name, opt in app_optimizers.items()}
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def export_run_mesh(args, gaussians, dataset, train_ids, settings, pose_refiner, *, appearance=None, step=None):
    output_dir = args.output_dir / "mesh_export"
    if step is not None:
        output_dir = output_dir / f"step_{step:06d}"
    mesh_path = export_mesh(
        gaussians, dataset, train_ids, output_dir,
        sh_degree=settings.get("sh_degree", 0), pose_refiner=pose_refiner, frame_ids=args.mesh_frame_ids,
        appearance=appearance,
        representation=settings.get("representation", "3dgs"),
        rasterizer=settings.get("rasterizer", "gsplat"), depth_mode=args.mesh_depth_mode,
        alpha_threshold=args.mesh_alpha_threshold, depth_max=args.mesh_depth_max,
        voxel_size=args.mesh_voxel_size, sdf_trunc=args.mesh_sdf_trunc,
        save_frames=step is None, length_unit=dataset.length_unit,
    )
    print(f"Exported TSDF mesh to {mesh_path}")


def export_checkpoint_mesh(args):
    checkpoint = torch.load(args.export_checkpoint, map_location="cpu", weights_only=True)
    settings = checkpoint["settings"]
    train_ids = settings["train_ids"]
    # The saved IDs define the split and the pose rows, even for a custom training slice.
    data_root = args.data_root if args.data_root is not None else Path(settings["data_root"])
    dataset = HOIDataset(
        data_root, settings["sequence"], settings["downscale"],
        integer_pixel_centers=uses_integer_pixel_centers(settings.get("rasterizer", "gsplat")),
        **settings.get("dataset_options", {}),
    )
    device = torch.device("cuda")
    gaussians = {name: value.to(device) for name, value in checkpoint["gaussians"].items()}
    pose_refiner = None
    if settings.get("pose_opt", False):
        pose_refiner = ObjectPoseRefiner(len(train_ids)).to(device)
        pose_refiner.load_state_dict(checkpoint["pose_refiner"])
    appearance = None
    if settings.get("app_opt", False):
        appearance = AppearanceOptModule(len(train_ids), settings["sh_degree"]).to(device)
        appearance.load_state_dict(checkpoint["appearance"])
    del checkpoint
    export_run_mesh(args, gaussians, dataset, train_ids, settings, pose_refiner, appearance=appearance)


def train(args):
    import gsplat
    from gsplat.strategy import DefaultStrategy

    is_2dgs = args.representation == "2dgs"
    rasterize = get_renderer(args.representation, args.rasterizer)
    device = torch.device("cuda")
    start_idx, end_idx, frame_step = args.start_idx, args.end_idx, args.frame_step
    if args.sequence == "ND2" and (start_idx, end_idx, frame_step) == (None, None, None):
        start_idx, end_idx, frame_step = 0, 500, 5
    checkpoint = None
    requested_train_ids, requested_val_ids = args.train_ids, args.val_ids
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if requested_train_ids is None:
            requested_train_ids = checkpoint["settings"]["train_ids"]
        if requested_val_ids is None:
            requested_val_ids = checkpoint["settings"]["val_ids"]
    previous_settings = checkpoint["settings"] if checkpoint is not None else {}
    dataset_options = previous_settings.get("dataset_options", {}).copy()
    if args.obj_info_dir is not None:
        dataset_options["obj_info_dir"] = str(args.obj_info_dir.resolve())
    if args.template_mesh is not None:
        dataset_options["template_mesh"] = str(args.template_mesh.resolve())
    if args.initial_bounds is not None:
        dataset_options["initial_bounds"] = args.initial_bounds
    if args.monocular_normal_dir is not None:
        dataset_options["monocular_normal_dir"] = args.monocular_normal_dir
    dataset = HOIDataset(
        args.data_root, args.sequence, args.downscale,
        start_idx=start_idx, end_idx=end_idx, step=1 if frame_step is None else frame_step,
        integer_pixel_centers=uses_integer_pixel_centers(args.rasterizer),
        **dataset_options,
    )
    args.pose_opt = resolve_pose_opt(
        args.pose_opt, args.rasterizer, checkpoint["settings"] if checkpoint is not None else None,
    )
    if args.app_opt is None:
        args.app_opt = checkpoint is not None and checkpoint["settings"].get("app_opt", False)
    if args.app_opt and (args.rasterizer != "gsplat-ray" or args.sh_degree > 3):
        raise ValueError("--app-opt requires gsplat-ray and an SH degree of 0 through 3")
    train_ids, val_ids = frame_split(dataset, requested_train_ids, requested_val_ids)
    mono_weight = args.monocular_normal_loss_weight
    if mono_weight is None:
        mono_weight = previous_settings.get("monocular_normal_loss_weight", 0.0)
    mono_start = args.monocular_normal_loss_start
    if mono_start is None:
        mono_start = previous_settings.get("monocular_normal_loss_start", 7000)
    monocular_settings = {}
    if mono_weight > 0:
        if not is_2dgs or args.rasterizer == "inria":
            raise ValueError("Monocular normal loss requires a GSplat 2DGS rasterizer")
        for frame_id in train_ids:
            path = dataset.monocular_normal_path(frame_id)
            if not path.is_file():
                raise FileNotFoundError(f"Missing monocular normal map: {path}")
        monocular_settings = {
            "monocular_normal_loss_weight": mono_weight,
            "monocular_normal_loss_start": mono_start,
        }
    index_by_id = {frame_id: index for index, frame_id in enumerate(dataset.frame_ids)}
    train_indices = [index_by_id[frame_id] for frame_id in train_ids]
    val_indices = [index_by_id[frame_id] for frame_id in val_ids]
    settings = {
        "data_root": str(args.data_root.resolve()),
        "sequence": args.sequence,
        "downscale": args.downscale,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "num_points": args.num_points,
        "sh_degree": args.sh_degree,
        "rasterizer": args.rasterizer,
        "seed": args.seed,
        "densify": args.densify,
        "pose_opt": args.pose_opt,
        "app_opt": args.app_opt,
        **monocular_settings,
    }
    if dataset_options:
        settings["dataset_options"] = dataset_options
    if args.pose_opt:
        settings["pose_lr"] = args.pose_lr
    decay_end = args.steps
    if args.means_lr_final_ratio < 1:
        settings.update(
            means_lr_final_ratio=args.means_lr_final_ratio,
            means_lr_decay_start=args.means_lr_decay_start,
            means_lr_decay_end=decay_end,
        )
    if is_2dgs:
        settings.update(
            representation=args.representation,
            normal_loss_weight=args.normal_loss_weight,
            normal_loss_start=args.normal_loss_start,
            distortion_loss_weight=args.distortion_loss_weight,
            distortion_loss_start=args.distortion_loss_start,
        )

    bounds_min, bounds_max = dataset.bounds
    extent = bounds_max - bounds_min
    scene_scale = 0.5 * extent.norm().item()
    start_pose_opt = False
    if checkpoint is None:
        torch.manual_seed(args.seed)
        points = bounds_min + torch.rand(args.num_points, 3) * extent
        gaussians = initialize_gaussians(
            points, torch.rand_like(points), sh_degree=args.sh_degree, planar=is_2dgs, app_opt=args.app_opt,
        ).to(device)
    else:
        saved_settings = {
            "sh_degree": 0, "pose_opt": False, "app_opt": False, "rasterizer": "gsplat",
            # Allow a checkpoint without the loss to start monocular supervision.
            **monocular_settings, **previous_settings,
        }
        if "means_lr_decay_end" in settings and "means_lr_decay_end" in saved_settings:
            # Anchor the schedule to the original budget when resuming for more steps.
            decay_end = settings["means_lr_decay_end"] = saved_settings["means_lr_decay_end"]
        if saved_settings.get("representation", "3dgs") != args.representation:
            raise ValueError("--representation must match the checkpoint")
        if saved_settings["rasterizer"] != args.rasterizer:
            raise ValueError("--rasterizer must match the checkpoint")
        if saved_settings["sh_degree"] != args.sh_degree:
            raise ValueError(f"--sh-degree must match the checkpoint ({saved_settings['sh_degree']})")
        if saved_settings["app_opt"] != args.app_opt:
            raise ValueError("Appearance optimization must match the checkpoint")
        if saved_settings["pose_opt"]:
            if not args.pose_opt:
                raise ValueError("--pose-opt is required to resume a pose-optimized checkpoint")
            saved_settings.setdefault("pose_lr", 1e-5)
        elif args.pose_opt:
            # Branch a fixed-pose warmup with the same Gaussian and strategy state.
            start_pose_opt = True
            saved_settings.update(pose_opt=True, pose_lr=args.pose_lr)
        if saved_settings != settings:
            raise ValueError("Resume settings must match the checkpoint")
        gaussians = nn.ParameterDict({
            name: nn.Parameter(value.to(device)) for name, value in checkpoint["gaussians"].items()
        })

    # GSplat's Strategy synchronizes each parameter with its own optimizer.
    learning_rates = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20,
        "features": 2.5e-3,
        "colors": 2.5e-3,
    }
    optimizers = {
        name: torch.optim.Adam([param], lr=learning_rates[name], eps=1e-15)
        for name, param in gaussians.items()
    }
    pose_refiner = pose_optimizer = None
    if args.pose_opt:
        pose_refiner = ObjectPoseRefiner(len(train_indices)).to(device)
        pose_optimizer = torch.optim.Adam(pose_refiner.parameters(), lr=args.pose_lr, weight_decay=1e-6)
    appearance = None
    app_optimizers = {}
    if args.app_opt:
        appearance = AppearanceOptModule(len(train_ids), args.sh_degree).to(device)
        app_optimizers = {
            "embeds": torch.optim.Adam(appearance.embeds.parameters(), lr=1e-2, weight_decay=1e-6),
            "color_head": torch.optim.Adam(appearance.color_head.parameters(), lr=1e-3),
        }

    strategy = None
    strategy_state = None
    if args.densify:
        strategy = DefaultStrategy(key_for_gradient="gradient_2dgs" if is_2dgs else "means2d")
        strategy.check_sanity(gaussians, optimizers)
        strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    start_step, previous_seconds = 0, 0.0
    if checkpoint is not None:
        for name, optimizer in optimizers.items():
            optimizer.load_state_dict(checkpoint["optimizers"][name])
        if pose_refiner is not None and not start_pose_opt:
            pose_refiner.load_state_dict(checkpoint["pose_refiner"])
            pose_optimizer.load_state_dict(checkpoint["pose_optimizer"])
        if appearance is not None:
            appearance.load_state_dict(checkpoint["appearance"])
            for name, optimizer in app_optimizers.items():
                optimizer.load_state_dict(checkpoint["app_optimizers"][name])
        if strategy is not None:
            strategy_state = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in checkpoint["strategy_state"].items()
            }
        start_step = checkpoint["step"]
        previous_seconds = checkpoint["seconds"]
        torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        if args.steps <= start_step:
            raise ValueError(f"--steps is the total step budget and must exceed {start_step}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "checkpoint.pt"
    print(f"{dataset.sequence}: {len(train_indices)} train frames, {len(val_indices)} held out")
    start_time = perf_counter()
    frames_per_epoch = len(train_indices)
    for step in range(start_step, args.steps):
        if args.means_lr_final_ratio < 1 and step >= args.means_lr_decay_start:
            decay_steps = decay_end - args.means_lr_decay_start
            progress = min(1.0, (step + 1 - args.means_lr_decay_start) / decay_steps)
            optimizers["means"].param_groups[0]["lr"] = (
                learning_rates["means"] * args.means_lr_final_ratio ** progress
            )
        epoch, position = divmod(step, frames_per_epoch)
        if step == start_step or position == 0:
            generator = torch.Generator().manual_seed(args.seed + epoch)
            order = torch.randperm(frames_per_epoch, generator=generator).tolist()
        frame_index = order[position]
        frame = dataset[train_indices[frame_index]]
        if pose_refiner is not None:
            frame["T_co"] = pose_refiner(frame["T_co"].to(device), frame_index)
        visible = frame["visible_mask"].to(device)
        known = visible | frame["background_mask"].to(device)
        use_normal = args.normal_loss_weight > 0 and step >= args.normal_loss_start
        use_distortion = args.distortion_loss_weight > 0 and step >= args.distortion_loss_start
        use_monocular = mono_weight > 0 and step >= mono_start
        render_options = {}
        if use_normal or use_distortion or use_monocular:
            render_options = {"render_mode": "RGB+ED", "distloss": use_distortion}
        image, alpha, info = render_frame(
            gaussians, frame, device, args.sh_degree, rasterize=rasterize,
            appearance=appearance, embed_index=frame_index, **render_options,
        )
        if strategy is not None:
            strategy.step_pre_backward(gaussians, optimizers, strategy_state, step, info)
        rgb_loss = masked_l1(image[..., :3], frame["rgb"].to(device), visible)
        alpha_loss = masked_l1(alpha, visible.float(), known)
        loss = rgb_loss + alpha_loss
        if use_normal:
            loss = loss + args.normal_loss_weight * normal_consistency_loss(info, image[..., 3], alpha, visible)
        if use_distortion:
            distortion = info["render_distort"][0, ..., 0][visible]
            loss = loss + args.distortion_loss_weight * distortion.sum() / max(distortion.numel(), 1)
        if use_monocular:
            target = dataset.load_monocular_normal(frame["frame_id"], (visible.shape[1], visible.shape[0]))
            loss = loss + mono_weight * monocular_normal_loss(
                info["render_normals"], target.to(device), frame["T_co"].to(device), alpha, visible,
            )
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if pose_optimizer is not None:
            pose_optimizer.step()
            pose_optimizer.zero_grad(set_to_none=True)
        for optimizer in app_optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if strategy is not None:
            strategy.step_post_backward(
                gaussians, optimizers, strategy_state, step, info, packed=False
            )
        if step == start_step or (step + 1) % 100 == 0 or step + 1 == args.steps:
            print(f"step {step + 1}: loss {loss.item():.4f}, {len(gaussians['means'])} Gaussians")
        if (step + 1) % 1000 == 0 and step + 1 < args.steps:
            seconds = previous_seconds + perf_counter() - start_time
            save_checkpoint(
                checkpoint_path, gaussians, optimizers, strategy_state, step + 1, settings, seconds,
                pose_refiner=pose_refiner, pose_optimizer=pose_optimizer,
                appearance=appearance, app_optimizers=app_optimizers,
            )
        if (args.export_mesh and args.mesh_export_every and step + 1 < args.steps
                and (step + 1) % args.mesh_export_every == 0):
            try:
                export_run_mesh(
                    args, gaussians, dataset, train_ids, settings, pose_refiner,
                    appearance=appearance, step=step + 1,
                )
            except EmptyMeshError as error:
                print(f"Skipping TSDF mesh at step {step + 1}: {error}")

    torch.cuda.synchronize()
    seconds = previous_seconds + perf_counter() - start_time
    save_checkpoint(
        checkpoint_path, gaussians, optimizers, strategy_state, args.steps, settings, seconds,
        pose_refiner=pose_refiner, pose_optimizer=pose_optimizer,
        appearance=appearance, app_optimizers=app_optimizers,
    )
    with torch.no_grad():
        # The PLY previews the shared base color. The full appearance is in the checkpoint.
        sh0 = rgb_to_sh(gaussians["colors"].sigmoid()) if appearance is not None else gaussians["sh0"]
        gsplat.export_splats(
            means=gaussians["means"], scales=gaussians["scales"], quats=gaussians["quats"],
            opacities=gaussians["opacities"], sh0=sh0, shN=gaussians.get("shN", sh0[:, :0, :]),
            format="ply",
            save_to=str(args.output_dir / "gaussians.ply"),
        )
    metrics = {"frames": {}, "mean": {"psnr": None, "iou": None}}
    if val_indices:
        metrics = evaluate(
            gaussians, dataset, val_indices, args.output_dir / "renders", device, args.sh_degree,
            rasterize=rasterize, appearance=appearance,
        )
        print(f"Held-out metrics: {metrics['mean']}")
    metrics.update(
        settings=settings,
        steps=args.steps,
        gaussians=len(gaussians["means"]),
        train_seconds=seconds,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        gsplat_version=gsplat.__version__,
    )
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if args.export_mesh:
        export_run_mesh(args, gaussians, dataset, train_ids, settings, pose_refiner, appearance=appearance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, help="HO3D_v3 or ObjTracker data root")
    parser.add_argument("--sequence", default="ND2")
    parser.add_argument("--obj-info-dir", type=Path, help="Directory of ObjTracker R, T, K files")
    parser.add_argument("--template-mesh", type=Path, help="OBJ used for the ObjTracker poses and initial bounds")
    parser.add_argument(
        "--initial-bounds", type=float, nargs=6, metavar="COORD",
        help="Initial point box in pose coordinates: Xmin Ymin Zmin Xmax Ymax Zmax",
    )
    parser.add_argument("--monocular-normal-dir", help="MoGe subdirectory of the sequence (default: monocular_normal_moge)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000, help="Total optimizer steps")
    parser.add_argument("--num-points", type=int, default=2000)
    parser.add_argument("--representation", choices=("3dgs", "2dgs"), default="3dgs")
    parser.add_argument("--rasterizer", choices=("gsplat", "gsplat-center", "gsplat-ray", "inria"), default="gsplat")
    parser.add_argument(
        "--sh-degree", type=int, choices=range(5), default=0,
        help="Spherical harmonics degree used throughout training (default: 0)",
    )
    parser.add_argument("--downscale", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-idx", type=int, help="First RGB sequence index (inclusive)")
    parser.add_argument("--end-idx", type=int, help="Last RGB sequence index (exclusive)")
    parser.add_argument("--frame-step", type=int, help="Stride in the sorted RGB sequence")
    parser.add_argument("--train-ids", nargs="+", metavar="FRAME")
    parser.add_argument(
        "--val-ids", nargs="*", metavar="FRAME",
        help="Explicit holdout frame IDs. New runs default to no holdout. Resume uses the saved split when omitted.",
    )
    parser.add_argument("--densify", action="store_true")
    parser.add_argument("--means-lr-decay-start", type=int, default=0,
                        help="Completed steps before beginning exponential decay of the center learning rate")
    parser.add_argument("--means-lr-final-ratio", type=float, default=1.0,
                        help="Final center learning rate divided by its initial value (default: 1, constant)")
    parser.add_argument(
        "--pose-opt", action=argparse.BooleanOptionalAction, default=None,
        help="Refine object poses from the first step of new GSplat runs. "
             "Use --no-pose-opt to freeze poses. Resume uses the saved setting when omitted.",
    )
    parser.add_argument("--pose-lr", type=float, default=1e-5, help="Adam learning rate with --pose-opt")
    parser.add_argument(
        "--app-opt", action=argparse.BooleanOptionalAction, default=None,
        help="Optimize per-frame appearance with gsplat-ray. Resume uses the saved setting when omitted.",
    )
    geometry = parser.add_argument_group("2DGS geometry losses")
    geometry.add_argument("--normal-loss-weight", type=float, default=0.0)
    geometry.add_argument("--normal-loss-start", type=int, default=7000, help="Completed steps before enabling the loss")
    geometry.add_argument("--distortion-loss-weight", type=float, default=0.0)
    geometry.add_argument("--distortion-loss-start", type=int, default=3000, help="Completed steps before enabling the loss")
    geometry.add_argument(
        "--monocular-normal-loss-weight", type=float,
        help="Weight for MoGe normal supervision in GSplat 2DGS (default: 0 for new training)",
    )
    geometry.add_argument(
        "--monocular-normal-loss-start", type=int,
        help="Completed steps before enabling MoGe normal supervision (default: 7000 for new training)",
    )
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume", type=Path)
    checkpoint.add_argument("--export-checkpoint", type=Path, help="Export a saved model without training")
    mesh = parser.add_argument_group("TSDF mesh export")
    mesh.add_argument("--export-mesh", action="store_true", help="Export TSDF meshes during and after training")
    mesh.add_argument("--mesh-export-every", type=int, default=10000,
                      help="Training steps between mesh-only snapshots (default: 10000, 0 disables snapshots)")
    mesh.add_argument("--mesh-frame-ids", nargs="+", metavar="FRAME", help="Fuse these training frame IDs")
    mesh.add_argument(
        "--mesh-depth-mode", choices=("expected", "median"),
        help="Depth for fusion (default: expected for 3DGS, median for 2DGS)",
    )
    mesh.add_argument("--mesh-alpha-threshold", type=float, default=0.5)
    mesh.add_argument("--mesh-depth-max", type=float, default=0.70, help="Maximum fusion depth in dataset units")
    mesh.add_argument("--mesh-voxel-size", type=float, default=DEFAULT_VOXEL_SIZE, help="TSDF voxel size in dataset units")
    mesh.add_argument("--mesh-sdf-trunc", type=float, default=DEFAULT_SDF_TRUNC, help="TSDF truncation distance in dataset units")
    args = parser.parse_args()
    if args.export_checkpoint is not None:
        export_checkpoint_mesh(args)
        return
    if args.data_root is None:
        parser.error("--data-root is required for training")
    if args.steps < 1 or args.downscale < 1 or args.num_points < 4:
        parser.error("--steps and --downscale must be positive, and --num-points must be at least 4")
    if args.mesh_export_every < 0:
        parser.error("--mesh-export-every must be nonnegative")
    if not math.isfinite(args.pose_lr) or args.pose_lr <= 0:
        parser.error("--pose-lr must be finite and positive")
    if not 0 < args.means_lr_final_ratio <= 1:
        parser.error("--means-lr-final-ratio must be in (0, 1]")
    if args.means_lr_final_ratio < 1 and not 0 <= args.means_lr_decay_start < args.steps:
        parser.error("--means-lr-decay-start must be nonnegative and less than --steps")
    geometry_weights = (args.normal_loss_weight, args.distortion_loss_weight)
    if any(not math.isfinite(weight) or weight < 0 for weight in geometry_weights):
        parser.error("Geometry loss weights must be finite and nonnegative")
    if min(args.normal_loss_start, args.distortion_loss_start) < 0:
        parser.error("Geometry loss start steps must be nonnegative")
    weight = args.monocular_normal_loss_weight
    if weight is not None and (not math.isfinite(weight) or weight < 0):
        parser.error("--monocular-normal-loss-weight must be finite and nonnegative")
    if args.monocular_normal_loss_start is not None and args.monocular_normal_loss_start < 0:
        parser.error("--monocular-normal-loss-start must be nonnegative")
    if args.rasterizer in ("inria", "gsplat-center", "gsplat-ray") and args.representation != "2dgs":
        parser.error(f"--rasterizer {args.rasterizer} requires --representation 2dgs")
    if args.rasterizer == "inria":
        if args.sh_degree > 3:
            parser.error("The Inria rasterizer supports SH degrees 0 through 3")
        if args.pose_opt:
            parser.error("The Inria rasterizer requires fixed camera poses")
    if args.representation == "3dgs":
        if any(geometry_weights):
            parser.error("Geometry losses require --representation 2dgs")
        if args.export_mesh and args.mesh_depth_mode == "median":
            parser.error("Median mesh depth requires --representation 2dgs")
    train(args)


if __name__ == "__main__":
    main()
