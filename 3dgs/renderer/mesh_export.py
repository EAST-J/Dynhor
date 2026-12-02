"""Export canonical meshes from rendered depths with Open3D TSDF."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from renderer.backend import get_renderer, rasterizer_version, render_gaussians, uses_integer_pixel_centers


DEFAULT_VOXEL_SIZE = 0.001
DEFAULT_SDF_TRUNC = 0.004


class EmptyMeshError(ValueError):
    """The fused depth maps did not produce a surface."""


def _depth_normals(depth, K):
    """Return camera-facing unit normals with zero at invalid stencil pixels."""
    y, x = np.indices(depth.shape, dtype=np.float32)
    points = np.stack(((x - K[0, 2]) * depth / K[0, 0],
                       (y - K[1, 2]) * depth / K[1, 1], depth), axis=-1)
    dx = points[1:-1, 2:] - points[1:-1, :-2]
    dy = points[2:, 1:-1] - points[:-2, 1:-1]
    normals = np.cross(dy, dx)
    center = points[1:-1, 1:-1]
    normals[(normals * center).sum(axis=-1) > 0] *= -1
    length = np.linalg.norm(normals, axis=-1)
    valid = (
        (depth[1:-1, 1:-1] > 0) & (depth[1:-1, 2:] > 0) & (depth[1:-1, :-2] > 0)
        & (depth[2:, 1:-1] > 0) & (depth[:-2, 1:-1] > 0) & (length > 0)
    )
    output = np.zeros_like(points)
    np.divide(normals, length[..., None], out=output[1:-1, 1:-1], where=valid[..., None])
    return output


@torch.no_grad()
def export_mesh(
    gaussians, dataset, train_ids, output_dir, *, sh_degree=0, pose_refiner=None, frame_ids=None,
    representation="3dgs", rasterizer="gsplat", depth_mode=None, appearance=None,
    alpha_threshold=0.5, depth_max=0.70,
    voxel_size=DEFAULT_VOXEL_SIZE, sdf_trunc=DEFAULT_SDF_TRUNC, save_frames=True, length_unit="meters",
):
    """Export a canonical PLY and per-frame depth, normals and camera matrices.

    Pass the raw Gaussian parameters and, when available, the pose refiner whose
    rows correspond to train_ids. frame_ids can select a subset for fusion.
    The dataset must use the chosen rasterizer's pixel-center convention.
    Depth defaults to expected for 3DGS and median for 2DGS.
    Length arguments and saved depths use the dataset scale. Set save_frames=False
    to write only the mesh.
    """
    if not 0 <= alpha_threshold <= 1:
        raise ValueError("The mesh alpha threshold must lie in [0, 1]")
    lengths = (depth_max, voxel_size, sdf_trunc)
    if not np.isfinite(lengths).all() or min(lengths) <= 0:
        raise ValueError("Mesh depth limit, voxel size and TSDF truncation must be finite and positive")
    rasterize = get_renderer(representation, rasterizer)
    is_2dgs = representation == "2dgs"
    if depth_mode is None:
        depth_mode = "median" if is_2dgs else "expected"
    if depth_mode not in ("expected", "median") or (depth_mode == "median" and not is_2dgs):
        raise ValueError("Mesh depth mode must be expected, or median with 2DGS")
    if depth_mode == "median":
        # A median requires the ray to reach half opacity.
        alpha_threshold = max(alpha_threshold, 0.5)
    integer_pixel_centers = uses_integer_pixel_centers(rasterizer)

    train_index = {frame_id: i for i, frame_id in enumerate(train_ids)}
    dataset_index = {frame_id: i for i, frame_id in enumerate(dataset.frame_ids)}
    frame_ids = list(train_ids if frame_ids is None else frame_ids)
    if not frame_ids or len(set(frame_ids)) != len(frame_ids):
        raise ValueError("Mesh export needs a nonempty list of distinct training frame IDs")
    if pose_refiner is not None and len(train_index) != len(train_ids):
        raise ValueError("Pose refinement requires distinct training frame IDs for mesh export")
    missing = set(frame_ids) - (train_index.keys() & dataset_index.keys())
    if missing:
        raise ValueError(f"Mesh frames must be available training frame IDs: {sorted(missing)}")

    import open3d as o3d

    device = gaussians["means"].device
    integration = o3d.pipelines.integration
    volume = integration.ScalableTSDFVolume(
        voxel_length=voxel_size, sdf_trunc=sdf_trunc,
        color_type=integration.TSDFVolumeColorType.RGB8, depth_sampling_stride=1,
    )
    output_dir = Path(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Keep the existing HO3D export keys for consumers of metric depth.
    unit_suffix = "_m" if length_unit == "meters" else ""
    depth_key = f"depth{unit_suffix}"
    metadata = {
        "mesh": "mesh.ply",
        "mesh_coordinates": f"canonical object coordinates in {length_unit}",
        "depth": f"{depth_key} is filtered camera Z in {length_unit}; zero is invalid",
        "normal": "normals_camera are depth-derived camera-facing unit vectors in pinhole camera axes; [0, 0, 0] is invalid",
        "pose": "T_co maps canonical object points to pinhole camera coordinates",
        "intrinsics": (
            "K and K_open3d use integer pixel centers" if integer_pixel_centers
            else "K uses GSplat half-integer pixel centers; K_open3d uses Open3D integer pixel centers"
        ),
        "pose_refined": pose_refiner is not None,
        "representation": representation,
        "rasterizer": rasterizer,
        "rasterizer_version": rasterizer_version(rasterizer),
        "depth_mode": depth_mode,
        "sh_degree": sh_degree,
        "alpha_threshold": alpha_threshold,
        f"depth_max{unit_suffix}": depth_max,
        f"voxel_size{unit_suffix}": voxel_size,
        f"sdf_trunc{unit_suffix}": sdf_trunc,
        "frames": [],
    }
    if appearance is not None:
        metadata["appearance_embedding"] = "zero"
    if integer_pixel_centers and rasterizer.startswith("gsplat"):
        metadata["intrinsics"] += ". The GSplat wrapper adds 0.5 to the rasterization principal point"
    # Stage the complete export before publishing results at the requested path.
    with TemporaryDirectory(dir=output_dir.parent) as staging:
        staging = Path(staging)
        if save_frames:
            (staging / "frames").mkdir()
        for frame_id in frame_ids:
            frame = dataset[dataset_index[frame_id]]
            height, width = frame["rgb"].shape[:2]
            T_co = frame["T_co"].to(device)
            if pose_refiner is not None:
                T_co = pose_refiner(T_co, train_index[frame_id])
            image, alpha, info = render_gaussians(
                gaussians, T_co, frame["K"].to(device), width, height,
                sh_degree=sh_degree, rasterize=rasterize, appearance=appearance, render_mode="RGB+ED",
            )
            z = info["median_depth"] if depth_mode == "median" else image[..., 3]
            visible = frame["visible_mask"].to(device)
            valid = visible & (alpha >= alpha_threshold) & z.isfinite() & (z > 0) & (z < depth_max)
            depth = torch.where(valid, z, 0).cpu().numpy()
            extrinsic = T_co.cpu().numpy().astype(np.float64)
            K = frame["K"].cpu().numpy()
            K_open3d = K.astype(np.float64)
            if not integer_pixel_centers:
                K_open3d[:2, 2] -= 0.5
            valid_pixels = int(np.count_nonzero(depth))
            if save_frames:
                normals = _depth_normals(depth, K_open3d)
                path = Path("frames") / f"{frame_id}.npz"
                np.savez_compressed(staging / path, normals_camera=normals, K=K, K_open3d=K_open3d,
                                    T_co=extrinsic, **{depth_key: depth})
                metadata["frames"].append({
                    "frame_id": frame_id,
                    "path": path.as_posix(),
                    "visible_pixels": int(frame["visible_mask"].sum().item()),
                    "valid_depth_pixels": valid_pixels,
                })
            if valid_pixels:
                camera = o3d.camera.PinholeCameraIntrinsic(
                    width, height, K_open3d[0, 0], K_open3d[1, 1], K_open3d[0, 2], K_open3d[1, 2],
                )
                color = (image[..., :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().contiguous().numpy()
                rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                    o3d.geometry.Image(color), o3d.geometry.Image(depth),
                    depth_scale=1.0, depth_trunc=depth_max, convert_rgb_to_intensity=False,
                )
                volume.integrate(rgbd, camera, extrinsic)

        mesh = volume.extract_triangle_mesh()
        if not mesh.has_triangles():
            raise EmptyMeshError("TSDF produced an empty mesh. Check the selected views and depth filters.")
        mesh.compute_vertex_normals()
        mesh_path = staging / metadata["mesh"]
        if not o3d.io.write_triangle_mesh(str(mesh_path), mesh):
            raise OSError(f"Could not write TSDF mesh to {output_dir / mesh_path.name}")
        output_mesh = output_dir / mesh_path.name
        if not save_frames:
            output_dir.mkdir(exist_ok=True)
            mesh_path.replace(output_mesh)
            return output_mesh
        metadata["mesh_vertices"] = len(mesh.vertices)
        metadata["mesh_triangles"] = len(mesh.triangles)
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

        frames_dir = output_dir / "frames"
        metadata_path = output_dir / "metadata.json"
        frames_dir.mkdir(parents=True, exist_ok=True)
        previous_frames = set()
        if metadata_path.is_file():
            previous_metadata = json.loads(metadata_path.read_text())
            previous_frames = {entry["frame_id"] for entry in previous_metadata["frames"]}
        for entry in metadata["frames"]:
            path = Path(entry["path"])
            (staging / path).replace(output_dir / path)
        mesh_path.replace(output_mesh)
        for frame_id in previous_frames.difference(frame_ids):
            (frames_dir / Path(f"{frame_id}.npz").name).unlink(missing_ok=True)
        (staging / "metadata.json").replace(metadata_path)
    return output_dir / metadata["mesh"]
