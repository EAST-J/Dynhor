"""Single-view adapter for the original 2D Gaussian Splatting rasterizer."""

import torch
from torch.nn import functional as F


def _projection_matrix(K, width, height):
    # Inria maps NDC to integer pixel centers with scale size / 2 and offset (size - 1) / 2.
    projection = K.new_zeros((4, 4))
    projection[0, :3] = K[0] * (2 / width)
    projection[1, :3] = K[1] * (2 / height)
    projection[0, 2] += 1 / width - 1
    projection[1, 2] += 1 / height - 1
    near, far = 0.2, 100.0  # Match the clipping and distortion constants in CUDA.
    projection[2, 2] = far / (far - near)
    projection[2, 3] = -near * projection[2, 2]
    projection[3, 2] = 1
    return projection


def _surface_normals(depth, K):
    height, width = depth.shape
    y, x = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype),
        torch.arange(width, device=depth.device, dtype=depth.dtype), indexing="ij",
    )
    pixels = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    inverse_K, _ = torch.linalg.inv_ex(K)
    points = (pixels @ inverse_K.T) * depth[..., None]
    dy = points[2:, 1:-1] - points[:-2, 1:-1]
    dx = points[1:-1, 2:] - points[1:-1, :-2]
    normals = F.normalize(torch.cross(dy, dx, dim=-1), dim=-1)
    return F.pad(normals, (0, 0, 1, 1, 1, 1))


def render(
    gaussians, T_co, K, width, height, sh_degree=0, *, render_mode="RGB", distloss=False,
):
    from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    means = gaussians["means"]
    # CUDA returns NDC gradients. DefaultStrategy takes pixel gradients and rescales them to NDC.
    screen = means.new_zeros((1, len(means), 2), requires_grad=torch.is_grad_enabled())
    means2d = F.pad(screen[0] / means.new_tensor((width / 2, height / 2)), (0, 1))
    settings = GaussianRasterizationSettings(
        image_height=height,
        image_width=width,
        # The projection sets the intrinsics. These legacy fields only recover W/H in backward.
        tanfovx=1.0,
        tanfovy=1.0,
        bg=means.new_zeros(3),
        scale_modifier=1.0,
        viewmatrix=T_co.T.contiguous(),
        projmatrix=(_projection_matrix(K, width, height) @ T_co).T.contiguous(),
        sh_degree=sh_degree,
        campos=-(T_co[:3, :3].T @ T_co[:3, 3]),
        prefiltered=False,
        debug=False,
    )
    rgb, radii, maps = GaussianRasterizer(raster_settings=settings)(
        means3D=means,
        means2D=means2d,
        shs=gaussians["colors"],
        opacities=gaussians["opacities"][:, None],
        scales=gaussians["scales"][:, :2].contiguous(),
        rotations=gaussians["quats"],
    )
    image = rgb.permute(1, 2, 0)
    alpha = maps[1]
    info = {
        "gradient_2dgs": screen,
        "radii": radii[None, :, None].expand(-1, -1, 2),
        "gaussian_ids": None,
        "width": width,
        "height": height,
        "n_cameras": 1,
    }
    if render_mode == "RGB+ED":
        depth = maps[0] / alpha.clamp_min(1e-10)
        image = torch.cat((image, depth[..., None]), dim=-1)
        info.update(
            median_depth=maps[5],
            render_normals=maps[2:5].permute(1, 2, 0),
            surface_normals=_surface_normals(depth, K),
        )
    if distloss:
        info["render_distort"] = maps[6][None, ..., None]
    return image, alpha, info
