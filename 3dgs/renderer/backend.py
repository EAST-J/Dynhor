"""Choose a rasterizer for training, evaluation and mesh export."""

from functools import partial
from importlib.metadata import version

import torch

from models.gaussian_model import render_parameters
from renderer import gsplat_2dgs_renderer, gsplat_renderer, inria_2dgs_renderer


def get_renderer(representation, rasterizer):
    if rasterizer == "gsplat":
        if representation == "3dgs":
            return gsplat_renderer.render
        if representation == "2dgs":
            return gsplat_2dgs_renderer.render
    if rasterizer in ("gsplat-center", "gsplat-ray") and representation == "2dgs":
        return partial(
            gsplat_2dgs_renderer.render, integer_pixel_centers=True,
            use_intersection_depth=rasterizer == "gsplat-ray",
        )
    if rasterizer == "inria" and representation == "2dgs":
        return inria_2dgs_renderer.render
    raise ValueError(f"Unsupported representation and rasterizer: {representation}, {rasterizer}")


def render_gaussians(
    gaussians, T_co, K, width, height, sh_degree=0, *, rasterize,
    appearance=None, embed_index=None, **render_options,
):
    colors = None
    if appearance is not None:
        camera_center = -(T_co[:3, :3].T @ T_co[:3, 3])
        dirs = gaussians["means"][None] - camera_center
        embed_ids = None if embed_index is None else torch.tensor([embed_index], device=dirs.device)
        residual = appearance(gaussians["features"], embed_ids, dirs)
        colors = (gaussians["colors"][None] + residual).sigmoid()
        sh_degree = None
    return rasterize(
        render_parameters(gaussians, colors), T_co, K, width, height,
        sh_degree=sh_degree, **render_options,
    )


def rasterizer_version(rasterizer):
    if rasterizer == "inria":
        return version("diff-surfel-rasterization")
    from gsplat import __version__

    # Report the imported checkout, which may shadow an installed wheel.
    return __version__


def uses_integer_pixel_centers(rasterizer):
    return rasterizer in ("inria", "gsplat-center", "gsplat-ray")
