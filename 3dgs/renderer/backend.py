"""Choose a rasterizer for training, evaluation and mesh export."""

from functools import partial
from importlib.metadata import version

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


def rasterizer_version(rasterizer):
    if rasterizer == "inria":
        return version("diff-surfel-rasterization")
    from gsplat import __version__

    # Report the imported checkout, which may shadow an installed wheel.
    return __version__


def uses_integer_pixel_centers(rasterizer):
    return rasterizer in ("inria", "gsplat-center", "gsplat-ray")
