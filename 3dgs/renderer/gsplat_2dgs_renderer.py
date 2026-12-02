"""A single-view wrapper for GSplat 2D Gaussian rasterization."""


def render(
    gaussians, T_co, K, width, height, sh_degree=0, *, render_mode="RGB", distloss=False,
    integer_pixel_centers=False, use_intersection_depth=False,
):
    from gsplat import rasterization_2dgs

    depth_options = {}
    if integer_pixel_centers:
        # Convert integer-centered HO3D intrinsics to GSplat's convention.
        K = K.clone()
        K[:2, 2] += 0.5
    if use_intersection_depth:
        depth_options["use_intersection_depth"] = True

    image, alpha, normals, surface_normals, _, median, info = rasterization_2dgs(
        **gaussians,
        viewmats=T_co.unsqueeze(0),
        Ks=K.unsqueeze(0),
        width=width,
        height=height,
        sh_degree=sh_degree,
        packed=False,
        render_mode=render_mode,
        depth_mode="expected",
        distloss=distloss,
        **depth_options,
    )
    if render_mode == "RGB+ED":
        info["median_depth"] = median[0, ..., 0]
        info["render_normals"] = normals[0]
        info["surface_normals"] = surface_normals
    return image[0], alpha[0, ..., 0], info
