"""A single-view wrapper for GSplat 3D Gaussian rasterization."""


def render(gaussians, T_co, K, width, height, sh_degree=0, *, render_mode="RGB"):
    from gsplat import rasterization

    image, alpha, info = rasterization(
        **gaussians,
        viewmats=T_co.unsqueeze(0),
        Ks=K.unsqueeze(0),
        width=width,
        height=height,
        sh_degree=sh_degree,
        packed=False,
        render_mode=render_mode,
    )
    return image[0], alpha[0, ..., 0], info
