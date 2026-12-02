"""Initial parameters and render inputs for one canonical set of 3D Gaussians."""

import math

import torch
from torch import nn


def initialize_gaussians(points, colors, sh_degree=0, *, planar=False):
    """Initialize scales from the three nearest points, as in GSplat."""
    distances = torch.cdist(points, points)
    distances.fill_diagonal_(float("inf"))
    neighbors = distances.topk(3, largest=False).values
    log_scales = neighbors.square().mean(dim=-1).sqrt().clamp_min(1e-6).log()
    log_scales = log_scales[:, None].repeat(1, 3)
    if planar:
        # Keep normal-axis displacement negligible in GSplat's three-axis split.
        log_scales[:, 2] = math.log(1e-6)  # meters
    sh0 = ((colors - 0.5) / 0.28209479177387814).unsqueeze(1)
    gaussians = nn.ParameterDict(
        {
            "means": nn.Parameter(points),
            "scales": nn.Parameter(log_scales),
            "quats": nn.Parameter(torch.rand(len(points), 4, device=points.device)),
            "opacities": nn.Parameter(points.new_full((len(points),), 0.1).logit()),
            "sh0": nn.Parameter(sh0),
        }
    )
    if sh_degree > 0:
        num_higher_bases = (sh_degree + 1) ** 2 - 1
        gaussians["shN"] = nn.Parameter(colors.new_zeros((len(points), num_higher_bases, 3)))
    return gaussians


def render_parameters(gaussians):
    colors = gaussians["sh0"]
    if "shN" in gaussians:
        colors = torch.cat((colors, gaussians["shN"]), dim=1)
    return {
        "means": gaussians["means"],
        "scales": gaussians["scales"].exp(),
        "quats": gaussians["quats"],
        "opacities": gaussians["opacities"].sigmoid(),
        "colors": colors,
    }
