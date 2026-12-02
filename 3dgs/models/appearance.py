"""Per-frame appearance head adapted from the GSplat v1.5.3 2DGS example."""

import torch
from torch import nn
from torch.nn import functional as F


FEATURE_DIM = 32


class AppearanceOptModule(nn.Module):
    def __init__(self, num_frames, sh_degree):
        super().__init__()
        self.sh_degree = sh_degree
        self.embeds = nn.Embedding(num_frames, 16)
        self.color_head = nn.Sequential(
            nn.Linear(self.embeds.embedding_dim + FEATURE_DIM + (sh_degree + 1) ** 2, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 3),
        )
        nn.init.zeros_(self.color_head[-1].weight)
        nn.init.zeros_(self.color_head[-1].bias)

    def forward(self, features, embed_ids, dirs):
        """Compute RGB logit residuals for directions of shape [C, N, 3]."""
        from gsplat.cuda._torch_impl import _eval_sh_bases_fast

        cameras, splats = dirs.shape[:2]
        if embed_ids is None:
            embeds = features.new_zeros((cameras, self.embeds.embedding_dim))
        else:
            embeds = self.embeds(embed_ids)
        embeds = embeds[:, None, :].expand(-1, splats, -1)
        features = features[None].expand(cameras, -1, -1)
        basis = _eval_sh_bases_fast((self.sh_degree + 1) ** 2, F.normalize(dirs, dim=-1))
        return self.color_head(torch.cat((embeds, features, basis), dim=-1))
