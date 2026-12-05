from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List, Dict

class CompositionalPerturbationMLP(nn.Module):
    """
    组合式点估计模型。

    设计要点：
    - 为每个组成基因学习共享 embedding
    - 用 sum / abs diff / elementwise product 构造 order-invariant 组合特征
    - 输出的是 residual，再加到 reference profile 上得到最终预测
    """

    def __init__(
        self,
        n_genes: int,
        n_batches: int,
        out_dim: int,
        emb_dim: int = 64,
        hidden: int = 512,
        use_batch: bool = True,
    ):
        super().__init__()
        self.use_batch = use_batch
        self.gene_emb = nn.Embedding(n_genes, emb_dim)
        pair_dim = emb_dim * 3
        if use_batch:
            self.batch_emb = nn.Embedding(n_batches, emb_dim)
            in_dim = pair_dim + emb_dim
        else:
            in_dim = pair_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(
        self,
        g1: torch.Tensor,
        g2: torch.Tensor,
        b: torch.Tensor | None = None,
        reference: torch.Tensor | None = None,
    ) -> torch.Tensor:
        e1 = self.gene_emb(g1)
        e2 = self.gene_emb(g2)
        pair_feat = torch.cat([e1 + e2, torch.abs(e1 - e2), e1 * e2], dim=-1)
        if self.use_batch:
            assert b is not None
            pair_feat = torch.cat([pair_feat, self.batch_emb(b)], dim=-1)
        residual = self.net(pair_feat)
        if reference is None:
            return residual
        return residual + reference
