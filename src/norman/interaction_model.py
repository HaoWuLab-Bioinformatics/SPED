from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List, Dict

class InteractionPerturbationModel(nn.Module):
    """
    显式分离单基因效应和交互效应的 compositional 模型。

    三个组件：
    1. GeneEmbedding：每个基因一个低维 embedding（共享）
    2. EffectDecoder：embedding → 2000 维 effect 向量
    3. InteractionModule：(emb_A, emb_B) → 2000 维 interaction 向量

    预测公式：
      single: pred = reference + EffectDecoder(emb_A)
      double: pred = reference + EffectDecoder(emb_A)
                              + EffectDecoder(emb_B)
                              + InteractionModule(emb_A, emb_B)
    """

    def __init__(
        self,
        n_genes: int,
        out_dim: int,
        emb_dim: int = 64,
        effect_hidden: int = 512,
        interaction_hidden: int = 256,
    ):
        super().__init__()
        self.emb_dim = emb_dim

        # 共享 gene embedding
        self.gene_emb = nn.Embedding(n_genes, emb_dim)

        # Effect decoder：gene embedding → perturbation effect
        self.effect_decoder = nn.Sequential(
            nn.Linear(emb_dim, effect_hidden),
            nn.ReLU(),
            nn.Linear(effect_hidden, effect_hidden),
            nn.ReLU(),
            nn.Linear(effect_hidden, out_dim),
        )

        # Interaction module：捕捉非线性的基因间交互
        # 输入：concat(emb_A, emb_B, emb_A*emb_B, |emb_A-emb_B|)
        # 这个特征设计保证了 order-invariant（A+B = B+A）
        interaction_in = emb_dim * 4
        self.interaction_module = nn.Sequential(
            nn.Linear(interaction_in, interaction_hidden),
            nn.ReLU(),
            nn.Linear(interaction_hidden, interaction_hidden),
            nn.ReLU(),
            nn.Linear(interaction_hidden, out_dim),
        )

        # interaction 的初始输出接近 0
        # 让模型在训练初期先学好 effect，再逐步学 interaction
        nn.init.zeros_(self.interaction_module[-1].weight)
        nn.init.zeros_(self.interaction_module[-1].bias)

    def get_effect(self, gene_id: torch.Tensor) -> torch.Tensor:
        """计算单个基因的扰动效应向量。"""
        emb = self.gene_emb(gene_id)
        return self.effect_decoder(emb)

    def get_interaction(
        self,
        gene1_id: torch.Tensor,
        gene2_id: torch.Tensor,
    ) -> torch.Tensor:
        """计算两个基因之间的交互效应向量。"""
        e1 = self.gene_emb(gene1_id)
        e2 = self.gene_emb(gene2_id)
        # order-invariant 特征
        feat = torch.cat([
            e1 + e2,           # 对称
            torch.abs(e1 - e2),  # 对称
            e1 * e2,           # 对称
            (e1 + e2) / 2,     # 对称（均值）
        ], dim=-1)
        return self.interaction_module(feat)

    def forward(
        self,
        gene1_id: torch.Tensor,
        gene2_id: torch.Tensor,
        condition_type: torch.Tensor,  # 0=single, 1=double
        reference: torch.Tensor,       # [B, G] 全局 reference profile
    ) -> torch.Tensor:
        """
        condition_type=0（single）：pred = reference + effect(gene1)
        condition_type=1（double）：pred = reference + effect(gene1)
                                              + effect(gene2)
                                              + interaction(gene1, gene2)
        """
        effect_1 = self.get_effect(gene1_id)   # [B, G]

        # single 条件：gene2 是 ctrl token，effect 和 interaction 置零
        is_double = (condition_type == 1).float().unsqueeze(1)  # [B, 1]

        effect_2 = self.get_effect(gene2_id) * is_double
        interaction = self.get_interaction(gene1_id, gene2_id) * is_double

        pred = reference + effect_1 + effect_2 + interaction
        return pred
