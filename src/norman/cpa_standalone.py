from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, List, Dict

class CPAModel(nn.Module):
    """
    简化版CPA：保留VAE encoder-decoder + compositional perturbation embedding。
    去掉adversarial loss和dose-response，专注于genetic perturbation预测。

    前向传播：
      single:  pred = decoder( encoder_mean(x_ctrl) + emb(A) )
      double:  pred = decoder( encoder_mean(x_ctrl) + emb(A) + emb(B) )

    训练时：
      - 用control细胞的重建loss训练encoder/decoder
      - 用single条件训练perturbation embedding（和AdditiveOnly一致）
      - 用double条件训练完整模型
    """

    def __init__(
        self,
        n_genes: int,           # 输入/输出维度（2000个HVG）
        n_perturbations: int,   # 扰动基因数量
        latent_dim: int = 64,   # latent space维度
        hidden_dim: int = 512,  # hidden layer维度
        dropout: float = 0.0,
    ):
        super().__init__()

        self.n_genes = n_genes
        self.latent_dim = latent_dim

        # Encoder：基因表达 → latent mean（简化VAE，只用mean不采样）
        self.encoder = build_mlp(
            n_genes, [hidden_dim, hidden_dim], latent_dim * 2,
            dropout=dropout, batch_norm=True
        )

        # Decoder：latent → 基因表达
        self.decoder = build_mlp(
            latent_dim, [hidden_dim, hidden_dim], n_genes,
            dropout=dropout, batch_norm=False
        )

        # Perturbation embedding：每个基因一个latent_dim维向量
        # 和AdditiveOnly的gene_emb + effect_decoder等价，但在latent space操作
        self.pert_emb = nn.Embedding(n_perturbations, latent_dim)

        # 初始化perturbation embedding为小值
        nn.init.normal_(self.pert_emb.weight, mean=0, std=0.01)

        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: [B, n_genes] → (mean, log_var): [B, latent_dim]"""
        h = self.encoder(x)
        mean, log_var = h.chunk(2, dim=-1)
        return mean, log_var

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: [B, latent_dim] → [B, n_genes]"""
        return self.decoder(z)

    def get_pert_effect(
        self,
        gene1_id: torch.Tensor,
        gene2_id: torch.Tensor,
        condition_type: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算perturbation在latent space的效应。
        single: emb(A)
        double: emb(A) + emb(B)
        """
        emb_a = self.pert_emb(gene1_id)                             # [B, latent_dim]
        is_double = (condition_type == 1).float().unsqueeze(1)       # [B, 1]
        emb_b = self.pert_emb(gene2_id) * is_double                  # [B, latent_dim]
        return emb_a + emb_b

    def forward(
        self,
        gene1_id: torch.Tensor,
        gene2_id: torch.Tensor,
        condition_type: torch.Tensor,
        reference: torch.Tensor,       # [B, n_genes] control细胞mean
    ) -> torch.Tensor:
        """
        CPA预测：
          z_basal = encoder_mean(reference)
          z_pert  = z_basal + pert_effect(A, B)
          pred    = decoder(z_pert)
        """
        # 把reference编码到latent space
        z_basal, _ = self.encode(reference)                          # [B, latent_dim]

        # 加上perturbation效应
        pert_effect = self.get_pert_effect(gene1_id, gene2_id, condition_type)
        z_pert = z_basal + pert_effect                               # [B, latent_dim]

        # 解码回基因空间
        pred = self.decode(z_pert)                                   # [B, n_genes]
        return pred
