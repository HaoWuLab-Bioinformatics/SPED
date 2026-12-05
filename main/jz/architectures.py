import torch
from torch import nn


class SPED(nn.Module):
    def __init__(self,n):
        super().__init__();self.embedding=nn.Embedding(n,64)
        self.decoder=nn.Sequential(nn.Linear(64,512),nn.ReLU(),nn.Linear(512,512),nn.ReLU(),nn.Linear(512,2000))
    def forward(self,design,ref):
        effects=self.decoder(self.embedding.weight)
        return ref+design@effects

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

def build_mlp(in_dim: int, hidden_dims: list[int], out_dim: int,
              dropout: float = 0.0, batch_norm: bool = True) -> nn.Sequential:
    layers = []
    dims = [in_dim] + hidden_dims
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i+1]))
        if batch_norm:
            layers.append(nn.BatchNorm1d(dims[i+1]))
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)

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
