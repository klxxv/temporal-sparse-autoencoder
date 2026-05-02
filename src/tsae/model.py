"""Temporal Sparse Autoencoder (T-SAE) — ICLR 2026 reproduction.

Reference: Temporal Sparse Autoencoders: Leveraging the Sequential Nature
           of Language for Interpretability (ICLR 2026)

Key innovations:
1. Contrastive loss across adjacent tokens → semantic feature consistency
2. Feature grouping: predictable vs residual features
3. Self-supervised disentanglement of semantic vs syntactic features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L


class TemporalSparseAutoencoder(nn.Module):
    """T-SAE: SAE with temporal contrastive inductive bias.

    Encodes activations into two groups:
    - Predictable features (z_t): high consistency across adjacent tokens
    - Residual features (f_t): capture novel/surprising information
    """

    def __init__(
        self,
        d_model: int,
        d_sae: int,
        d_context: int = 64,
        contrastive_margin: float = 0.5,
    ):
        super().__init__()

        # Shared encoder → both feature groups
        self.encoder_shared = nn.Linear(d_model, d_sae + d_context)

        # Standard SAE components
        self.W_enc = nn.Parameter(torch.empty(d_model, d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.b_pre = nn.Parameter(torch.zeros(d_model))
        self.W_dec = nn.Parameter(torch.empty(d_sae, d_model))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

        # Context encoder → predictable features
        self.context_encoder = nn.Sequential(
            nn.Linear(d_model + d_context, d_context),
            nn.ReLU(),
            nn.Linear(d_context, d_context),
        )

        self._init_weights()
        self.contrastive_margin = contrastive_margin

    def _init_weights(self):
        nn.init.kaiming_uniform_(self.W_enc, a=0.0)
        nn.init.kaiming_uniform_(self.W_dec, a=0.0)

    def forward(
        self,
        x_t: torch.Tensor,
        x_prev: torch.Tensor | None = None,
        return_all: bool = False,
    ):
        """Forward pass with temporal contrastive loss.

        Args:
            x_t: Current token activations [batch, d_model]
            x_prev: Previous token activations [batch, d_model] (training only)
            return_all: Return all intermediate values

        Returns:
            recon, features, (optional: contrastive_loss, context_features)
        """
        # Standard SAE path
        x_centered = x_t - self.b_pre
        pre_acts = x_centered @ self.W_enc + self.b_enc
        features = F.relu(pre_acts)
        recon = features @ self.W_dec + self.b_dec

        result = (recon, features)

        if return_all or x_prev is not None:
            # Shared representation
            shared = self.encoder_shared(x_t)  # [batch, d_sae + d_context]
            shared_features = shared[:, :self.d_sae]
            context_emb = shared[:, self.d_sae:]

            # Context encoder with previous context
            if x_prev is not None:
                shared_prev = self.encoder_shared(x_prev)
                context_emb_prev = shared_prev[:, self.d_sae:]

                # Temporal contrastive loss
                context_t = self.context_encoder(
                    torch.cat([x_t, context_emb], dim=-1)
                )
                context_prev = self.context_encoder(
                    torch.cat([x_prev, context_emb_prev], dim=-1)
                )

                # Cosine similarity: adjacent tokens should have similar context features
                sim = F.cosine_similarity(context_t, context_prev, dim=-1)
                contrastive_loss = (1.0 - sim).mean()

                return recon, features, contrastive_loss, context_t

        return result


class LitTemporalSAE(L.LightningModule):
    """Lightning module for T-SAE training."""

    def __init__(
        self,
        d_model: int = 768,
        d_sae: int = 768 * 8,
        contrastive_weight: float = 0.1,
        l1_coefficient: float = 8e-5,
        lr: float = 4e-4,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.tsae = TemporalSparseAutoencoder(
            d_model=d_model,
            d_sae=d_sae,
            d_context=64,
        )
        self.contrastive_weight = contrastive_weight
        self.l1_coefficient = l1_coefficient
        self.lr = lr

    def training_step(self, batch, batch_idx):
        # batch: [batch, 2, d_model] = (x_t, x_prev)
        x_t, x_prev = batch[:, 0], batch[:, 1]

        recon, features, contrastive_loss, _ = self.tsae(
            x_t, x_prev, return_all=True
        )

        # Reconstruction loss
        recon_loss = F.mse_loss(recon, x_t)

        # Sparsity loss
        l1_loss = self.l1_coefficient * features.norm(p=1, dim=-1).mean()

        # Contrastive loss → temporal consistency
        loss = recon_loss + l1_loss + self.contrastive_weight * contrastive_loss

        # Metrics
        l0 = (features > 0).float().sum(dim=-1).mean()
        dead_ratio = (features.sum(dim=0) == 0).float().mean()

        self.log_dict({
            "train/loss": loss,
            "train/recon_loss": recon_loss,
            "train/l1_loss": l1_loss,
            "train/contrastive_loss": contrastive_loss,
            "train/l0": l0,
            "train/dead_features": dead_ratio,
        }, prog_bar=True)

        return loss

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.tsae.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=100_000
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
