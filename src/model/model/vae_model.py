"""
model.py — Sparse 3D VAE for Minecraft voxel generation.

Encoder follows Graham (2015) arXiv:1505.02890:
  • Submanifold sparse convolutions — only compute on non-air voxels
  • SparseMaxPool for downsampling (not strided conv)
  • Architecture: 64C3/MP3/2 – 128C3/MP3/2 – 256C3/MP3/2 → latent

Decoder is dense (we must generate the full grid from a latent code).
Text Conditioning has been successfully removed to enforce strict Latent Diffusion architecture.

Requires:  pip install spconv-cu118  (match your installed CUDA version)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import spconv.pytorch as spconv

# ── Building blocks ────────────────────────────────────────────────────────────

def _sparse_block(in_ch: int, out_ch: int) -> spconv.SparseSequential:
    """
    Submanifold sparse conv → BatchNorm → LeakyReLU.
    SubMConv keeps exactly the same set of active sites as its input —
    only the feature values change.  This matches the paper's
    'same-shape' processing between pooling steps.
    kernel 3 / padding 1 → spatial shape is preserved.
    """
    return spconv.SparseSequential(
        spconv.SubMConv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm1d(out_ch),
        nn.LeakyReLU(0.2, inplace=True),
    )


def _dense_block(in_ch: int, out_ch: int) -> nn.Sequential:
    """ConvTranspose3d 4×4×4 s2 → BatchNorm → ReLU (dense decoder)."""
    return nn.Sequential(
        nn.ConvTranspose3d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True),
    )


# ── Main model ─────────────────────────────────────────────────────────────────

class Minecraft3DVAE(nn.Module):
    """
    Sparse-encoder / dense-decoder VAE (Text-Blind Builder).
    """

    AIR_ID: int = 18  # <--- CRITICAL: Set this to your Air Block ID (18 for 1.20.4+)

    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 64,   # Match train.py default
        latent_dim: int = 1024, # Match train.py default
        spatial_shape: tuple = (48, 48, 48),
    ):
        super().__init__()
        self.num_classes = num_classes
        self.spatial_shape = list(spatial_shape)
        self.latent_dim = latent_dim 

        # ── 1. Block-type embedding ──────────────────────────────────────────
        self.embedding = nn.Embedding(num_classes, embed_dim)

        # ── 2. Sparse encoder (Graham 2015) ───────────────────────────────────
        self.enc = spconv.SparseSequential(
            # Stage 1: (48,48,48) → (24,24,24)
            _sparse_block(embed_dim, 64),
            spconv.SparseMaxPool3d(kernel_size=3, stride=2, padding=1),

            # Stage 2: (24,24,24) → (12,12,12)
            _sparse_block(64, 128),
            spconv.SparseMaxPool3d(kernel_size=3, stride=2, padding=1),

            # Stage 3: (12,12,12) → (6,6,6)
            _sparse_block(128, 256),
            spconv.SparseMaxPool3d(kernel_size=3, stride=2, padding=1),

            # Convert back to a dense tensor for the FC bottleneck
            spconv.ToDense(),   # → (B, 256, 6, 6, 6)
        )
        
        self._flat = 256 * 6 * 6 * 6   # = 55,296 (This is tied to spatial shape, not latent_dim)

        # ── 3. Latent bottleneck ───────────────────────────────────────────────
        self.fc_mu     = nn.Linear(self._flat, self.latent_dim)
        self.fc_logvar = nn.Linear(self._flat, self.latent_dim)
        self.fc_decode = nn.Linear(self.latent_dim, self._flat)

        # ── 4. Dense decoder ───────────────────────────────────────────────────
        self.dec1 = _dense_block(256, 128)   # 6  → 12
        self.dec2 = _dense_block(128, 64)    # 12 → 24
        
        # Final layer: raw logits over all block types. No BN, no activation.
        self.dec3_upsample = nn.ConvTranspose3d(64, 64, kernel_size=4, stride=2, padding=1)
        self.dec3_expand = nn.Conv3d(64, num_classes, kernel_size=1) # 1x1x1 expansion
        self._init_weights()

    # ── Weight initialisation ──────────────────────────────────────────────────
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, spconv.SubMConv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm3d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0.0, 0.01)
                nn.init.zeros_(m.bias)

    # ── Encoder ───────────────────────────────────────────────────────────────
    def encode(self, coords: torch.Tensor, features: torch.Tensor, batch_size: int):
        feats = self.embedding(features).float()
        sp = spconv.SparseConvTensor(feats, coords, self.spatial_shape, batch_size)
        
        h = self.enc(sp)                 # (B, 256, 6, 6, 6)
        h = h.flatten(1)                 # (B, 55296)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        logvar = torch.clamp(logvar, min=-10.0, max=4.0)
        return mu, logvar

    # ── Reparameterisation ────────────────────────────────────────────────────
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    # ── Decoder (TEXT-BLIND) ──────────────────────────────────────────────────
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        # Directly blow the blueprint back up into 3D space
        h = self.fc_decode(z).view(-1, 256, 6, 6, 6)
        
        h = self.dec1(h)    
        h = self.dec2(h)
        h = self.dec3_upsample(h)
        return self.dec3_expand(h)

    # ── Helper functions ───────────────────────────────────────────────────────
    def forward(self, coords: torch.Tensor, features: torch.Tensor, batch_size: int):
        mu, logvar = self.encode(coords, features, batch_size)
        z          = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar
    
    @torch.no_grad()
    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Generate random unconditioned structures."""
        z = torch.randn(batch_size, self.fc_mu.out_features, device=device)
        return self.decode(z).argmax(dim=1)

    @torch.no_grad()
    def reconstruct(self, coords: torch.Tensor, features: torch.Tensor, batch_size: int) -> torch.Tensor:
        """Compress and decompress a structure."""
        mu, logvar = self.encode(coords, features, batch_size)
        return self.decode(self.reparameterize(mu, logvar)).argmax(dim=1)