import torch
import torch.nn as nn
import math

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class AdaLN3DBlock(nn.Module):
    """
    Upgraded 3D Adaptive Layer Norm Block.
    Now uses Conv3D to preserve physical spatial awareness (up, down, left, right).
    """
    def __init__(self, hidden_dim, cond_dim):
        super().__init__()
        # GroupNorm is the standard for 3D data. LayerNorm struggles with D, H, W axes.
        self.norm = nn.GroupNorm(num_groups=32, num_channels=hidden_dim, affine=False)
        
        # 3D Convolutions replace Linear layers!
        self.conv1 = nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        
        self.ada_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden_dim * 2)
        )

    def forward(self, x, cond):
        # 1. Get Scale and Shift from Text/Time
        scale, shift = self.ada_proj(cond).chunk(2, dim=-1)
        
        # 2. BROADCASTING MAGIC:
        # scale and shift are 1D lists. We must add dummy spatial dimensions 
        # so they can wrap around the 3D feature grid. (Batch, Channels, Depth, Height, Width)
        scale = scale.view(scale.size(0), scale.size(1), 1, 1, 1)
        shift = shift.view(shift.size(0), shift.size(1), 1, 1, 1)
        
        # 3. Apply Adaptive Norm
        x_warped = self.norm(x) * (1 + scale) + shift
        
        # 4. Spatially-aware feed-forward network
        h = self.conv1(x_warped)
        h = self.act(h)
        h = self.conv2(h)
        
        # 5. Residual connection
        return x + h

class LatentDenoiser(nn.Module):
    def __init__(self, latent_dim=1024, text_dim=384, time_dim=256, hidden_dim=1024, num_blocks=6):
        # Note: I reduced default hidden_dim to 1024. 3D Convolutions are memory-heavy. 
        # If your 5070 Ti OOMs, drop this to 512.
        super().__init__()
        
        # 1. Time Embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.GELU(),
            nn.Linear(time_dim * 2, time_dim)
        )
        
        # 2. Text Embedding
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, time_dim),
            nn.GELU()
        )
        
        # 3. Input Projection (Now a 3D Convolution!)
        # We assume the 1024 vector reshapes into 16 channels * (4x4x4 grid)
        self.input_proj = nn.Conv3d(16, hidden_dim, kernel_size=3, padding=1)
        
        # 4. The Brain (Stack of AdaLN 3D Blocks)
        cond_dim = time_dim * 2 
        self.blocks = nn.ModuleList([
            AdaLN3DBlock(hidden_dim, cond_dim) for _ in range(num_blocks)
        ])
        
        # 5. Final Output Layer
        self.final_norm = nn.GroupNorm(num_groups=32, num_channels=hidden_dim, affine=False)
        self.final_ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden_dim * 2)
        )
        
        # Maps the heavy hidden_dim back down to our 16-channel mini-grid
        self.output_proj = nn.Conv3d(hidden_dim, 16, kernel_size=3, padding=1)

        # Initialize output weights to zero
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x, time, text_emb):
        batch_size = x.size(0)
        
        # 1. Create the Conditioning Vector (Time + Text)
        t_emb = self.time_mlp(time)
        txt_emb = self.text_proj(text_emb)
        cond = torch.cat([t_emb, txt_emb], dim=-1) 
        
        # ---------------------------------------------------------
        # THE INTERNAL RESHAPE (The Spatial Blindness Fix)
        # 1024 / (4 * 4 * 4) = 16 channels
        h = x.view(batch_size, 16, 4, 4, 4)
        # ---------------------------------------------------------
        
        # Push into hidden 3D space
        h = self.input_proj(h)
        
        # Pass through all 3D AdaLN blocks
        for block in self.blocks:
            h = block(h, cond)
            
        # Final Norm and Output Projection
        scale, shift = self.final_ada(cond).chunk(2, dim=-1)
        scale = scale.view(batch_size, -1, 1, 1, 1)
        shift = shift.view(batch_size, -1, 1, 1, 1)
        
        h = self.final_norm(h) * (1 + scale) + shift
        predicted_noise_3d = self.output_proj(h)
        
        # ---------------------------------------------------------
        # RE-FLATTEN
        # Compress the 3D grid back into the flat 1024 list for the VAE
        predicted_noise_flat = predicted_noise_3d.view(batch_size, 1024)
        # ---------------------------------------------------------
        
        return predicted_noise_flat