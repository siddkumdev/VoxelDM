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

def modulate(x, shift, scale):
    """Applies AdaLN modulation to the transformer features."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class DiTBlock(nn.Module):
    """A single Diffusion Transformer block with AdaLN conditioning."""
    def __init__(self, hidden_dim, heads, cond_dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        # batch_first=True is crucial for (Batch, Seq_Len, Dim) format
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        
        # Predicts 6 modulation parameters (shift, scale, and gate for both Attention and MLP)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * hidden_dim, bias=True)
        )

    def forward(self, x, c):
        # c is the conditioning vector (Time + Text)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        
        # Self-Attention Branch
        x_mod = modulate(self.norm1(x), shift_msa, scale_msa)
        attn_out, _ = self.attn(x_mod, x_mod, x_mod, need_weights=False)
        x = x + gate_msa.unsqueeze(1) * attn_out
        
        # Feed-Forward MLP Branch
        x_mod = modulate(self.norm2(x), shift_mlp, scale_mlp)
        mlp_out = self.mlp(x_mod)
        x = x + gate_mlp.unsqueeze(1) * mlp_out
        
        return x

class MinecraftLatentDiT(nn.Module):
    """The main Diffusion Transformer network for flattened latents."""
    def __init__(
        self, 
        latent_dim=1024,     # Matches your VAE bottleneck
        seq_len=32,          # We chop the 1024 vector into 32 tokens...
        text_dim=384,        # ...where each token has 32 features (32x32=1024)
        time_dim=256, 
        hidden_dim=512,      # Transformer embedding size
        depth=8,             # Number of Transformer blocks
        heads=8              # Attention heads
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.seq_len = seq_len
        self.token_dim = latent_dim // seq_len  # 1024 / 32 = 32
        
        # --- 1. Conditioning Pipeline ---
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.GELU(),
            nn.Linear(time_dim * 2, time_dim)
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, time_dim),
            nn.GELU()
        )
        cond_dim = time_dim * 2
        
        # --- 2. Input Tokenization ---
        # Projects the raw 32-dim token up to the 512-dim transformer space
        self.x_embedder = nn.Linear(self.token_dim, hidden_dim)
        # Learnable positional embeddings to remember token order
        self.pos_embed = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        
        # --- 3. The Brains (Transformer Blocks) ---
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_dim, heads, cond_dim) for _ in range(depth)
        ])
        
        # --- 4. Final Output Projection ---
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.final_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 2 * hidden_dim, bias=True)
        )
        # Compresses the 512-dim features back down to 32-dim for output
        self.output_proj = nn.Linear(hidden_dim, self.token_dim)
        
        self._init_weights()

    def _init_weights(self):
        # Initializing weights: Crucial for stable diffusion training
        nn.init.normal_(self.pos_embed, std=0.02)
        # Zero-initialize the final projection so the model starts out as an identity function
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x_1d_noisy, time, text_emb):
        """
        x_1d_noisy: [Batch, 1024]
        time:       [Batch]
        text_emb:   [Batch, 384]
        """
        batch_size = x_1d_noisy.size(0)
        
        # --- A. Process Conditioning ---
        t_emb = self.time_mlp(time)
        txt_emb = self.text_proj(text_emb)
        c = torch.cat([t_emb, txt_emb], dim=-1) # [Batch, 512]
        
        # --- B. Tokenize the 1D Latent ---
        # Reshape [Batch, 1024] -> [Batch, 32, 32]
        x_seq = x_1d_noisy.view(batch_size, self.seq_len, self.token_dim)
        
        # Embed and add positional information -> [Batch, 32, 512]
        x = self.x_embedder(x_seq) + self.pos_embed
        
        # --- C. DiT Blocks ---
        for block in self.blocks:
            x = block(x, c)
            
        # --- D. Final Modulation and Projection ---
        shift, scale = self.final_modulation(c).chunk(2, dim=1)
        x = modulate(self.final_norm(x), shift, scale)
        
        # Project back -> [Batch, 32, 32]
        x = self.output_proj(x) 
        
        # --- E. De-tokenize back to 1D Latent ---
        # Reshape [Batch, 32, 32] -> [Batch, 1024]
        predicted_noise_1d = x.view(batch_size, self.latent_dim)
        
        return predicted_noise_1d