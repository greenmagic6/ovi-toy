"""
ovi_toy/model.py

Minimal implementation of the key ideas from:
  - Wan (arXiv 2503.20314): Diffusion Transformer for video generation
  - Ovi (arXiv 2510.01284): Twin-backbone cross-modal fusion for audio-video generation

The full Ovi model is a ~6B parameter system trained on hundreds of thousands of hours
of video/audio. This toy shrinks it to something that runs on a laptop in seconds to
demonstrate the *architecture* — specifically:

  1. DiTBlock: a single Diffusion Transformer block with adaptive LayerNorm conditioning
     (adaLN-zero, from Peebles & Xie 2022), which is the building block of both Wan and Ovi.

  2. TwinBackboneFusion: two parallel DiT streams (one "video", one "audio") that
     periodically exchange information via bidirectional cross-attention — exactly what
     Ovi's blockwise cross-modal fusion does.

Toy setup:
  - "Video tokens": flattened MNIST digit patches (28×28 → 49 tokens of dim 16 each)
  - "Audio tokens": synthetic noise tokens of the same shape (standing in for mel spectrogram patches)
  - Task: jointly denoise both streams given a shared timestep embedding
  - We train with simple MSE loss on predicted noise (the epsilon-prediction objective
    used by standard DDPM / flow-matching models)

Credits / backbone code: the adaLN-zero pattern follows the original DiT paper
(Peebles & Xie, "Scalable Diffusion Models with Transformers", ICCV 2023).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    Sinusoidal timestep embedding identical to the one used in DDPM.
    t: (B,) integer or float timesteps
    returns: (B, dim)
    """
    assert dim % 2 == 0
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, dtype=torch.float32, device=t.device) / (half - 1)
    )
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class AdaLNZero(nn.Module):
    """
    Adaptive LayerNorm (adaLN-zero) conditioning block.

    Given a conditioning vector c (e.g. timestep embedding), produces
    scale, shift, and gate parameters for a transformer block.
    This is the core conditioning mechanism in DiT (Peebles & Xie 2022),
    and is used in both Wan and Ovi.

    Following DiT, we initialise the final linear to zero so the block
    starts as an identity — stable early in training.
    """

    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        # 6 outputs: (shift, scale, gate) × 2 for (attn, mlp)
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * hidden_dim),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor):
        """
        x: (B, L, D)
        c: (B, D_cond)
        returns: normed x + the 6 modulation params
        """
        params = self.proj(c)  # (B, 6D)
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = params.chunk(6, dim=-1)
        # unsqueeze for sequence dim
        def u(v): return v.unsqueeze(1)
        x_norm = self.norm(x)
        x_a = x_norm * (1 + u(scale_a)) + u(shift_a)
        x_m = x_norm * (1 + u(scale_m)) + u(shift_m)
        return x_a, x_m, u(gate_a), u(gate_m)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        # scaled dot-product attention (uses flash-attn kernel if available in PyTorch ≥2.0)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, L, D)
        return self.out(attn_out)


class MultiHeadCrossAttention(nn.Module):
    """
    Bidirectional cross-attention between two sequences.
    Used in Ovi's blockwise cross-modal fusion:
      - video tokens attend to audio tokens (video ← audio context)
      - audio tokens attend to video tokens  (audio ← video context)
    Both directions share the same projection weights here for simplicity.
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        # query from one modality, key/value from the other
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, query_seq: torch.Tensor, context_seq: torch.Tensor) -> torch.Tensor:
        """
        query_seq:   (B, Lq, D)  — modality that is asking
        context_seq: (B, Lc, D)  — modality that provides keys/values
        returns:     (B, Lq, D)
        """
        B, Lq, D = query_seq.shape
        _, Lc, _ = context_seq.shape
        q = self.q_proj(query_seq).reshape(B, Lq, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(context_seq).reshape(B, Lc, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(B, Lq, D)
        return self.out(attn_out)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * mult),
            nn.GELU(),
            nn.Linear(dim * mult, dim),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# Core blocks
# ---------------------------------------------------------------------------

class DiTBlock(nn.Module):
    """
    A single Diffusion Transformer block with adaLN-zero conditioning.

    Architecture (per Peebles & Xie 2022, used in Wan and Ovi):
      x → adaLN → self-attn → gate → residual
        → adaLN → MLP      → gate → residual
    """

    def __init__(self, dim: int, n_heads: int, cond_dim: int):
        super().__init__()
        self.adaLN = AdaLNZero(dim, cond_dim)
        self.attn = MultiHeadSelfAttention(dim, n_heads)
        self.mlp = FeedForward(dim)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L, D) — token sequence (video or audio)
        c: (B, D_cond) — conditioning (timestep embedding)
        """
        x_a, x_m, gate_a, gate_m = self.adaLN(x, c)
        x = x + gate_a * self.attn(x_a)
        x = x + gate_m * self.mlp(x_m)
        return x


class FusionBlock(nn.Module):
    """
    One round of Ovi-style blockwise cross-modal fusion.

    Given video tokens V and audio tokens A:
      1. Run a DiT block on V (self-attn + MLP with timestep conditioning)
      2. Run a DiT block on A
      3. Bidirectional cross-attention: V ← attend(A), A ← attend(V)
      4. Lightweight residual gating on both sides

    In the full Ovi model each backbone has ~28 transformer blocks and fusion
    happens every few blocks. Here we do it every block.
    """

    def __init__(self, dim: int, n_heads: int, cond_dim: int):
        super().__init__()
        self.video_dit = DiTBlock(dim, n_heads, cond_dim)
        self.audio_dit = DiTBlock(dim, n_heads, cond_dim)
        self.v_cross = MultiHeadCrossAttention(dim, n_heads)   # V attends to A
        self.a_cross = MultiHeadCrossAttention(dim, n_heads)   # A attends to V
        self.v_gate = nn.Parameter(torch.zeros(1))
        self.a_gate = nn.Parameter(torch.zeros(1))
        self.v_norm = nn.LayerNorm(dim)
        self.a_norm = nn.LayerNorm(dim)

    def forward(self, v: torch.Tensor, a: torch.Tensor, c: torch.Tensor):
        """
        v, a: (B, L, D) video and audio token sequences
        c:    (B, D_cond) shared timestep conditioning
        """
        # 1. Per-modality DiT blocks
        v = self.video_dit(v, c)
        a = self.audio_dit(a, c)

        # 2. Bidirectional cross-attention (Ovi §3.2 "blockwise cross-modal fusion")
        #    Gating initialised at 0 so we start as pure self-stream; gates learn to open.
        v_fused = v + torch.tanh(self.v_gate) * self.v_cross(self.v_norm(v), self.a_norm(a))
        a_fused = a + torch.tanh(self.a_gate) * self.a_cross(self.a_norm(a), self.v_norm(v))

        return v_fused, a_fused


# ---------------------------------------------------------------------------
# Full toy model
# ---------------------------------------------------------------------------

class TwinBackboneDenoiser(nn.Module):
    """
    Toy twin-backbone denoiser inspired by Ovi.

    Takes noisy video tokens + noisy audio tokens + timestep,
    outputs predicted noise for both modalities.

    Video and audio share the same token dimensionality (dim) and sequence
    length (n_tokens) in this toy — in the real model they differ, but the
    cross-attention generalises to arbitrary Lv, La.
    """

    def __init__(
        self,
        n_tokens: int = 49,          # sequence length per modality
        token_dim: int = 32,         # raw input token dimension (e.g. patch size)
        hidden_dim: int = 64,        # transformer hidden dimension
        n_heads: int = 4,
        n_blocks: int = 4,           # number of FusionBlocks
        cond_dim: int = 128,         # timestep embedding dimension
    ):
        super().__init__()
        self.n_tokens = n_tokens
        self.token_dim = token_dim
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim

        # Embed raw tokens into transformer dimension
        self.v_embed = nn.Linear(token_dim, hidden_dim)
        self.a_embed = nn.Linear(token_dim, hidden_dim)

        # Learned positional embeddings (Wan uses RoPE; we use simple learned for brevity)
        self.v_pos = nn.Parameter(torch.randn(1, n_tokens, hidden_dim) * 0.02)
        self.a_pos = nn.Parameter(torch.randn(1, n_tokens, hidden_dim) * 0.02)

        # Timestep MLP: scalar t → cond_dim
        self.t_mlp = nn.Sequential(
            nn.Linear(hidden_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )

        # Twin-backbone fusion blocks
        self.blocks = nn.ModuleList([
            FusionBlock(hidden_dim, n_heads, cond_dim)
            for _ in range(n_blocks)
        ])

        # Final LayerNorm + linear readout → predicted noise
        self.v_out_norm = nn.LayerNorm(hidden_dim)
        self.a_out_norm = nn.LayerNorm(hidden_dim)
        self.v_out = nn.Linear(hidden_dim, token_dim)
        self.a_out = nn.Linear(hidden_dim, token_dim)

        # Zero-init output projections (standard in DiT)
        nn.init.zeros_(self.v_out.weight);  nn.init.zeros_(self.v_out.bias)
        nn.init.zeros_(self.a_out.weight);  nn.init.zeros_(self.a_out.bias)

    def forward(
        self,
        v_noisy: torch.Tensor,   # (B, n_tokens, token_dim)
        a_noisy: torch.Tensor,   # (B, n_tokens, token_dim)
        t: torch.Tensor,         # (B,) timestep indices
    ):
        # Build timestep conditioning
        t_emb = timestep_embedding(t, self.hidden_dim)   # (B, hidden_dim)
        c = self.t_mlp(t_emb)                            # (B, cond_dim)

        # Embed + positional encoding
        v = self.v_embed(v_noisy) + self.v_pos
        a = self.a_embed(a_noisy) + self.a_pos

        # Run through twin-backbone fusion blocks
        for block in self.blocks:
            v, a = block(v, a, c)

        # Readout
        v_pred = self.v_out(self.v_out_norm(v))   # (B, n_tokens, token_dim)
        a_pred = self.a_out(self.a_out_norm(a))

        return v_pred, a_pred
