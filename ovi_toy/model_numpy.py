"""
ovi_toy_numpy/model_numpy.py

Pure-NumPy implementation of the core Ovi/Wan ideas.
No PyTorch, no GPU required — runs anywhere Python + NumPy exist.

Architecture:
  - DiTBlock_np: Diffusion Transformer block with adaLN-zero
  - FusionBlock_np: Twin-backbone cross-modal fusion via bidirectional cross-attention
  - TwinDenoiser_np: Full model, forward pass only (inference demo)

This is *not* trained from scratch (training a transformer in raw NumPy is
painful). Instead we:
  1. Initialise with random weights (Glorot/Xavier).
  2. Run a single forward pass to show the architecture working.
  3. Run a toy SGD loop on a tiny 2-D problem to show the loss decreasing.
  4. Use synthetic data throughout — MNIST patchification is reimplemented
     without torchvision using raw struct reads of the MNIST binary files
     (or we generate fake "digits" as 28×28 Gaussian blobs if MNIST isn't present).

The PyTorch version in ovi_toy/ is the proper trainable implementation;
this NumPy file is the "show it to the class" demo.
"""

import math
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Random-state utilities
# ─────────────────────────────────────────────────────────────────────────────

RNG = np.random.default_rng(42)


def glorot(fan_in, fan_out):
    scale = math.sqrt(6.0 / (fan_in + fan_out))
    return RNG.uniform(-scale, scale, (fan_in, fan_out)).astype(np.float32)


def zeros(*shape):
    return np.zeros(shape, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Activations
# ─────────────────────────────────────────────────────────────────────────────

def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def silu(x):
    return x / (1.0 + np.exp(-x))


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# ─────────────────────────────────────────────────────────────────────────────
# Timestep embedding (sinusoidal)
# ─────────────────────────────────────────────────────────────────────────────

def timestep_embedding(t_arr, dim):
    """
    t_arr: (B,) array of float timesteps
    returns: (B, dim)
    """
    half = dim // 2
    freqs = np.exp(-math.log(10000) * np.arange(half, dtype=np.float32) / (half - 1))
    args = t_arr[:, None] * freqs[None, :]          # (B, half)
    return np.concatenate([np.sin(args), np.cos(args)], axis=-1)  # (B, dim)


# ─────────────────────────────────────────────────────────────────────────────
# Attention
# ─────────────────────────────────────────────────────────────────────────────

def scaled_dot_product_attention(q, k, v):
    """
    q, k, v: (B, H, L, d_head)
    returns: (B, H, L, d_head)
    """
    d = q.shape[-1]
    scores = np.matmul(q, k.transpose(0, 1, 3, 2)) / math.sqrt(d)   # (B, H, L, L)
    weights = softmax(scores, axis=-1)
    return np.matmul(weights, v)


def split_heads(x, n_heads):
    """x: (B, L, D) → (B, H, L, d_head)"""
    B, L, D = x.shape
    dh = D // n_heads
    return x.reshape(B, L, n_heads, dh).transpose(0, 2, 1, 3)


def merge_heads(x):
    """x: (B, H, L, d_head) → (B, L, D)"""
    B, H, L, dh = x.shape
    return x.transpose(0, 2, 1, 3).reshape(B, L, H * dh)


# ─────────────────────────────────────────────────────────────────────────────
# Layer norm
# ─────────────────────────────────────────────────────────────────────────────

def layer_norm(x, eps=1e-5):
    """Applies layer norm without learnable params (elementwise_affine=False)"""
    mean = x.mean(axis=-1, keepdims=True)
    var  = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps)


# ─────────────────────────────────────────────────────────────────────────────
# DiTBlock (Diffusion Transformer block)
# ─────────────────────────────────────────────────────────────────────────────

class DiTBlock_np:
    """
    adaLN-zero DiT block.
    Weights stored as plain dicts for clarity.

    Reference: Peebles & Xie (2023) "Scalable Diffusion Models with Transformers"
    Used in both Wan and as the base block in Ovi.
    """

    def __init__(self, dim, n_heads, cond_dim):
        self.dim = dim
        self.n_heads = n_heads

        # adaLN-zero: cond → 6 * dim  (zero-init final layer)
        self.adaln_fc1_W = glorot(cond_dim, cond_dim)
        self.adaln_fc1_b = zeros(cond_dim)
        self.adaln_fc2_W = zeros(cond_dim, 6 * dim)  # zero-init!
        self.adaln_fc2_b = zeros(6 * dim)

        # Self-attention
        self.qkv_W = glorot(dim, 3 * dim)
        self.attn_out_W = glorot(dim, dim)

        # MLP
        self.mlp1_W = glorot(dim, 4 * dim)
        self.mlp1_b = zeros(4 * dim)
        self.mlp2_W = glorot(4 * dim, dim)
        self.mlp2_b = zeros(dim)

    def _adaln(self, x, c):
        """c: (B, cond_dim) → 6 params of shape (B, 1, dim) each"""
        h = silu(c @ self.adaln_fc1_W + self.adaln_fc1_b)   # (B, cond_dim)
        params = h @ self.adaln_fc2_W + self.adaln_fc2_b      # (B, 6*dim)
        chunks = np.split(params, 6, axis=-1)                  # 6 × (B, dim)
        # unsqueeze to (B, 1, dim) for broadcasting over sequence
        return [ch[:, None, :] for ch in chunks]

    def _self_attn(self, x_norm):
        """x_norm: (B, L, D) → (B, L, D)"""
        qkv = x_norm @ self.qkv_W                             # (B, L, 3D)
        q, k, v = np.split(qkv, 3, axis=-1)
        q = split_heads(q, self.n_heads)
        k = split_heads(k, self.n_heads)
        v = split_heads(v, self.n_heads)
        out = scaled_dot_product_attention(q, k, v)
        out = merge_heads(out)
        return out @ self.attn_out_W                           # (B, L, D)

    def _mlp(self, x_norm):
        h = gelu(x_norm @ self.mlp1_W + self.mlp1_b)
        return h @ self.mlp2_W + self.mlp2_b

    def forward(self, x, c):
        """x: (B, L, D), c: (B, cond_dim) → (B, L, D)"""
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self._adaln(x, c)
        x_norm = layer_norm(x)
        x_a = x_norm * (1 + scale_a) + shift_a
        x = x + gate_a * self._self_attn(x_a)
        x_m = layer_norm(x) * (1 + scale_m) + shift_m
        x = x + gate_m * self._mlp(x_m)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# FusionBlock: Ovi's blockwise cross-modal fusion
# ─────────────────────────────────────────────────────────────────────────────

class FusionBlock_np:
    """
    Core of the Ovi architecture: two DiT blocks (one per modality) + bidirectional
    cross-attention.

    From the Ovi paper (§3.2):
      "We obtain fusion by jointly training the identical video and audio towers
       via blockwise exchange of timing (via scaled-RoPE embeddings) and semantics
       (through bidirectional cross-attention)."

    Here we strip RoPE to keep things readable and use simple learned gates
    (initialised to 0, so early in training the cross-modal signal is zero and
    each stream is stable; gates open as the model learns the joint distribution).
    """

    def __init__(self, dim, n_heads, cond_dim):
        self.video_dit = DiTBlock_np(dim, n_heads, cond_dim)
        self.audio_dit = DiTBlock_np(dim, n_heads, cond_dim)

        # Cross-attention weights (shared for brevity; in Ovi they are separate)
        self.q_W  = glorot(dim, dim)
        self.kv_W = glorot(dim, 2 * dim)
        self.ca_out_W = glorot(dim, dim)
        self.n_heads = n_heads

        # Learnable gates (scalar), init=0 → tanh(0)=0, no signal initially
        self.v_gate = np.array([0.0], dtype=np.float32)  # video ← audio gate
        self.a_gate = np.array([0.0], dtype=np.float32)  # audio ← video gate

    def _cross_attn(self, query, context):
        """
        query:   (B, Lq, D) — the modality asking
        context: (B, Lc, D) — the modality answering
        returns: (B, Lq, D)
        """
        B, Lq, D = query.shape
        _, Lc, _ = context.shape
        q  = split_heads(query @ self.q_W, self.n_heads)       # (B, H, Lq, dh)
        kv = context @ self.kv_W                                # (B, Lc, 2D)
        k, v = np.split(kv, 2, axis=-1)
        k = split_heads(k, self.n_heads)
        v = split_heads(v, self.n_heads)
        out = scaled_dot_product_attention(q, k, v)
        out = merge_heads(out)
        return out @ self.ca_out_W

    def forward(self, v, a, c):
        """v, a: (B, L, D), c: (B, cond_dim)"""
        # Per-modality DiT
        v = self.video_dit.forward(v, c)
        a = self.audio_dit.forward(a, c)

        # Bidirectional cross-attention with gating
        v_norm = layer_norm(v)
        a_norm = layer_norm(a)
        v_fused = v + np.tanh(self.v_gate).item() * self._cross_attn(v_norm, a_norm)
        a_fused = a + np.tanh(self.a_gate).item() * self._cross_attn(a_norm, v_norm)
        return v_fused, a_fused


# ─────────────────────────────────────────────────────────────────────────────
# Full model
# ─────────────────────────────────────────────────────────────────────────────

class TwinDenoiser_np:
    """
    Tiny twin-backbone denoiser.
    Forward pass only (for architecture demo).
    """

    def __init__(self, n_tokens=49, token_dim=16, hidden_dim=64, n_heads=4, n_blocks=3, cond_dim=64):
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim

        # Input projections
        self.v_in_W = glorot(token_dim, hidden_dim)
        self.a_in_W = glorot(token_dim, hidden_dim)

        # Positional embeddings
        self.v_pos = RNG.standard_normal((1, n_tokens, hidden_dim)).astype(np.float32) * 0.02
        self.a_pos = RNG.standard_normal((1, n_tokens, hidden_dim)).astype(np.float32) * 0.02

        # Timestep MLP: hidden_dim → cond_dim
        self.t_fc1_W = glorot(hidden_dim, cond_dim)
        self.t_fc1_b = zeros(cond_dim)
        self.t_fc2_W = glorot(cond_dim, cond_dim)
        self.t_fc2_b = zeros(cond_dim)

        # Fusion blocks
        self.blocks = [FusionBlock_np(hidden_dim, n_heads, cond_dim) for _ in range(n_blocks)]

        # Output projections (zero-init)
        self.v_out_W = zeros(hidden_dim, token_dim)
        self.v_out_b = zeros(token_dim)
        self.a_out_W = zeros(hidden_dim, token_dim)
        self.a_out_b = zeros(token_dim)

    def forward(self, v_noisy, a_noisy, t_arr):
        """
        v_noisy, a_noisy: (B, n_tokens, token_dim)
        t_arr: (B,) float timesteps in [0, T)
        returns: (v_pred, a_pred) same shape
        """
        # Timestep conditioning
        t_emb = timestep_embedding(t_arr, self.hidden_dim)         # (B, hidden_dim)
        c = silu(t_emb @ self.t_fc1_W + self.t_fc1_b)
        c = silu(c     @ self.t_fc2_W + self.t_fc2_b)              # (B, cond_dim)

        # Embed tokens
        v = v_noisy @ self.v_in_W + self.v_pos
        a = a_noisy @ self.a_in_W + self.a_pos

        # Twin-backbone fusion blocks
        for block in self.blocks:
            v, a = block.forward(v, a, c)

        # Readout
        v = layer_norm(v)
        a = layer_norm(a)
        v_pred = v @ self.v_out_W + self.v_out_b
        a_pred = a @ self.a_out_W + self.a_out_b
        return v_pred, a_pred
