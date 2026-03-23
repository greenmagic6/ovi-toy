"""
ovi_toy/visualize.py

Visualization helpers for the demo:
  1. Plot training loss curves
  2. Visualise sampled video tokens (unpatchify → image)
  3. Visualise sampled audio tokens (plot as waveform-like signal)
  4. Show cross-modal fusion gate values (how much each modality "listens" to the other)
  5. Noising trajectory visualisation
"""

import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch


# ---------------------------------------------------------------------------
# Patch utilities
# ---------------------------------------------------------------------------

def unpatchify(tokens: torch.Tensor, patch_size: int = 4, img_size: int = 28) -> np.ndarray:
    """
    tokens: (n_tokens, token_dim)  e.g. (49, 16)
    Returns: (img_size, img_size) numpy array in [-1, 1]
    """
    nph = npw = img_size // patch_size
    t = tokens.detach().cpu().reshape(nph, npw, 1, patch_size, patch_size)
    t = t.permute(2, 0, 3, 1, 4)   # (1, nph, ph, npw, pw)
    img = t.reshape(img_size, img_size).numpy()
    return img


# ---------------------------------------------------------------------------
# 1. Training curves
# ---------------------------------------------------------------------------

def plot_loss_curves(history: dict, save_path: str = None):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train_loss"], label="Train", marker="o")
    ax.plot(history["val_loss"],   label="Val",   marker="s", linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE on noise)")
    ax.set_title("Twin-Backbone Denoiser — Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


# ---------------------------------------------------------------------------
# 2. Sampled outputs
# ---------------------------------------------------------------------------

def plot_samples(v_samples: torch.Tensor, a_samples: torch.Tensor,
                 n_show: int = 8, save_path: str = None):
    """
    v_samples: (B, n_tokens, token_dim)
    a_samples: (B, n_tokens, token_dim)
    """
    n_show = min(n_show, v_samples.shape[0])
    fig = plt.figure(figsize=(n_show * 2.2, 5))
    gs = gridspec.GridSpec(2, n_show, hspace=0.4, wspace=0.2)

    for i in range(n_show):
        # Video row: unpatchify
        ax_v = fig.add_subplot(gs[0, i])
        img = unpatchify(v_samples[i])
        ax_v.imshow(img, cmap="gray", vmin=-1, vmax=1)
        ax_v.axis("off")
        if i == 0:
            ax_v.set_title("Video\n(unpatchified)", fontsize=8, loc="left")

        # Audio row: mean over token_dim → plot as waveform
        ax_a = fig.add_subplot(gs[1, i])
        wave = a_samples[i].detach().cpu().mean(dim=-1).numpy()  # (n_tokens,)
        ax_a.plot(wave, linewidth=1.2, color="#e05c2a")
        ax_a.set_ylim(-0.8, 0.8)
        ax_a.axis("off")
        if i == 0:
            ax_a.set_title("Audio\n(mean over channels)", fontsize=8, loc="left")

    fig.suptitle("Jointly Sampled Video + Audio (from pure Gaussian noise)", fontsize=10)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


# ---------------------------------------------------------------------------
# 3. Cross-modal gate values
# ---------------------------------------------------------------------------

def plot_gate_values(model, save_path: str = None):
    """
    Show how much each FusionBlock's video↔audio gates have opened during training.
    Gates start at 0 (tanh(0)=0, no cross-modal signal) and grow as fusion is learned.
    """
    v_gates, a_gates = [], []
    for block in model.blocks:
        v_gates.append(torch.tanh(block.v_gate).item())
        a_gates.append(torch.tanh(block.a_gate).item())

    x = np.arange(len(v_gates))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    width = 0.35
    ax.bar(x - width/2, v_gates, width, label="Video ← Audio gate", color="#3a7ebf")
    ax.bar(x + width/2, a_gates, width, label="Audio ← Video gate", color="#e05c2a")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("FusionBlock index")
    ax.set_ylabel("tanh(gate) ∈ (−1, 1)")
    ax.set_title("Cross-Modal Fusion Gate Values\n(0 = closed, ±1 = fully open)")
    ax.set_xticks(x)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


# ---------------------------------------------------------------------------
# 4. Noising trajectory
# ---------------------------------------------------------------------------

def plot_noising_trajectory(v0: torch.Tensor, diffusion, timesteps=(0, 250, 500, 750, 999),
                             save_path: str = None):
    """
    Show one clean image progressively noised across a range of timesteps.
    v0: (1, n_tokens, token_dim)
    """
    n = len(timesteps)
    fig, axes = plt.subplots(1, n, figsize=(n * 2.2, 2.5))
    for ax, t_val in zip(axes, timesteps):
        t_batch = torch.tensor([t_val])
        v_noisy, _ = diffusion.q_sample(v0, t_batch)
        img = unpatchify(v_noisy.squeeze(0))
        ax.imshow(img, cmap="gray", vmin=-1, vmax=1)
        ax.set_title(f"t={t_val}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Forward Noising Trajectory (video tokens)", fontsize=10)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig
