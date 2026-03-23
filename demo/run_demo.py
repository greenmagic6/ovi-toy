#!/usr/bin/env python3
"""
demo/run_demo.py

Full demo: train the twin-backbone denoiser on MNIST, then generate
all visualisations for the class presentation.

Expected runtime: ~30-60s on CPU.

Usage:
    cd ovi_toy_project
    python demo/run_demo.py
"""

import os
import sys
import torch

# Make sure the package is importable when run from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ovi_toy import (
    train, GaussianDiffusion,
    plot_loss_curves, plot_samples, plot_gate_values, plot_noising_trajectory,
    MNISTAudioVideoDataset,
)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Train
# ---------------------------------------------------------------------------
print("=" * 60)
print("  Ovi Toy Demo — Twin Backbone Cross-Modal Denoiser")
print("  Papers: Wan (arXiv 2503.20314), Ovi (arXiv 2510.01284)")
print("=" * 60)

model, diffusion, history = train(
    epochs=5,
    batch_size=256,
    lr=1e-3,
    n_blocks=4,
    hidden_dim=64,
    log_every=50,
)

# ---------------------------------------------------------------------------
# 2. Loss curves
# ---------------------------------------------------------------------------
fig = plot_loss_curves(history, save_path=os.path.join(OUTPUT_DIR, "loss_curves.png"))
print("Saved loss_curves.png")
fig.savefig(os.path.join(OUTPUT_DIR, "loss_curves.pdf"))

# ---------------------------------------------------------------------------
# 3. Cross-modal gate values (how open is the fusion?)
# ---------------------------------------------------------------------------
fig = plot_gate_values(model, save_path=os.path.join(OUTPUT_DIR, "gate_values.png"))
print("Saved gate_values.png")

# ---------------------------------------------------------------------------
# 4. Noising trajectory (show what the forward process looks like)
# ---------------------------------------------------------------------------
device = next(model.parameters()).device
ds = MNISTAudioVideoDataset(root="./data", train=False)
v0, _, _ = ds[0]
v0 = v0.unsqueeze(0).to(device)
fig = plot_noising_trajectory(
    v0, diffusion,
    timesteps=[0, 100, 300, 600, 999],
    save_path=os.path.join(OUTPUT_DIR, "noising_trajectory.png"),
)
print("Saved noising_trajectory.png")

# ---------------------------------------------------------------------------
# 5. Joint sampling: generate video+audio from Gaussian noise
# ---------------------------------------------------------------------------
print("\nSampling from the model (running reverse diffusion, stride=100)...")
diffusion_sample = GaussianDiffusion(n_timesteps=1000)
shape = (8, 49, 16)
v_gen, a_gen = diffusion_sample.sample(model, shape, device=device, stride=100)

fig = plot_samples(v_gen, a_gen, n_show=8, save_path=os.path.join(OUTPUT_DIR, "samples.png"))
print("Saved samples.png")

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("All figures saved to:", OUTPUT_DIR)
print("=" * 60)
print("""
Key takeaways demonstrated by this prototype:
  1. DiTBlock: adaLN-zero conditioning lets the model attend to
     the timestep without collapsing to a single denoising regime.
  2. FusionBlock: bidirectional cross-attention with learned gates
     allows each modality to selectively 'listen' to the other.
     Gates start at 0 (identity) and open during training.
  3. Shared diffusion schedule: treating video and audio as one
     unified noisy process is the core insight of both Wan and Ovi.
""")
