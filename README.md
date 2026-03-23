# ovi_toy — Twin Backbone Cross-Modal Denoiser

**Hacker demo for CPSC 7760 Journal Club, March 2026**
Papers: [Wan (arXiv 2503.20314)](https://arxiv.org/abs/2503.20314) · [Ovi (arXiv 2510.01284)](https://arxiv.org/abs/2510.01284)
Speaker: Calder Katyal (Yale / Character AI)

---

## What this is

A from-scratch implementation of the core architectural ideas in Wan + Ovi, shrunk to run on a laptop with zero GPU and minimal dependencies. The full Ovi model is ~6B parameters trained on hundreds of thousands of hours of video; this toy version has ~200K parameters and trains on MNIST in under a minute.

**The point is not to reproduce results — it's to make the architecture tangible.** Every key idea in the paper has a corresponding few lines of code you can read and modify.

---

## Quick start

```bash
# No install needed beyond NumPy + Matplotlib:
python demo/demo_numpy.py

# Full trainable version (requires PyTorch + torchvision):
pip install -r requirements.txt
python demo/run_demo.py
```

Output figures land in `demo/figures/`.

---

## File map

```
ovi_toy/
├── ovi_toy/
│   ├── model_numpy.py   ← CORE: DiTBlock, FusionBlock, TwinDenoiser (pure NumPy)
│   ├── model.py         ← Same in PyTorch (trainable)
│   ├── diffusion.py     ← DDPM forward process + sampling
│   ├── data.py          ← MNIST patchification + synthetic audio tokens
│   ├── train.py         ← Training loop
│   └── visualize.py     ← All plotting code
└── demo/
    ├── demo_numpy.py    ← Standalone demo, generates all figures
    └── run_demo.py      ← Full PyTorch train + demo
```

---

## The three ideas this implements

### 1. DiTBlock with adaLN-zero (Wan / Peebles & Xie 2023)

Standard transformers condition on context by concatenating it to the input.
DiT does something smarter: it uses the timestep to *modulate the LayerNorm* itself.

```python
# t → MLP → scale, shift, gate (all zero-init)
params = silu(t_emb @ W1 + b1) @ W2 + b2   # → 6 vectors of size D
shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = split(params, 6)

x_attn = LN(x) * (1 + scale_a) + shift_a   # shifted+scaled norm
x = x + gate_a * SelfAttn(x_attn)           # gated residual (gate=0 at init)
```

The zero-initialization of the output gate means the block is a perfect identity
at the start of training — no output, no noise in the gradients. This is what
makes DiT stable to train at scale despite the complex conditioning.

### 2. Twin-Backbone Fusion (Ovi §3.2)

The key Ovi insight: don't train video and audio separately and try to sync them.
Train them **together** in a single forward pass, letting them talk to each other
via bidirectional cross-attention between every few blocks.

```python
# Two identical DiT streams:
v = video_dit_block(v, timestep)
a = audio_dit_block(a, timestep)

# Bidirectional cross-attention (the "twin" part):
v = v + tanh(g_v) * CrossAttn(query=v, key_value=a)  # video ← audio
a = a + tanh(g_a) * CrossAttn(query=a, key_value=v)  # audio ← video
```

The scalar gates `g_v`, `g_a` are **initialized to zero**, so `tanh(0) = 0` —
at step 0, the model is two independent denoisers. As training progresses, the
gates open naturally wherever cross-modal context helps. This is a principled
way to add a high-capacity pathway without destabilizing early training.

### 3. Shared diffusion schedule

Both modalities are noised with the same beta schedule and denoised in one
forward pass. This forces the model to learn joint structure (when the video
shows a "3", the audio should have the "3" frequency) rather than two
independent marginal distributions.

---

## Toy dataset

- **Video tokens**: fake 28×28 "digits" (Gaussian blobs at digit-dependent positions)
  patchified into 49 tokens of dimension 16 — same structure as a real video VAE output
- **Audio tokens**: sine waves with digit-dependent frequencies, tiled to (49, 16)
  — a crude mel-spectrogram stand-in

The model doesn't know the correspondence; it has to learn it from the joint noising.

---

## Learnings in my own words

**Wan** showed that the Diffusion Transformer (DiT) architecture — originally
designed for image generation — scales gracefully to video when you pair it with
a strong VAE that compresses spatiotemporal patches. The innovation isn't
architectural novelty, it's engineering discipline: careful data curation,
the right pretraining curriculum, and scaling laws that actually hold.

**Ovi** takes Wan's video backbone and asks: what's the minimal change needed to
generate audio too? The answer turns out to be surprisingly clean. You initialize
an audio tower with the *exact same architecture* as the video tower, and then
add cross-attention bridges between them at regular intervals. The "twin backbone"
name is literal — it's the same transformer, twice, talking to itself across
modalities.

What I find most elegant is the gate initialization trick. It's a recurring pattern
in modern deep learning (LoRA, soft prompts, adapter layers all do this): start
with a model that provably works (two independent denoisers), and add a learnable
zero-initialized residual path that contributes nothing on day one. The model earns
the right to use the cross-modal pathway by gradient descent.

The harder part that this toy glosses over is the timing synchronization. In the
real Ovi model, the audio and video towers share **scaled RoPE embeddings** so they
have a common notion of "where in time we are." Getting a 5-second video frame to
know it corresponds to the same 5-second window in the audio is non-trivial when
the two modalities are tokenized at different temporal resolutions. The paper
handles this by scaling the RoPE frequencies so that token positions across
modalities map to the same continuous time axis — that's the part I'd want to
understand better from Calder directly.

---

## Credits

Architecture: Peebles & Xie (2023), "Scalable Diffusion Models with Transformers" (DiT)
Wan: Team Wan et al., arXiv 2503.20314
Ovi: Low, Wang, Katyal, arXiv 2510.01284
DDPM: Ho et al. (2020), "Denoising Diffusion Probabilistic Models"
