"""
ovi_toy/data.py

Toy dataset: MNIST digits as "video frames", synthetic audio tokens.

Why MNIST?
  - Tiny, fast to load, no internet needed (torchvision)
  - 28×28 = 784 pixels → we split into 4×4 patches → 49 tokens of dim 16
  - This mirrors how real video is tokenised by a VAE into spatiotemporal patches

"Audio" tokens are constructed as:
  - A low-frequency sine wave envelope (carrier) that encodes the digit class
  - Corrupted with Gaussian noise to make the task non-trivial
  - Same patch shape (49 × 16) so the twin backbones are weight-compatible

The model doesn't *need* to learn to align them — that's the whole point of
Ovi's cross-modal fusion: the joint training teaches the model that when the
video shows a "3", the audio should sound like the "3-frequency" sine wave.
"""

import math
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def patchify(imgs: torch.Tensor, patch_size: int = 4) -> torch.Tensor:
    """
    Split (B, 1, H, W) grayscale images into non-overlapping patches.
    Returns (B, num_patches, patch_size**2).
    """
    B, C, H, W = imgs.shape
    assert H % patch_size == 0 and W % patch_size == 0
    nph, npw = H // patch_size, W // patch_size
    x = imgs.reshape(B, C, nph, patch_size, npw, patch_size)
    x = x.permute(0, 2, 4, 1, 3, 5)          # (B, nph, npw, C, ph, pw)
    x = x.reshape(B, nph * npw, C * patch_size * patch_size)
    return x   # (B, 49, 16) for MNIST with patch_size=4


def make_audio_tokens(labels: torch.Tensor, n_tokens: int = 49, token_dim: int = 16) -> torch.Tensor:
    """
    Synthetic "audio" tokens for a batch of digit labels.

    Each digit class maps to a distinct carrier frequency.
    The token sequence is a sine wave sampled at n_tokens points, tiled
    to token_dim channels with phase offsets — like a very crude mel spectrogram.

    In the real Ovi model the audio is a proper mel spectrogram extracted from
    waveforms; here we use this synthetic version to demonstrate joint conditioning.
    """
    B = labels.shape[0]
    # Map label 0-9 to frequencies in [1, 5] Hz (arbitrary units)
    freqs = 1.0 + labels.float() * 0.4   # (B,)
    t = torch.linspace(0, 1, n_tokens, device=labels.device)  # (n_tokens,)
    # (B, n_tokens)
    signal = torch.sin(2 * math.pi * freqs[:, None] * t[None, :])
    # Tile to token_dim with phase offsets
    phases = torch.linspace(0, math.pi, token_dim, device=labels.device)
    # (B, n_tokens, token_dim)
    audio = torch.sin(2 * math.pi * freqs[:, None, None] * t[None, :, None] + phases[None, None, :])
    audio = audio * 0.5   # scale to ~[-0.5, 0.5], similar to normalised image patches
    noise = torch.randn_like(audio) * 0.05
    return audio + noise


class MNISTAudioVideoDataset(Dataset):
    """
    Wraps torchvision MNIST and produces paired (video_tokens, audio_tokens) tensors.
    """

    def __init__(self, root: str = "./data", train: bool = True, patch_size: int = 4):
        try:
            from torchvision import datasets, transforms
        except ImportError:
            raise ImportError("pip install torchvision")

        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),  # → [-1, 1]
        ])
        self.mnist = datasets.MNIST(root=root, train=train, download=True, transform=transform)
        self.patch_size = patch_size

    def __len__(self):
        return len(self.mnist)

    def __getitem__(self, idx):
        img, label = self.mnist[idx]         # img: (1, 28, 28), label: int
        v_tokens = patchify(img.unsqueeze(0), self.patch_size).squeeze(0)   # (49, 16)
        a_tokens = make_audio_tokens(torch.tensor([label]), n_tokens=49, token_dim=16).squeeze(0)
        return v_tokens, a_tokens, label


def get_loaders(batch_size: int = 128, root: str = "./data"):
    train_ds = MNISTAudioVideoDataset(root=root, train=True)
    val_ds   = MNISTAudioVideoDataset(root=root, train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    return train_loader, val_loader
