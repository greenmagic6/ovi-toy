"""
ovi_toy/train.py

Training loop for the toy twin-backbone denoiser.
Runs in ~30 seconds on CPU for the default config.
"""

import time
import torch
from .model import TwinBackboneDenoiser
from .diffusion import GaussianDiffusion
from .data import get_loaders


def train(
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 1e-3,
    n_blocks: int = 4,
    hidden_dim: int = 64,
    device_str: str = "auto",
    data_root: str = "./data",
    log_every: int = 50,
    seed: int = 42,
):
    torch.manual_seed(seed)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    ) if device_str == "auto" else torch.device(device_str)

    print(f"Device: {device}")

    model = TwinBackboneDenoiser(
        n_tokens=49,
        token_dim=16,
        hidden_dim=hidden_dim,
        n_heads=4,
        n_blocks=n_blocks,
        cond_dim=128,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params:,}  ({n_params/1e3:.1f}K)")

    diffusion = GaussianDiffusion(n_timesteps=1000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_loader, val_loader = get_loaders(batch_size=batch_size, root=data_root)

    history = {"train_loss": [], "val_loss": []}
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for step, (v0, a0, _) in enumerate(train_loader):
            v0, a0 = v0.to(device), a0.to(device)
            optimizer.zero_grad()
            loss, lv, la = diffusion.loss(model, v0, a0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += loss.item()

            if (step + 1) % log_every == 0:
                print(f"  Epoch {epoch} step {step+1:4d}  loss={loss.item():.4f}  "
                      f"(v={lv:.4f}, a={la:.4f})")

        scheduler.step()
        avg_train = running_loss / len(train_loader)
        history["train_loss"].append(avg_train)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for v0, a0, _ in val_loader:
                v0, a0 = v0.to(device), a0.to(device)
                loss, _, _ = diffusion.loss(model, v0, a0)
                val_loss += loss.item()
        avg_val = val_loss / len(val_loader)
        history["val_loss"].append(avg_val)

        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{epochs}  train={avg_train:.4f}  val={avg_val:.4f}  "
              f"({elapsed:.1f}s elapsed)")

    print(f"\nTraining complete in {time.time() - t0:.1f}s")
    return model, diffusion, history


if __name__ == "__main__":
    model, diffusion, history = train(epochs=5)
