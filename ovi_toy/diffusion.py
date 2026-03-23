"""
ovi_toy/diffusion.py

Simple DDPM noise schedule and sampling utilities.
We use the epsilon-prediction (noise-prediction) objective throughout,
which is what both Wan and standard flow-matching-based models use at their core.
"""

import torch
import torch.nn.functional as F


class GaussianDiffusion:
    """
    Minimal DDPM forward process and reverse sampling.
    Reference: Ho et al. (2020), "Denoising Diffusion Probabilistic Models"

    This class is shared across both modalities — video and audio noising
    use the same schedule, which mirrors how Ovi treats them as a unified process.
    """

    def __init__(self, n_timesteps: int = 1000, beta_start: float = 1e-4, beta_end: float = 0.02):
        self.T = n_timesteps
        betas = torch.linspace(beta_start, beta_end, n_timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # Precompute sqrt terms needed for q(x_t | x_0) and the loss
        self.register("betas", betas)
        self.register("sqrt_alphas_cumprod", alphas_cumprod.sqrt())
        self.register("sqrt_one_minus_alphas_cumprod", (1.0 - alphas_cumprod).sqrt())
        # For reverse step
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        self.register("posterior_mean_coef1", betas * alphas_cumprod_prev.sqrt() / (1.0 - alphas_cumprod))
        self.register("posterior_mean_coef2", (1.0 - alphas_cumprod_prev) * alphas.sqrt() / (1.0 - alphas_cumprod))
        self.register("posterior_variance", betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod))

    def register(self, name, tensor):
        setattr(self, name, tensor)

    def _broadcast(self, attr_name, t, shape):
        """Extract scalar at each t and broadcast to shape."""
        vals = getattr(self, attr_name).to(t.device)
        out = vals[t]
        while out.dim() < len(shape):
            out = out.unsqueeze(-1)
        return out.expand(shape)

    # ------------------------------------------------------------------
    # Forward process: q(x_t | x_0) = N(sqrt(ā_t)*x0, (1-ā_t)*I)
    # ------------------------------------------------------------------
    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None):
        """
        Add noise to clean data x0 at timestep t.
        Returns x_t, the added noise.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        mean = self._broadcast("sqrt_alphas_cumprod", t, x0.shape) * x0
        std = self._broadcast("sqrt_one_minus_alphas_cumprod", t, x0.shape)
        return mean + std * noise, noise

    # ------------------------------------------------------------------
    # Training loss: epsilon-prediction MSE (simplified DDPM objective)
    # ------------------------------------------------------------------
    def loss(self, model, v0: torch.Tensor, a0: torch.Tensor):
        """
        Sample random timesteps, noise both modalities, predict the noise.
        Returns combined MSE loss and per-modality losses.
        """
        B = v0.shape[0]
        device = v0.device
        t = torch.randint(0, self.T, (B,), device=device)

        # Noise both modalities independently (they share the schedule but not the noise)
        v_noisy, v_noise = self.q_sample(v0, t)
        a_noisy, a_noise = self.q_sample(a0, t)

        v_pred, a_pred = model(v_noisy, a_noisy, t)

        loss_v = F.mse_loss(v_pred, v_noise)
        loss_a = F.mse_loss(a_pred, a_noise)
        return loss_v + loss_a, loss_v.item(), loss_a.item()

    # ------------------------------------------------------------------
    # Reverse process: ancestral sampling (DDPM)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def p_sample(self, model, v_t: torch.Tensor, a_t: torch.Tensor, t: int):
        """One reverse step: (x_t, t) → x_{t-1}"""
        device = v_t.device
        t_batch = torch.full((v_t.shape[0],), t, device=device, dtype=torch.long)

        v_pred, a_pred = model(v_t, a_t, t_batch)

        def step(x_t, eps_pred, t_idx):
            c1 = self._broadcast("posterior_mean_coef1", t_batch, x_t.shape)
            c2 = self._broadcast("posterior_mean_coef2", t_batch, x_t.shape)
            # Recover x0 estimate from noise prediction
            sqrt_recip = 1.0 / self._broadcast("sqrt_alphas_cumprod", t_batch, x_t.shape)
            sqrt_om = self._broadcast("sqrt_one_minus_alphas_cumprod", t_batch, x_t.shape)
            x0_est = sqrt_recip * (x_t - sqrt_om * eps_pred)
            x0_est = x0_est.clamp(-1, 1)
            mu = c1 * x0_est + c2 * x_t
            if t_idx > 0:
                var = self._broadcast("posterior_variance", t_batch, x_t.shape)
                mu = mu + var.sqrt() * torch.randn_like(x_t)
            return mu

        v_prev = step(v_t, v_pred, t)
        a_prev = step(a_t, a_pred, t)
        return v_prev, a_prev

    @torch.no_grad()
    def sample(self, model, shape, device, stride: int = 50):
        """
        Full reverse-process sampling.
        shape: (B, n_tokens, token_dim)
        stride: only run every `stride` steps for speed in the demo
        """
        v = torch.randn(shape, device=device)
        a = torch.randn(shape, device=device)
        steps = list(range(self.T - 1, -1, -stride))
        for t in steps:
            v, a = self.p_sample(model, v, a, t)
        return v, a
