# Core numpy-only implementation (always importable)
from .model_numpy import TwinDenoiser_np, DiTBlock_np, FusionBlock_np

__all__ = [
    "TwinDenoiser_np", "DiTBlock_np", "FusionBlock_np",
]

# PyTorch-based modules loaded lazily to avoid ImportError when torch is absent
def _load_torch_modules():
    from .model import TwinBackboneDenoiser, DiTBlock, FusionBlock
    from .diffusion import GaussianDiffusion
    from .data import get_loaders, MNISTAudioVideoDataset
    from .train import train
    from .visualize import plot_loss_curves, plot_samples, plot_gate_values, plot_noising_trajectory
    return locals()
