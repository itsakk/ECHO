"""ECHO: latent flow matching for spatio-temporal PDEs on grids, meshes and point clouds.

Two stages:
  1. an autoencoder compresses fields (regular grids, meshes or point clouds) into latent videos;
  2. ECHO, a transformer trained with masked flow matching, generates the unknown latent frames:
     forecasting, backward prediction, interpolation in time or generation from scratch.
"""

from echo.encoders import build_autoencoder, load_autoencoder
from echo.model import Echo, EchoConfig, condition_latents, load_echo, predict, rollout, sample, task_mask

__version__ = "1.0.0"
__all__ = ["Echo", "EchoConfig", "build_autoencoder", "load_autoencoder", "load_echo", "condition_latents", "predict",
           "rollout", "sample", "task_mask"]
