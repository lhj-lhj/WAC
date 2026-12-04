"""Dataset profiles: the fixed input contract of each dataset family."""

from __future__ import annotations

from dataclasses import dataclass



@dataclass(frozen=True)
class Profile:
    """Fixed input contract of a dataset family."""
    action_dim: int
    state_dim: int
    image_profile: str
    latent_grid: tuple[int, int]      # (height, width) in FLUX tokens
    views: int = 1                    # number of vertical position-ID bands in the latent grid

    @property
    def image_layout(self) -> tuple[int, int, int]:
        return (*self.latent_grid, self.views)


PROFILES = {
    "dexjoco_mixed8": Profile(44, 46, "dexjoco_mixed_rgb3", (48, 16), views=3),
    "robotwin50": Profile(14, 14, "g3", (18, 16)),
}
