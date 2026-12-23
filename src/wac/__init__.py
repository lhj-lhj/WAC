"""WAC: World-Actor-Critic model on a FLUX.2 backbone."""

from importlib import import_module

__all__ = [
    "WACModel",
    "WACOutput",
    "SequenceSegments",
    "build_attention_bias",
    "load_backbone_checkpoint",
]


def __getattr__(name: str):
    if name in __all__:
        return getattr(import_module(".model", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
