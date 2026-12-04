"""WAC: World-Actor-Critic model on a FLUX.2 backbone."""

from importlib import import_module

__all__ = [
    "WACModel",
    "WACOutput",
    "SequenceSegments",
    "build_attention_bias",
    "configure_trainable_parameters",
    "load_backbone_checkpoint",
]


def __getattr__(name: str):
    if name in {"SequenceSegments", "build_attention_bias"}:
        return getattr(import_module(".model.attention_mask", __name__), name)
    if name in {"WACModel", "WACOutput"}:
        return getattr(import_module(".model.model", __name__), name)
    if name in {
        "configure_trainable_parameters",
        "load_backbone_checkpoint",
    }:
        return getattr(import_module(".model.pretrained", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
