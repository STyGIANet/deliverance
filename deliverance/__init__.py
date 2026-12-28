"""Deliverance expert-parallel MoE backend. Import the CUDA runtime only on demand."""

__all__ = ["Deliverance", "configure_kernel", "current_tuning"]


def __getattr__(name):
    if name in __all__:
        from . import backend

        return getattr(backend, name)
    raise AttributeError(name)
