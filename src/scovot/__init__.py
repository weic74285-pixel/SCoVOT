"""SCoVOT: spatial domain identification across sampled time points."""

__version__ = "0.1.0"
__all__ = ["SCoVOT", "__version__"]


def __getattr__(name):
    if name == "SCoVOT":
        from .models.scovot import SCoVOT
        return SCoVOT
    raise AttributeError(name)
