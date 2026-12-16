"""Five embedding operations with interchangeable CPU implementations."""

from fastembedops.engine import Engine, GroupResult, KMeansResult, get_backend

__all__ = ["Engine", "GroupResult", "KMeansResult", "get_backend"]
__version__ = "0.1.0.post1"
