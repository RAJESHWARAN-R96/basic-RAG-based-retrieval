"""Shared runtime helpers for the RAG scripts."""

import os


def disable_broken_hub_kernels():
    """Disable Hugging Face hub kernels when the optional native extension cannot load."""
    try:
        import kernels  # noqa: F401
    except (ImportError, OSError):
        os.environ.setdefault("USE_HUB_KERNELS", "NO")
        import transformers.utils.import_utils as import_utils

        import_utils.is_kernels_available = lambda *args, **kwargs: False
