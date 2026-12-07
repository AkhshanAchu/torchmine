"""Optional dependency helpers."""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType

_EXTRA_FOR = {
    "rich": "rich",
    "tensorboard": "tb",
    "torch.utils.tensorboard": "tb",
    "matplotlib": "plots",
    "matplotlib.pyplot": "plots",
    "torchvision": "vision",
    "PIL": "vision",
    "pynvml": "gpu",
}


def has(name: str) -> bool:
    """Return True if module `name` can be imported."""
    try:
        return importlib.util.find_spec(name.split(".")[0]) is not None
    except (ImportError, ValueError):
        return False


def require(name: str, extra: str | None = None) -> ModuleType:
    """Import `name` or raise ImportError telling the user which extra to install."""
    extra = extra or _EXTRA_FOR.get(name, _EXTRA_FOR.get(name.split(".")[0], "all"))
    try:
        return importlib.import_module(name)
    except ImportError as e:
        raise ImportError(
            f"'{name}' is required for this feature: pip install torchmine[{extra}]"
        ) from e
