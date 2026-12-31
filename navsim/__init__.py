"""NAVSIM v1.1 planning & evaluation package bundled with MoEAD."""
from __future__ import annotations

try:
    import huggingface_hub as _hf_hub

    if not hasattr(_hf_hub, "cached_download") and hasattr(_hf_hub, "hf_hub_download"):
        _hf_hub.cached_download = _hf_hub.hf_hub_download  # type: ignore[attr-defined]
except Exception:
    pass
