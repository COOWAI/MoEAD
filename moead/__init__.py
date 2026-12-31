"""MoEAD: Heterogeneous Behavior Mixture-of-Experts for Real-Time End-to-End Diffusion Driving (Inference & Evaluation)."""
from __future__ import annotations

__version__ = "1.0.0"

# Guard compatibility between older `diffusers` releases and newer `huggingface_hub` (>=0.26)
try:
    import huggingface_hub as _hf_hub

    if not hasattr(_hf_hub, "cached_download") and hasattr(_hf_hub, "hf_hub_download"):
        _hf_hub.cached_download = _hf_hub.hf_hub_download  # type: ignore[attr-defined]
except Exception:
    pass

from moead.models.decoder import (
    GeometricTurningExpert,
    HeterogeneousBehaviorMoEDecoder,
    HeterogeneousBehaviorMoEDecoderLayer,
    HomogeneousFFNExpert,
    InteractiveYieldingExpert,
    LaneChangeCoupledExpert,
    LongitudinalProgressExpert,
    MoEADPlanner,
    TrajectoryBehaviorRouter,
)
from moead.models.ranker import DifferentiableRankerCritic, TrajectoryRanker, ranking_score
from moead.models.safety_check import apply_safety_calibration, compute_ego_footprint_semantic_scores

__all__ = [
    "__version__",
    "LongitudinalProgressExpert",
    "GeometricTurningExpert",
    "InteractiveYieldingExpert",
    "LaneChangeCoupledExpert",
    "HomogeneousFFNExpert",
    "TrajectoryBehaviorRouter",
    "HeterogeneousBehaviorMoEDecoderLayer",
    "HeterogeneousBehaviorMoEDecoder",
    "MoEADPlanner",
    "TrajectoryRanker",
    "DifferentiableRankerCritic",
    "ranking_score",
    "compute_ego_footprint_semantic_scores",
    "apply_safety_calibration",
]
