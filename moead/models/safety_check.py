"""Zero-Parameter 0.25m Ego-Footprint Semantic BEV Safety Check.

Reuses the frozen TransFuser `_bev_semantic_head` output (B, 7, 128, 256) covering:
  x in [0, 32m] (H axis), y in [-32m, +32m] (W axis) at 0.25 m/px resolution.
Semantic channels:
  0: background (off-road)
  1: drivable road (lane + intersection)
  2: walkways (off-road sidewalk)
  3: lane centerline
  4: static obstacles (barriers, cones, signs)
  5: vehicles (at t=0; road underneath is drivable)
  6: pedestrians (at t=0; road underneath is drivable)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

# Chrysler Pacifica ego bounding-box corners & geometric center relative to rear axle (meters)
_CORNER_DX = (3.90, 3.90, -1.10, -1.10, 1.40)  # FL, FR, RL, RR, Center
_CORNER_DY = (1.15, -1.15, 1.15, -1.15, 0.00)


def sample_semantic_bev_at_xy(sem_probs: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample (B, 7, H, W) semantic probabilities at ego-frame coordinates (B, N, P, 2)."""
    gw = xy[..., 1] / 32.0
    gh = (xy[..., 0] / 16.0) - 1.0
    grid = torch.stack([gw, gh], dim=-1)
    sampled = F.grid_sample(sem_probs, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled.permute(0, 2, 3, 1).contiguous()


def compute_ego_footprint_semantic_scores(
    sem_logits: torch.Tensor,
    candidates: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Compute zero-parameter 4-corner rigid-body safety scores from 0.25m semantic BEV logits.

    Args:
        sem_logits: (B, 7, H, W) logits from frozen `_bev_semantic_head`
        candidates: (B, N, 8, 3) candidate trajectories (x, y, heading)

    Returns:
        dict with keys:
          - p_drivable_min:  (B, N) worst-case (8 steps x 4 corners) on-road probability
          - p_drivable_mean: (B, N) mean on-road probability
          - p_static_clear:  (B, N) worst-case static-obstacle-free probability
          - p_centerline:    (B, N) mean lane-centerline alignment probability
    """
    sem_probs = F.softmax(sem_logits.float(), dim=1)
    B, N, T, _ = candidates.shape
    x = candidates[..., 0]
    y = candidates[..., 1]
    yaw = candidates[..., 2]
    cy = torch.cos(yaw)
    sy = torch.sin(yaw)

    dx = torch.tensor(_CORNER_DX, device=candidates.device, dtype=candidates.dtype).view(1, 1, 1, 5)
    dy = torch.tensor(_CORNER_DY, device=candidates.device, dtype=candidates.dtype).view(1, 1, 1, 5)

    cx = x.unsqueeze(-1) + cy.unsqueeze(-1) * dx - sy.unsqueeze(-1) * dy
    cy_pts = y.unsqueeze(-1) + sy.unsqueeze(-1) * dx + cy.unsqueeze(-1) * dy
    pts = torch.stack([cx, cy_pts], dim=-1).view(B, N, T * 5, 2)

    probs = sample_semantic_bev_at_xy(sem_probs, pts).view(B, N, T, 5, 7)
    in_bounds = (cx >= 0.5) & (cx <= 31.5) & (cy_pts.abs() <= 31.0)
    p_offroad = torch.where(in_bounds, probs[..., 0] + probs[..., 2], torch.zeros_like(cx))
    p_static = torch.where(in_bounds, probs[..., 4], torch.zeros_like(cx))
    p_center = probs[..., 4, 3]

    max_offroad = p_offroad[..., :4].amax(dim=(-2, -1))
    mean_offroad = p_offroad[..., :4].mean(dim=(-2, -1))
    max_static = p_static[..., :4].amax(dim=(-2, -1))

    return {
        "p_drivable_min": (1.0 - max_offroad).clamp(1e-4, 1.0),
        "p_drivable_mean": (1.0 - mean_offroad).clamp(1e-4, 1.0),
        "p_static_clear": (1.0 - max_static).clamp(1e-4, 1.0),
        "p_centerline": p_center.mean(dim=-1).clamp(0.0, 1.0),
    }


def apply_safety_calibration(
    ranker_scores: torch.Tensor,
    sem_scores: dict[str, torch.Tensor],
    alpha_dac: float = 0.02,
    alpha_obs: float = 0.04,
    beta_center: float = 0.02,
    prog_mult: float = 1.0,
) -> torch.Tensor:
    """Multiplicative physical safety calibration (calibrated once on unseen validation scenes)."""
    calibrated = (
        ranker_scores
        * (sem_scores["p_drivable_min"] ** alpha_dac)
        * (sem_scores["p_static_clear"] ** alpha_obs)
        * (1.0 + beta_center * sem_scores["p_centerline"])
    )
    if prog_mult < 1.0 and calibrated.shape[1] >= 40:
        calibrated = calibrated.clone()
        calibrated[:, 20:40] = calibrated[:, 20:40] * prog_mult
    return calibrated
