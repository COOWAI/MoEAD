"""Lightweight Frozen Trajectory Ranker (435K trainable params + 2.3K frozen status buffers).

Candidate-independent cross-attention scorer that predicts the 5 closed-loop NAVSIM
sub-metrics (NC, DAC, TTC, Comfort, EP) for arbitrary candidate pools and composes them
using the algebraic PDMS formula:
    S_Ranker(tau) = p_NC * p_DAC * (5 * p_TTC + 2 * p_Comf + 5 * p_EP) / 12.

All controlled evaluations in MoEAD share the exact same pre-trained, permanently frozen
TrajectoryRanker checkpoint trained strictly on navtrain before MoEAD decoder training.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from moead.utils.checkpoint import file_sha256

METRICS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "comfort",
    "ego_progress",
)


def trajectory_encoding(trajectory: torch.Tensor) -> torch.Tensor:
    """Encode (..., 8, 3) trajectories as (..., 8, 5) = [x, y, sin(yaw), cos(yaw), t/8]."""
    if trajectory.shape[-2:] != (8, 3):
        raise ValueError(f"Expected (..., 8, 3) trajectory, got {tuple(trajectory.shape)}")
    t = torch.arange(1, 9, device=trajectory.device, dtype=trajectory.dtype) / 8.0
    t = t.expand(trajectory.shape[:-1])
    return torch.stack(
        (trajectory[..., 0], trajectory[..., 1], trajectory[..., 2].sin(), trajectory[..., 2].cos(), t),
        dim=-1,
    )


def ranking_score(metric_probabilities: torch.Tensor) -> torch.Tensor:
    """Compose predicted [NC, DAC, TTC, Comfort, EP] probabilities into PDMS score."""
    nc, dac, ttc, comfort, ep = metric_probabilities.unbind(-1)
    return nc * dac * (5.0 * ttc + 2.0 * comfort + 5.0 * ep) / 12.0


class OfficialStatusEgo(nn.Module):
    """Frozen official Linear(8, 256) status encoder followed by a 2-layer MLP adapter."""

    def __init__(self, dimension: int, original_last_layer: nn.Module):
        super().__init__()
        self.register_buffer("official_weight", torch.zeros(256, 8))
        self.register_buffer("official_bias", torch.zeros(256))
        self.adapter = nn.Sequential(nn.Linear(256, dimension), nn.ReLU(), original_last_layer)

    def encode(self, status: torch.Tensor) -> torch.Tensor:
        return F.linear(status.detach(), self.official_weight, self.official_bias)

    def forward(self, status: torch.Tensor) -> torch.Tensor:
        return self.adapter(self.encode(status))


class TrajectoryRanker(nn.Module):
    """Candidate-independent cross-attention trajectory scorer (~435K params)."""

    def __init__(self, dimension: int = 128):
        super().__init__()
        self.trajectory = nn.Sequential(nn.Linear(40, dimension), nn.ReLU(), nn.Linear(dimension, dimension))
        self.bev = nn.Linear(256, dimension)
        self.agents = nn.Linear(256, dimension)
        self.types = nn.Parameter(torch.empty(2, dimension))
        nn.init.normal_(self.types, std=0.02)
        self.norm_cross = nn.LayerNorm(dimension)
        self.cross = nn.MultiheadAttention(dimension, 4, dropout=0, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dimension)
        self.ffn = nn.Sequential(nn.Linear(dimension, dimension * 4), nn.ReLU(), nn.Linear(dimension * 4, dimension))
        self.ego = nn.Sequential(nn.Linear(8, dimension), nn.ReLU(), nn.Linear(dimension, dimension))
        self.metric_heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(dimension, dimension), nn.ReLU(), nn.Linear(dimension, 1)) for _ in METRICS]
        )
        self.similarity = nn.Sequential(nn.Linear(dimension, dimension), nn.ReLU(), nn.Linear(dimension, 1))

    def forward(self, candidates: torch.Tensor, bev: torch.Tensor, agents: torch.Tensor, status: torch.Tensor) -> dict:
        if (
            candidates.ndim != 4
            or candidates.shape[1] < 1
            or candidates.shape[2:] != (8, 3)
            or bev.shape[1:] != (64, 256)
            or agents.shape[1:] != (30, 256)
            or status.shape[1:] != (8,)
        ):
            raise ValueError("Invalid TrajectoryRanker input shapes")
        memory = torch.cat((self.bev(bev.detach()) + self.types[0], self.agents(agents.detach()) + self.types[1]), 1)
        query = self.trajectory(trajectory_encoding(candidates.detach()).flatten(-2))
        normalized = self.norm_cross(query)
        query = query + self.cross(normalized, memory, memory, need_weights=False)[0]
        query = query + self.ffn(self.norm_ffn(query))
        query = query + self.ego(status.detach())[:, None]
        logits = torch.cat([head(query) for head in self.metric_heads], -1)
        return {"metric_logits": logits, "similarity_logits": self.similarity(query).squeeze(-1)}


def build_ranker(protocol: dict, initialize_official: bool = False) -> TrajectoryRanker:
    """Construct TrajectoryRanker matching saved checkpoint protocol."""
    model = TrajectoryRanker(protocol["ranker"]["dimension"])
    source = protocol["ranker"].get("ego_source", "raw_status")
    if source == "raw_status":
        return model
    if source != "official_status_embedding":
        raise ValueError(f"Unsupported ego source: {source}")
    with torch.random.fork_rng(devices=[]):
        model.ego = OfficialStatusEgo(protocol["ranker"]["dimension"], model.ego[2])
    if initialize_official:
        assets = protocol["assets"]
        if file_sha256(assets["official_checkpoint"]) != assets["official_checkpoint_sha256"]:
            raise ValueError("Official checkpoint hash mismatch")
        payload = torch.load(assets["official_checkpoint"], map_location="cpu", weights_only=False)
        prefix = "agent._transfuser_model._status_encoding."
        weight = payload["state_dict"][prefix + "weight"]
        bias = payload["state_dict"][prefix + "bias"]
        model.ego.official_weight.copy_(weight)
        model.ego.official_bias.copy_(bias)
    return model


class DifferentiableRankerCritic(nn.Module):
    """Frozen TrajectoryRanker inference wrapper returning predicted metric probabilities and PDMS."""

    def __init__(self, checkpoint_path: str | None = None, expected_sha256: str | None = None, dimension: int = 128):
        super().__init__()
        if checkpoint_path is not None:
            if expected_sha256 is not None and file_sha256(checkpoint_path) != expected_sha256:
                raise ValueError(f"Ranker checkpoint SHA256 mismatch: {checkpoint_path}")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.ranker = build_ranker(payload["protocol"], initialize_official=False)
            self.ranker.load_state_dict(payload["state_dict"], strict=True)
        else:
            self.ranker = TrajectoryRanker(dimension=dimension)
        self.ranker.eval().requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.ranker.eval()
        return self

    def forward(
        self,
        candidates: torch.Tensor,
        bev: torch.Tensor,
        agents: torch.Tensor,
        status: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        r = self.ranker
        memory = torch.cat(
            (r.bev(bev.detach()) + r.types[0], r.agents(agents.detach()) + r.types[1]),
            dim=1,
        )
        query = r.trajectory(trajectory_encoding(candidates).flatten(-2))
        normalized = r.norm_cross(query)
        query = query + r.cross(normalized, memory, memory, need_weights=False)[0]
        query = query + r.ffn(r.norm_ffn(query))
        query = query + r.ego(status.detach())[:, None]
        metric_logits = torch.cat([head(query) for head in r.metric_heads], dim=-1)
        metric_probs = metric_logits.sigmoid()
        pred_pdms = ranking_score(metric_probs)
        return {
            "metric_logits": metric_logits,
            "metric_probs": metric_probs,
            "pred_pdms": pred_pdms,
        }
