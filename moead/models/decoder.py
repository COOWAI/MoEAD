"""MoEAD Core Architecture: Modality-Isolated Heterogeneous Behavior MoE Diffusion Decoder.

Implements:
  - Shared Base Expert (warm-started 1-to-1 from official DiffusionDrive diffusion decoder layer):
      CrossBEV -> CrossAgent -> CrossEgo -> FFN -> LayerNorm -> h_shared
  - 4 Modality-Isolated, Zero-Initialized Heterogeneous Behavior Experts:
      1. LongitudinalProgressExpert (BEV + Ego Status; 1.0x / 1.15x / 1.30x 24-pt lookahead probe)
      2. GeometricTurningExpert     (BEV only; +/-1.5m tangent-normal 24-pt boundary probe)
      3. InteractiveYieldingExpert  (Agents + Ego Status; kinematics-modulated cross-attention)
      4. LaneChangeCoupledExpert    (BEV -> Agents two-stage cascade)
  - Parameter-Matched Homogeneous 4xFFN MoE ablation mode (`homogeneous_ffn=True`)
  - Trajectory-Level Top-2 Sparse Behavior Router (`TrajectoryBehaviorRouter`)
  - Classification-Regression Gradient Decoupling (`detach_cls=True`)
  - Single-Rollout 6-Branch Parallel Multi-Behavior Hypothesis Decoding (6 x 20 = 120 candidates)

Note on checkpoint compatibility:
  All PyTorch attribute names (`cross_bev_attention`, `expert_progress`, `expert_turning`,
  `expert_interactive`, `expert_lane_change`, `behavior_router`, etc.) are preserved identically
  so released checkpoints load with `strict=True`.
"""
from __future__ import annotations

import copy
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from navsim.agents.diffusiondrive.modules.blocks import (
    GridSampleCrossBEVAttention,
    gen_sineembed_for_position,
)
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_model_v2 import (
    DiffMotionPlanningRefinementModule,
    ModulationLayer,
    V2TransfuserModel,
)
from navsim.common.enums import StateSE2Index

from moead.utils.checkpoint import OFFICIAL_DIFFUSIONDRIVE_SHA256, file_sha256


def extract_trajectory_geometry_summary(noisy_traj_points: torch.Tensor) -> torch.Tensor:
    """Extract 9-D per-trajectory geometric summary for trajectory-level sparse routing.

    Features:
      [disp_x, disp_y, max_abs_y, path_len, mean_speed, speed_change,
       max_abs_yaw, cum_abs_yaw, max_curvature]
    """
    pts = noisy_traj_points.detach()
    origin = torch.zeros_like(pts[..., :1, :])
    full = torch.cat([origin, pts], dim=-2)
    diffs = full[..., 1:, :] - full[..., :-1, :]
    step_dist = torch.linalg.norm(diffs, dim=-1).clamp(min=1e-4)

    disp_x = pts[..., -1, 0] / 30.0
    disp_y = pts[..., -1, 1] / 15.0
    max_abs_y = pts[..., :, 1].abs().amax(dim=-1) / 15.0
    path_len = step_dist.sum(dim=-1) / 30.0
    mean_speed = (step_dist.mean(dim=-1) / 0.5) / 15.0
    speed_change = ((step_dist[..., -1] - step_dist[..., 0]) / 0.5) / 10.0

    headings = torch.atan2(diffs[..., 1], diffs[..., 0])
    max_abs_yaw = headings.abs().amax(dim=-1) / math.pi
    dyaw = headings[..., 1:] - headings[..., :-1]
    dyaw = torch.atan2(torch.sin(dyaw), torch.cos(dyaw))
    cum_abs_yaw = dyaw.abs().sum(dim=-1) / math.pi
    curv = (dyaw.abs() / step_dist[..., 1:].clamp(min=0.25)).amax(dim=-1).clamp(max=2.0)

    return torch.stack(
        [disp_x, disp_y, max_abs_y, path_len, mean_speed, speed_change, max_abs_yaw, cum_abs_yaw, curv],
        dim=-1,
    )


class LongitudinalProgressExpert(nn.Module):
    """Progress Expert (BEV + Ego Status; Agents isolated):
    Samples high-resolution BEV along 1.0x / 1.15x / 1.30x longitudinal lookahead probes (24 pts)
    modulated by 17-D longitudinal kinematics and ego status encoding.
    """

    def __init__(self, d_model: int, d_ffn: int, num_poses: int, config: TransfuserConfig):
        super().__init__()
        self.lookahead_bev = GridSampleCrossBEVAttention(
            embed_dims=d_model,
            num_heads=config.tf_num_head,
            num_points=num_poses * 3,
            config=config,
            in_bev_dims=256,
        )
        self.long_kin_proj = nn.Sequential(
            nn.Linear(17, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.status_proj = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_ffn, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.zero_out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.zero_out.weight)
        nn.init.zeros_(self.zero_out.bias)

    def _build_lookahead_probes(self, traj_points: torch.Tensor) -> torch.Tensor:
        pts = traj_points.detach()
        return torch.cat([pts, pts * 1.15, pts * 1.30], dim=-2)  # (B, M, 24, 2)

    def _longitudinal_kinematics(self, traj_points: torch.Tensor) -> torch.Tensor:
        pts = traj_points.detach()
        origin = torch.zeros_like(pts[..., :1, :])
        full = torch.cat([origin, pts], dim=-2)
        step = torch.linalg.norm(full[..., 1:, :] - full[..., :-1, :], dim=-1)  # (B, M, 8)
        vel = step / 0.5
        acc = (vel[..., 1:] - vel[..., :-1]) / 0.5  # (B, M, 7)
        arc = step.sum(dim=-1, keepdim=True) / 30.0
        end_x = pts[..., -1:, 0] / 30.0
        return torch.cat([vel / 15.0, acc / 5.0, arc, end_x], dim=-1)  # (B, M, 17)

    def forward(
        self,
        h_shared: torch.Tensor,
        noisy_traj_points: torch.Tensor,
        bev_feature: torch.Tensor,
        bev_spatial_shape,
        status_encoding: torch.Tensor,
    ) -> torch.Tensor:
        kin = self.long_kin_proj(self._longitudinal_kinematics(noisy_traj_points))
        q = h_shared + kin + self.status_proj(status_encoding)
        probes = self._build_lookahead_probes(noisy_traj_points)
        h = self.norm1(self.lookahead_bev(q, probes, bev_feature, bev_spatial_shape))
        h = self.norm2(h + self.ffn(h))
        return self.zero_out(h)


class GeometricTurningExpert(nn.Module):
    """Turning Expert (BEV only; Agents & Ego Status isolated):
    Constructs +/-1.5m lateral tangent-normal corridor probes (24 pts) around each waypoint
    to measure drivable road boundary clearance on high-resolution BEV features.
    """

    def __init__(
        self,
        d_model: int,
        d_ffn: int,
        num_poses: int,
        config: TransfuserConfig,
        lateral_offset: float = 1.5,
    ):
        super().__init__()
        self.lateral_offset = lateral_offset
        self.multi_offset_bev = GridSampleCrossBEVAttention(
            embed_dims=d_model,
            num_heads=config.tf_num_head,
            num_points=num_poses * 3,
            config=config,
            in_bev_dims=256,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_ffn, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.zero_out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.zero_out.weight)
        nn.init.zeros_(self.zero_out.bias)

    def _build_boundary_probes(self, traj_points: torch.Tensor) -> torch.Tensor:
        pts = traj_points.detach()
        origin = torch.zeros_like(pts[..., :1, :])
        prev_pts = torch.cat([origin, pts[..., :-1, :]], dim=-2)
        tangent = pts - prev_pts
        norm = torch.linalg.norm(tangent, dim=-1, keepdim=True)
        default_t = torch.zeros_like(tangent)
        default_t[..., 0] = 1.0
        unit_t = torch.where(norm > 1e-3, tangent / norm.clamp(min=1e-3), default_t)
        unit_n = torch.stack([-unit_t[..., 1], unit_t[..., 0]], dim=-1)
        left = pts + self.lateral_offset * unit_n
        right = pts - self.lateral_offset * unit_n
        return torch.cat([left, pts, right], dim=-2)  # (B, M, 24, 2)

    def forward(
        self,
        h_shared: torch.Tensor,
        noisy_traj_points: torch.Tensor,
        bev_feature: torch.Tensor,
        bev_spatial_shape,
    ) -> torch.Tensor:
        probes = self._build_boundary_probes(noisy_traj_points)
        h = self.norm1(self.multi_offset_bev(h_shared, probes, bev_feature, bev_spatial_shape))
        h = self.norm2(h + self.ffn(h))
        return self.zero_out(h)


class InteractiveYieldingExpert(nn.Module):
    """Yield / Interaction Expert (Agents + Ego Status; BEV isolated):
    Modulates queries with 16-D speed/acceleration kinematics and ego status before
    attending exclusively to surrounding dynamic traffic agent tokens.
    """

    def __init__(self, d_model: int, d_ffn: int, config: TransfuserConfig):
        super().__init__()
        self.kin_proj = nn.Sequential(
            nn.Linear(16, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.status_proj = nn.Linear(d_model, d_model)
        self.norm_in = nn.LayerNorm(d_model)
        self.agent_attn = nn.MultiheadAttention(
            d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.1)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_ffn, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.zero_out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.zero_out.weight)
        nn.init.zeros_(self.zero_out.bias)

    def _kinematics_features(self, noisy_traj_points: torch.Tensor) -> torch.Tensor:
        pts = noisy_traj_points.detach()
        origin = torch.zeros_like(pts[..., :1, :])
        full = torch.cat([origin, pts], dim=-2)
        vel = torch.linalg.norm(full[..., 1:, :] - full[..., :-1, :], dim=-1) / 0.5
        acc = (vel[..., 1:] - vel[..., :-1]) / 0.5
        mean_v = vel.mean(dim=-1, keepdim=True)
        return torch.cat([vel / 15.0, acc / 5.0, mean_v / 15.0], dim=-1)  # (B, M, 16)

    def forward(
        self,
        h_shared: torch.Tensor,
        noisy_traj_points: torch.Tensor,
        agents_query: torch.Tensor,
        status_encoding: torch.Tensor,
    ) -> torch.Tensor:
        kin = self.kin_proj(self._kinematics_features(noisy_traj_points))
        q = self.norm_in(h_shared + kin + self.status_proj(status_encoding))
        attn_out = self.agent_attn(q, agents_query, agents_query, need_weights=False)[0]
        h = self.norm1(q + self.dropout(attn_out))
        h = self.norm2(h + self.ffn(h))
        return self.zero_out(h)


class LaneChangeCoupledExpert(nn.Module):
    """Lane-Change Expert (Two-Stage Cascade: BEV Corridor -> Agent Gap Interaction):
    Stage 1 verifies lateral corridor geometry on BEV; Stage 2 queries dynamic agent tokens
    conditioned on the corridor feature to identify safe inter-vehicle gaps.
    """

    def __init__(self, d_model: int, d_ffn: int, num_poses: int, config: TransfuserConfig):
        super().__init__()
        self.stage1_bev = GridSampleCrossBEVAttention(
            embed_dims=d_model,
            num_heads=config.tf_num_head,
            num_points=num_poses,
            config=config,
            in_bev_dims=256,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.stage2_agent = nn.MultiheadAttention(
            d_model,
            config.tf_num_head,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(0.1)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_ffn, d_model),
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.zero_out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.zero_out.weight)
        nn.init.zeros_(self.zero_out.bias)

    def forward(
        self,
        h_shared: torch.Tensor,
        noisy_traj_points: torch.Tensor,
        bev_feature: torch.Tensor,
        bev_spatial_shape,
        agents_query: torch.Tensor,
    ) -> torch.Tensor:
        h = self.norm1(self.stage1_bev(h_shared, noisy_traj_points, bev_feature, bev_spatial_shape))
        attn_out = self.stage2_agent(h, agents_query, agents_query, need_weights=False)[0]
        h = self.norm2(h + self.dropout(attn_out))
        h = self.norm3(h + self.ffn(h))
        return self.zero_out(h)


class HomogeneousFFNExpert(nn.Module):
    """Parameter-matched Homogeneous FFN Expert for strict structural heterogeneity ablation.

    With `hom_dim = round(512 * 1.95) = 998`, the 2-layer homogeneous decoder has 13.10M
    trainable parameters (4.3% MORE than MoEAD's 12.56M heterogeneous decoder).
    """

    def __init__(self, d_model: int, d_ffn: int):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_ffn, d_model),
        )
        self.block2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ffn),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_ffn, d_model),
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.zero_out = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.zero_out.weight)
        nn.init.zeros_(self.zero_out.bias)

    def forward(self, h_shared: torch.Tensor) -> torch.Tensor:
        h = h_shared + self.block1(h_shared)
        h = self.norm_out(h + self.block2(h))
        return self.zero_out(h)


class TrajectoryBehaviorRouter(nn.Module):
    """Per-trajectory Top-2 sparse behavior router conditioned on shared features,
    9-D trajectory geometric summary, and ego status encoding.
    """

    def __init__(self, d_model: int = 256, num_experts: int = 4, top_k: int = 2, noise_std: float = 0.1):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_std = noise_std
        self.geom_proj = nn.Sequential(nn.Linear(9, 64), nn.LayerNorm(64), nn.GELU())
        self.status_proj = nn.Sequential(nn.Linear(d_model, 64), nn.LayerNorm(64), nn.GELU())
        self.router = nn.Sequential(
            nn.LayerNorm(d_model + 128),
            nn.Linear(d_model + 128, 128),
            nn.GELU(),
            nn.Linear(128, num_experts),
        )

    def forward(
        self,
        h_shared: torch.Tensor,
        noisy_traj_points: torch.Tensor,
        status_encoding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        geom = self.geom_proj(extract_trajectory_geometry_summary(noisy_traj_points))
        stat = self.status_proj(status_encoding).expand(-1, h_shared.shape[1], -1)
        logits = self.router(torch.cat([h_shared, geom, stat], dim=-1))
        noisy_logits = (
            logits + self.noise_std * torch.randn_like(logits)
            if (self.training and self.noise_std > 0)
            else logits
        )
        full_probs = F.softmax(logits, dim=-1)
        if self.top_k < self.num_experts:
            topk_vals, topk_idx = torch.topk(noisy_logits, self.top_k, dim=-1)
            masked = torch.full_like(noisy_logits, float("-inf"))
            masked.scatter_(-1, topk_idx, topk_vals)
            sparse_weights = F.softmax(masked, dim=-1)
        else:
            sparse_weights = F.softmax(noisy_logits, dim=-1)
        return sparse_weights, full_probs, logits


class HeterogeneousBehaviorMoEDecoderLayer(nn.Module):
    """Single MoEAD diffusion decoder layer.

    Computation graph (exact implementation):
      1. Shared Base Expert (official DiffusionDrive warm-start):
           h_shared = norm3(ffn(norm2(norm1(CrossBEV + CrossAgent) + CrossEgo)))
      2. Trajectory-level Top-2 sparse router taking (h_shared, geom(tau), status_encoding).
      3. 4 zero-init modality-isolated behavior experts (or homogeneous FFN ablation) taking h_shared.
      4. Residual mixture: h_mix = h_shared + sum_e w_e * delta_e.
      5. Time modulation + shared regression head (+ stop-grad decoupled classification head).
         On the final layer of the final DDIM step, also decodes h_shared and h_shared + delta_e
         in parallel to yield 6 x N multi-behavior candidates.
    """

    def __init__(
        self,
        num_poses: int,
        d_model: int,
        d_ffn: int,
        config: TransfuserConfig,
        expert_ffn_dim: int = 512,
        top_k: int = 2,
        router_noise_std: float = 0.1,
        detach_cls: bool = False,
        homogeneous_ffn: bool = False,
    ):
        super().__init__()
        self.detach_cls = detach_cls
        self.homogeneous_ffn = homogeneous_ffn

        # Exact official DiffusionDrive decoder keys for 1-to-1 warm-start
        self.dropout = nn.Dropout(0.1)
        self.dropout1 = nn.Dropout(0.1)
        self.cross_bev_attention = GridSampleCrossBEVAttention(
            config.tf_d_model, config.tf_num_head, num_points=num_poses, config=config, in_bev_dims=256
        )
        self.cross_agent_attention = nn.MultiheadAttention(
            config.tf_d_model, config.tf_num_head, dropout=config.tf_dropout, batch_first=True
        )
        self.cross_ego_attention = nn.MultiheadAttention(
            config.tf_d_model, config.tf_num_head, dropout=config.tf_dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(config.tf_d_model, config.tf_d_ffn),
            nn.ReLU(),
            nn.Linear(config.tf_d_ffn, config.tf_d_model),
        )
        self.norm1 = nn.LayerNorm(config.tf_d_model)
        self.norm2 = nn.LayerNorm(config.tf_d_model)
        self.norm3 = nn.LayerNorm(config.tf_d_model)
        self.time_modulation = ModulationLayer(config.tf_d_model, 256)
        self.task_decoder = DiffMotionPlanningRefinementModule(
            embed_dims=config.tf_d_model, ego_fut_ts=num_poses, ego_fut_mode=20
        )

        # Router + 4 Behavior Experts (zero-initialized -> exact Epoch-0 baseline equivalence)
        self.behavior_router = TrajectoryBehaviorRouter(
            d_model=d_model, num_experts=4, top_k=top_k, noise_std=router_noise_std
        )
        if homogeneous_ffn:
            hom_dim = int(round(expert_ffn_dim * 1.95))
            self.expert_progress = HomogeneousFFNExpert(d_model, hom_dim)
            self.expert_turning = HomogeneousFFNExpert(d_model, hom_dim)
            self.expert_interactive = HomogeneousFFNExpert(d_model, hom_dim)
            self.expert_lane_change = HomogeneousFFNExpert(d_model, hom_dim)
        else:
            self.expert_progress = LongitudinalProgressExpert(d_model, expert_ffn_dim, num_poses, config)
            self.expert_turning = GeometricTurningExpert(d_model, expert_ffn_dim, num_poses, config)
            self.expert_interactive = InteractiveYieldingExpert(d_model, expert_ffn_dim, config)
            self.expert_lane_change = LaneChangeCoupledExpert(d_model, expert_ffn_dim, num_poses, config)

    def _decode_branch(self, feat, noisy_traj_points, time_embed, global_img):
        h_mod = self.time_modulation(feat, time_embed, global_cond=None, global_img=global_img)
        if self.detach_cls:
            bs, ego_fut_mode, _ = h_mod.shape
            poses_cls = self.task_decoder.plan_cls_branch(h_mod.detach()).squeeze(-1)
            poses_reg = self.task_decoder.plan_reg_branch(h_mod).reshape(
                bs, ego_fut_mode, self.task_decoder.ego_fut_ts, 3
            )
        else:
            poses_reg, poses_cls = self.task_decoder(h_mod)
        poses_reg[..., :2] = poses_reg[..., :2] + noisy_traj_points
        poses_reg[..., StateSE2Index.HEADING] = poses_reg[..., StateSE2Index.HEADING].tanh() * np.pi
        return poses_reg, poses_cls

    def forward(
        self,
        traj_feature: torch.Tensor,
        noisy_traj_points: torch.Tensor,
        bev_feature: torch.Tensor,
        bev_spatial_shape,
        agents_query: torch.Tensor,
        ego_query: torch.Tensor,
        time_embed: torch.Tensor,
        status_encoding: torch.Tensor,
        global_img=None,
        return_multi_behavior: bool = False,
    ):
        # 1. Shared Base Expert (warm-started from official DiffusionDrive)
        h = self.cross_bev_attention(traj_feature, noisy_traj_points, bev_feature, bev_spatial_shape)
        h = h + self.dropout(self.cross_agent_attention(h, agents_query, agents_query)[0])
        h = self.norm1(h)
        h = h + self.dropout1(self.cross_ego_attention(h, ego_query, ego_query)[0])
        h = self.norm2(h)
        h_shared = self.norm3(self.ffn(h))

        # 2. Trajectory-level Top-2 Sparse Behavior Router
        sparse_weights, full_probs, router_logits = self.behavior_router(
            h_shared, noisy_traj_points, status_encoding
        )

        # 3. 4 Modality-Isolated Behavior Experts (or Homogeneous FFN Ablation)
        if self.homogeneous_ffn:
            d_prog = self.expert_progress(h_shared)
            d_turn = self.expert_turning(h_shared)
            d_inter = self.expert_interactive(h_shared)
            d_lc = self.expert_lane_change(h_shared)
        else:
            d_prog = self.expert_progress(h_shared, noisy_traj_points, bev_feature, bev_spatial_shape, status_encoding)
            d_turn = self.expert_turning(h_shared, noisy_traj_points, bev_feature, bev_spatial_shape)
            d_inter = self.expert_interactive(h_shared, noisy_traj_points, agents_query, status_encoding)
            d_lc = self.expert_lane_change(h_shared, noisy_traj_points, bev_feature, bev_spatial_shape, agents_query)

        deltas = torch.stack([d_prog, d_turn, d_inter, d_lc], dim=-2)  # (B, 20, 4, 256)
        h_mix = h_shared + (sparse_weights.unsqueeze(-1) * deltas).sum(dim=-2)

        poses_reg, poses_cls = self._decode_branch(h_mix, noisy_traj_points, time_embed, global_img)
        aux = {
            "sparse_weights": sparse_weights,
            "router_probs": full_probs,
            "router_logits": router_logits,
        }
        if return_multi_behavior:
            # 6 parallel behavior branches reusing shared time_modulation + plan_reg_branch (6 x 20 = 120)
            prog_reg, _ = self._decode_branch(h_shared + d_prog, noisy_traj_points, time_embed, global_img)
            turn_reg, _ = self._decode_branch(h_shared + d_turn, noisy_traj_points, time_embed, global_img)
            inter_reg, _ = self._decode_branch(h_shared + d_inter, noisy_traj_points, time_embed, global_img)
            lc_reg, _ = self._decode_branch(h_shared + d_lc, noisy_traj_points, time_embed, global_img)
            shared_reg, _ = self._decode_branch(h_shared, noisy_traj_points, time_embed, global_img)
            aux["prog_reg"] = prog_reg
            aux["turn_reg"] = turn_reg
            aux["inter_reg"] = inter_reg
            aux["lc_reg"] = lc_reg
            aux["shared_reg"] = shared_reg
        return poses_reg, poses_cls, aux


class HeterogeneousBehaviorMoEDecoder(nn.Module):
    """Two-layer stacked Hetero-MoE Diffusion Decoder."""

    def __init__(self, decoder_layer: HeterogeneousBehaviorMoEDecoderLayer, num_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers

    def forward(
        self,
        traj_feature,
        noisy_traj_points,
        bev_feature,
        bev_spatial_shape,
        agents_query,
        ego_query,
        time_embed,
        status_encoding,
        global_img=None,
        return_multi_behavior: bool = False,
    ):
        poses_reg_list, poses_cls_list, aux_list = [], [], []
        traj_points = noisy_traj_points
        for i, layer in enumerate(self.layers):
            is_last = i == (self.num_layers - 1)
            poses_reg, poses_cls, aux = layer(
                traj_feature,
                traj_points,
                bev_feature,
                bev_spatial_shape,
                agents_query,
                ego_query,
                time_embed,
                status_encoding,
                global_img,
                return_multi_behavior=(return_multi_behavior and is_last),
            )
            poses_reg_list.append(poses_reg)
            poses_cls_list.append(poses_cls)
            aux_list.append(aux)
            traj_points = poses_reg[..., :2].clone().detach()
        return poses_reg_list, poses_cls_list, aux_list


class MoEADPlanner(nn.Module):
    """MoEAD inference planner: frozen ResNet-34 TransFuser trunk + 2-layer Hetero-MoE Diffusion Decoder."""

    def __init__(
        self,
        official_checkpoint: str | None,
        backbone_path: str,
        anchors_path: str,
        expert_ffn_dim: int = 512,
        top_k: int = 2,
        router_noise_std: float = 0.0,
        detach_cls: bool = True,
        homogeneous_ffn: bool = False,
        verify_official_sha256: bool = True,
    ):
        super().__init__()
        config = TransfuserConfig(bkb_path=str(backbone_path), plan_anchor_path=str(anchors_path))
        self.model = V2TransfuserModel(config)
        if official_checkpoint is not None:
            if verify_official_sha256 and file_sha256(official_checkpoint) != OFFICIAL_DIFFUSIONDRIVE_SHA256:
                raise ValueError(f"Official DiffusionDrive checkpoint SHA256 mismatch: {official_checkpoint}")
            payload = torch.load(official_checkpoint, map_location="cpu", weights_only=False)
            prefix = "agent._transfuser_model."
            state = {k[len(prefix):]: v for k, v in payload["state_dict"].items() if k.startswith(prefix)}
            self.model.load_state_dict(state, strict=True)

        orig_decoder_state = self.model._trajectory_head.diff_decoder.state_dict()
        moe_layer = HeterogeneousBehaviorMoEDecoderLayer(
            num_poses=config.trajectory_sampling.num_poses,
            d_model=config.tf_d_model,
            d_ffn=config.tf_d_ffn,
            config=config,
            expert_ffn_dim=expert_ffn_dim,
            top_k=top_k,
            router_noise_std=router_noise_std,
            detach_cls=detach_cls,
            homogeneous_ffn=homogeneous_ffn,
        )
        moe_decoder = HeterogeneousBehaviorMoEDecoder(moe_layer, num_layers=2)
        _, unexpected = moe_decoder.load_state_dict(orig_decoder_state, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected official decoder keys: {unexpected}")
        self.model._trajectory_head.diff_decoder = moe_decoder

        # Inference-only mode: keep all parameters frozen in eval()
        self.model.requires_grad_(False)
        self.model.eval()

    def load_decoder_checkpoint(self, checkpoint_path: str) -> dict:
        """Load trained MoEAD decoder weights with strict key verification."""
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.model._trajectory_head.diff_decoder.load_state_dict(payload["decoder_state_dict"], strict=True)
        self.eval().requires_grad_(False)
        return payload

    def train(self, mode: bool = True):
        super().train(False)
        self.model.eval()
        return self

    def extract_frozen_scene(self, features: dict[str, torch.Tensor], use_bf16: bool = False) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if (use_bf16 and features["camera_feature"].is_cuda)
                else torch.amp.autocast("cpu", enabled=False)
            )
            with ctx:
                m = self.model
                camera_feature = features["camera_feature"]
                lidar_feature = features["lidar_feature"]
                status_feature = features["status_feature"]
                batch_size = status_feature.shape[0]

                bev_feature_upscale, bev_feature, _ = m._backbone(camera_feature, lidar_feature)
                cross_bev_feature = bev_feature_upscale
                bev_spatial_shape = bev_feature_upscale.shape[2:]
                concat_cross_bev_shape = bev_feature.shape[2:]
                bev_feature = m._bev_downscale(bev_feature).flatten(-2, -1).permute(0, 2, 1)
                status_encoding = m._status_encoding(status_feature)

                keyval = torch.cat([bev_feature, status_encoding[:, None]], dim=1)
                keyval = keyval + m._keyval_embedding.weight[None, ...]

                concat_cross_bev = keyval[:, :-1].permute(0, 2, 1).contiguous().view(
                    batch_size, -1, concat_cross_bev_shape[0], concat_cross_bev_shape[1]
                )
                concat_cross_bev = F.interpolate(
                    concat_cross_bev, size=bev_spatial_shape, mode="bilinear", align_corners=False
                )
                cross_bev_feature = torch.cat([concat_cross_bev, cross_bev_feature], dim=1)
                cross_bev_feature = m.bev_proj(cross_bev_feature.flatten(-2, -1).permute(0, 2, 1))
                cross_bev_feature = cross_bev_feature.permute(0, 2, 1).contiguous().view(
                    batch_size, -1, bev_spatial_shape[0], bev_spatial_shape[1]
                )
                query = m._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
                query_out = m._tf_decoder(query, keyval)
                bev_semantic_map = m._bev_semantic_head(bev_feature_upscale)
                trajectory_query, agents_query = query_out.split(m._query_splits, dim=1)

        return {
            "ego_query": trajectory_query.float(),
            "agents_query": agents_query.float(),
            "cross_bev_feature": cross_bev_feature.float(),
            "bev_spatial_shape": bev_spatial_shape,
            "status_encoding": status_encoding[:, None].float(),
            "ranker_bev": keyval[:, :64].float(),
            "ranker_agents": agents_query.float(),
            "status_feature": status_feature.float(),
            "bev_semantic_map": bev_semantic_map.float(),
        }

    def forward_ddim_rollout(
        self,
        scene: dict[str, torch.Tensor],
        noise: torch.Tensor | None = None,
        return_multi_behavior: bool = True,
    ) -> dict[str, torch.Tensor]:
        """2-step truncated DDIM rollout (t_init=8, denoising steps k=10 -> 0)."""
        head = self.model._trajectory_head
        ego_query = scene["ego_query"]
        bs = ego_query.shape[0]
        device = ego_query.device

        step_num = 2
        head.diffusion_scheduler.set_timesteps(1000, device)
        step_ratio = 20 / step_num
        roll_timesteps = torch.from_numpy(
            (np.arange(0, step_num) * step_ratio).round()[::-1].copy().astype(np.int64)
        ).to(device)

        plan_anchor = head.plan_anchor.unsqueeze(0).repeat(bs, 1, 1, 1)
        img = head.norm_odo(plan_anchor)
        if noise is None:
            noise = torch.randn(img.shape, device=device)
        trunc_timesteps = torch.ones((bs,), device=device, dtype=torch.long) * 8
        img = head.diffusion_scheduler.add_noise(original_samples=img, noise=noise, timesteps=trunc_timesteps)
        ego_fut_mode = img.shape[1]

        poses_reg_list, poses_cls_list, aux_list = None, None, None
        for step_idx, k in enumerate(roll_timesteps):
            is_last = step_idx == len(roll_timesteps) - 1
            x_boxes = torch.clamp(img, min=-1, max=1)
            noisy_traj_points = head.denorm_odo(x_boxes)
            traj_pos_embed = gen_sineembed_for_position(noisy_traj_points, hidden_dim=64).flatten(-2)
            traj_feature = head.plan_anchor_encoder(traj_pos_embed).view(bs, ego_fut_mode, -1)
            timesteps = k.expand(bs)
            time_embed = head.time_mlp(timesteps).view(bs, 1, -1)
            poses_reg_list, poses_cls_list, aux_list = head.diff_decoder(
                traj_feature,
                noisy_traj_points,
                scene["cross_bev_feature"],
                scene["bev_spatial_shape"],
                scene["agents_query"],
                ego_query,
                time_embed,
                scene["status_encoding"],
                None,
                return_multi_behavior=(return_multi_behavior and is_last),
            )
            if not is_last:
                x_start = head.norm_odo(poses_reg_list[-1][..., :2])
                img = head.diffusion_scheduler.step(model_output=x_start, timestep=k, sample=img).prev_sample

        final_reg = poses_reg_list[-1]  # (B, 20, 8, 3)
        final_cls = poses_cls_list[-1]  # (B, 20)
        mode_idx = final_cls.argmax(dim=-1)
        top1_traj = final_reg[torch.arange(bs, device=device), mode_idx]
        result = {
            "poses_reg": final_reg,
            "poses_cls": final_cls,
            "trajectory": top1_traj,
            "aux_list": aux_list,
        }
        if return_multi_behavior:
            prog_reg = aux_list[-1]["prog_reg"]
            turn_reg = aux_list[-1]["turn_reg"]
            inter_reg = aux_list[-1]["inter_reg"]
            lc_reg = aux_list[-1]["lc_reg"]
            shared_reg = aux_list[-1]["shared_reg"]
            result["prog_reg"] = prog_reg
            result["turn_reg"] = turn_reg
            result["inter_reg"] = inter_reg
            result["lc_reg"] = lc_reg
            result["shared_reg"] = shared_reg
            # Candidate pool slices:
            # - candidates_80:  [Fused, Progress, Turn, Yield]
            # - candidates_100: [Fused, Progress, Turn, Yield, Shared]  (legacy 5-branch, w/o Lane Change)
            # - candidates_safebank_100: [Fused, Turn, Yield, Shared, LaneChange]  (risk-gated pool, w/o standalone Progress)
            # - candidates_120: [Fused, Progress, Turn, Yield, Shared, LaneChange] (all 6 branches)
            result["candidates_80"] = torch.cat([final_reg, prog_reg, turn_reg, inter_reg], dim=1)
            result["candidates_100"] = torch.cat([final_reg, prog_reg, turn_reg, inter_reg, shared_reg], dim=1)
            result["candidates_safebank_100"] = torch.cat([final_reg, turn_reg, inter_reg, shared_reg, lc_reg], dim=1)
            result["candidates_120"] = torch.cat([final_reg, prog_reg, turn_reg, inter_reg, shared_reg, lc_reg], dim=1)
        return result
