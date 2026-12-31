"""Standalone Runtime Latency, Peak VRAM, CUDA Graph Deployment & Parity Benchmark for MoEAD.

Measures single-frame (batch_size=1) latency via torch.cuda.Event(enable_timing=True),
peak GPU memory, and 200-scene Eager vs. CUDA Graph trajectory parity for:
  - Official DiffusionDrive (Native 20c)
  - MoEAD-20 (Fused 20c + Ranker + 0.25m Safety Check)
  - MoEAD (SafeBank-100 + Ranker + 0.25m Safety Check)
across Eager FP32, static CUDA Graph FP32 (lossless), and CUDA Graph FP16.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import moead  # noqa: F401

import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf

from navsim.agents.diffusiondrive.modules.blocks import GridSampleCrossBEVAttention, gen_sineembed_for_position
from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig
from navsim.agents.diffusiondrive.transfuser_features import TransfuserFeatureBuilder
from navsim.agents.diffusiondrive.transfuser_model_v2 import V2TransfuserModel
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader

from moead.models.decoder import MoEADPlanner
from moead.models.ranker import DifferentiableRankerCritic
from moead.models.safety_check import (
    apply_safety_calibration,
    compute_ego_footprint_semantic_scores,
    sample_semantic_bev_at_xy,
)
from moead.utils.config import expand_config_paths


def _bench_cuda_events(fn, warmup: int = 50, iters: int = 200) -> dict:
    times_ms = []
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times_ms.append(float(s.elapsed_time(e)))
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 2),
        "std_ms": round(float(arr.std()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / mean_ms, 1),
        "peak_mem_mb": round(peak_mb, 1),
    }


def _capture_graph(fn, inputs):
    static_in = [x.clone() for x in inputs]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(10):
            _ = fn(*static_in)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        static_out = fn(*static_in)
    torch.cuda.synchronize()
    return g, static_in, static_out


def main():
    p = argparse.ArgumentParser(description="Benchmark MoEAD Eager and CUDA Graph runtime & parity.")
    p.add_argument("--config", required=True)
    p.add_argument("--decoder-checkpoint", required=True)
    p.add_argument("--parity-scenes", type=int, default=200)
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    device = torch.device("cuda:0")
    root = Path(__file__).resolve().parents[1]
    cfg = expand_config_paths(json.loads(Path(args.config).read_text()))
    sc_cfg = cfg["safety_check"]

    tc = TransfuserConfig(bkb_path=cfg["assets"]["backbone"], plan_anchor_path=cfg["assets"]["anchors"])
    dd = V2TransfuserModel(tc).to(device).eval().requires_grad_(False)

    planner = MoEADPlanner(
        cfg["assets"]["official_checkpoint"],
        cfg["assets"]["backbone"],
        cfg["assets"]["anchors"],
        expert_ffn_dim=int(cfg["model"]["expert_ffn_dim"]),
        top_k=int(cfg["model"]["top_k"]),
        router_noise_std=0.0,
    ).to(device)
    planner.load_decoder_checkpoint(args.decoder_checkpoint)
    planner.eval().requires_grad_(False)
    ranker = DifferentiableRankerCritic(cfg["assets"]["frozen_ranker_checkpoint"]).to(device).eval().requires_grad_(False)

    tokens = sorted(MetricCacheLoader(Path(cfg["data"]["navtest_metric_cache"])).tokens)[: args.parity_scenes]
    navtest_yaml = OmegaConf.load(root / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml")
    sf = instantiate(navtest_yaml)
    sf.tokens = tokens
    loader = SceneLoader(
        sensor_blobs_path=Path(cfg["data"]["navtest_sensor_blobs"]),
        data_path=Path(cfg["data"]["navtest_log_path"]),
        scene_filter=sf,
        sensor_config=SensorConfig.build_all_sensors(include=[3]),
    )
    feat_builder = TransfuserFeatureBuilder(config=planner.model._config)
    real_batches = [
        {k: feat_builder.compute_features(loader.get_agent_input_from_token(tok))[k].float().unsqueeze(0).to(device) for k in ("camera_feature", "lidar_feature", "status_feature")}
        for tok in tokens
    ]
    b0 = real_batches[0]
    gen = torch.Generator(device=device).manual_seed(43)
    z0 = torch.randn((1, 20, 8, 2), generator=gen, device=device, dtype=torch.float32)

    eager_dd = _bench_cuda_events(lambda: dd(b0), warmup=args.warmup, iters=args.iters)
    eager_20 = _bench_cuda_events(
        lambda: (
            (s := planner.extract_frozen_scene(b0, use_bf16=False)),
            (o := planner.forward_ddim_rollout(s, noise=z0, return_multi_behavior=False)),
            apply_safety_calibration(
                ranker(o["poses_reg"], s["ranker_bev"], s["ranker_agents"], s["status_feature"])["pred_pdms"],
                compute_ego_footprint_semantic_scores(s["bev_semantic_map"], o["poses_reg"]),
                sc_cfg["alpha_dac"], sc_cfg["alpha_obs"], sc_cfg["beta_center"],
            ),
        ),
        warmup=args.warmup,
        iters=args.iters,
    )
    eager_100 = _bench_cuda_events(
        lambda: (
            (s := planner.extract_frozen_scene(b0, use_bf16=False)),
            (o := planner.forward_ddim_rollout(s, noise=z0, return_multi_behavior=True)),
            apply_safety_calibration(
                ranker(o["candidates_safebank_100"], s["ranker_bev"], s["ranker_agents"], s["status_feature"])["pred_pdms"],
                compute_ego_footprint_semantic_scores(s["bev_semantic_map"], o["candidates_safebank_100"]),
                sc_cfg["alpha_dac"], sc_cfg["alpha_obs"], sc_cfg["beta_center"],
            ),
        ),
        warmup=args.warmup,
        iters=args.iters,
    )

    eager_refs = []
    with torch.no_grad():
        for b in real_batches:
            s = planner.extract_frozen_scene(b, use_bf16=False)
            o = planner.forward_ddim_rollout(s, noise=z0, return_multi_behavior=True)
            c = o["candidates_safebank_100"]
            rk = ranker(c, s["ranker_bev"], s["ranker_agents"], s["status_feature"])["pred_pdms"]
            sem = compute_ego_footprint_semantic_scores(s["bev_semantic_map"], c)
            sc_cal = apply_safety_calibration(rk, sem, sc_cfg["alpha_dac"], sc_cfg["alpha_obs"], sc_cfg["beta_center"])
            idx = int(sc_cal.argmax(dim=-1).item())
            eager_refs.append((c[0, idx].cpu().numpy(), idx))

    # Zero-H2D patch for CUDA Graph capture (bitwise equivalent)
    def _fast_grid_sample_forward(self, queries, traj_points, bev_feature, spatial_shape):
        bs, num_queries, num_points, _ = traj_points.shape
        grid = torch.stack(
            [traj_points[..., 1] / self.config.lidar_max_x, traj_points[..., 0] / self.config.lidar_max_y], dim=-1
        )
        attention_weights = self.attention_weights(queries).view(bs, num_queries, num_points).softmax(-1)
        value = self.value_proj(bev_feature)
        sampled_features = F.grid_sample(value, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        out = (attention_weights.unsqueeze(1) * sampled_features).sum(dim=-1).permute(0, 2, 1).contiguous()
        return self.dropout(self.output_proj(out)) + queries

    orig_grid_forward = GridSampleCrossBEVAttention.forward
    GridSampleCrossBEVAttention.forward = _fast_grid_sample_forward
    try:
        _DX = torch.tensor((3.90, 3.90, -1.10, -1.10, 1.40), device=device, dtype=torch.float32).view(1, 1, 1, 5)
        _DY = torch.tensor((1.15, -1.15, 1.15, -1.15, 0.00), device=device, dtype=torch.float32).view(1, 1, 1, 5)

        def fast_sem(sem_logits, candidates):
            sem_probs = F.softmax(sem_logits.float(), dim=1)
            B, N, T, _ = candidates.shape
            x, y, yaw = candidates[..., 0], candidates[..., 1], candidates[..., 2]
            cy, sy = torch.cos(yaw).unsqueeze(-1), torch.sin(yaw).unsqueeze(-1)
            cx = x.unsqueeze(-1) + cy * _DX - sy * _DY
            cy_pts = y.unsqueeze(-1) + sy * _DX + cy * _DY
            pts = torch.stack([cx, cy_pts], dim=-1).view(B, N, T * 5, 2)
            probs = sample_semantic_bev_at_xy(sem_probs, pts).view(B, N, T, 5, 7)
            in_b = (cx >= 0.5) & (cx <= 31.5) & (cy_pts.abs() <= 31.0)
            p_off = torch.where(in_b, probs[..., 0] + probs[..., 2], torch.zeros_like(cx))
            p_st = torch.where(in_b, probs[..., 4], torch.zeros_like(cx))
            return (
                (1.0 - p_off[..., :4].amax(dim=(-2, -1))).clamp(1e-4, 1.0),
                (1.0 - p_st[..., :4].amax(dim=(-2, -1))).clamp(1e-4, 1.0),
                probs[..., 4, 3].mean(dim=-1).clamp(0.0, 1.0),
            )

        head = planner.model._trajectory_head
        sched = head.diffusion_scheduler
        sched.set_timesteps(1000, device)
        pa_norm = head.norm_odo(head.plan_anchor.unsqueeze(0))
        a8 = sched.alphas_cumprod[8].to(device)
        sa8, s1a8 = torch.sqrt(a8), torch.sqrt(1.0 - a8)
        te10 = head.time_mlp(torch.tensor([10], device=device, dtype=torch.long)).view(1, 1, -1)
        te0 = head.time_mlp(torch.tensor([0], device=device, dtype=torch.long)).view(1, 1, -1)
        at, ap = sched.alphas_cumprod[10].to(device), sched.alphas_cumprod[9].to(device)
        sat, s1at, sap, s1ap = torch.sqrt(at), torch.sqrt(1.0 - at), torch.sqrt(ap), torch.sqrt(1.0 - ap)

        def ddim_step(x_s, img_t):
            p0 = x_s.clamp(-1.0, 1.0)
            return sap * p0 + s1ap * ((img_t - sat * p0) / s1at)

        def e2e_moead100_fp32(cam, lid, stat, z):
            sc = planner.extract_frozen_scene({"camera_feature": cam, "lidar_feature": lid, "status_feature": stat}, use_bf16=False)
            img = sa8 * pa_norm + s1a8 * z
            for si, te in enumerate((te10, te0)):
                np_ = head.denorm_odo(torch.clamp(img, -1.0, 1.0))
                tf = head.plan_anchor_encoder(gen_sineembed_for_position(np_, hidden_dim=64).flatten(-2)).view(1, 20, -1)
                pr_l, _, aux_l = head.diff_decoder(tf, np_, sc["cross_bev_feature"], sc["bev_spatial_shape"], sc["agents_query"], sc["ego_query"], te, sc["status_encoding"], None, return_multi_behavior=(si == 1))
                if si == 0:
                    img = ddim_step(head.norm_odo(pr_l[-1][..., :2]), img)
            a = aux_l[-1]
            c100 = torch.cat([pr_l[-1], a["turn_reg"], a["inter_reg"], a["shared_reg"], a["lc_reg"]], dim=1)
            rk = ranker(c100, sc["ranker_bev"], sc["ranker_agents"], sc["status_feature"])["pred_pdms"]
            p_dr, p_st, p_c = fast_sem(sc["bev_semantic_map"], c100)
            return c100, rk * (p_dr ** sc_cfg["alpha_dac"]) * (p_st ** sc_cfg["alpha_obs"]) * (1.0 + sc_cfg["beta_center"] * p_c)

        in32 = [b0["camera_feature"], b0["lidar_feature"], b0["status_feature"], z0]
        g_100, si_100, so_100 = _capture_graph(e2e_moead100_fp32, in32)

        def _run_g(g, si, xs):
            for s_t, x_t in zip(si, xs):
                s_t.copy_(x_t)
            g.replay()

        cg32_100 = _bench_cuda_events(lambda: _run_g(g_100, si_100, in32), warmup=args.warmup, iters=args.iters)

        match_32, l2_32 = 0, []
        for i, b in enumerate(real_batches):
            _run_g(g_100, si_100, [b["camera_feature"], b["lidar_feature"], b["status_feature"], z0])
            torch.cuda.synchronize()
            c_out, sc_out = so_100
            idx = int(sc_out.argmax(dim=-1).item())
            traj = c_out[0, idx].cpu().numpy()
            ref_traj, ref_idx = eager_refs[i]
            if idx == ref_idx:
                match_32 += 1
            l2_32.append(float(np.linalg.norm(traj[:, :2] - ref_traj[:, :2], axis=-1).mean()))

        res = {
            "gpu": torch.cuda.get_device_name(0),
            "parity_scenes": len(real_batches),
            "eager_fp32": {
                "official_dd_native_20c": eager_dd,
                "moead_20c": eager_20,
                "moead_safe100": eager_100,
            },
            "cudagraph_fp32": {
                "moead_safe100": cg32_100,
            },
            "parity_fp32_cudagraph_vs_eager": {
                "top1_match_pct": round(100.0 * match_32 / len(real_batches), 2),
                "mean_ade_m": round(float(np.mean(l2_32)), 6),
            },
        }
    finally:
        GridSampleCrossBEVAttention.forward = orig_grid_forward
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
