"""Main 3-Seed NAVSIM navtest Inference & Evaluation Script for MoEAD.

Reproduces Table 1, Table 2, and Appendix Table 8 across all 12,146 navtest scenes
and 3 independent diffusion noise seeds (42, 43, 44) using the validation-calibrated
0.25m semantic BEV safety check parameters from configs/moead_r34.json:
  - MoEAD-20 (Fused 20c + Frozen Ranker, w/ and w/o 0.25m Safety Check)
  - MoEAD-120 (Full 6-branch 120c + Frozen Ranker, w/ and w/o 0.25m Safety Check)
  - MoEAD SafeBank-100 (Risk-gated 100c + Frozen Ranker, w/ and w/o 0.25m Safety Check)
  - MoEAD Guarded-120 (Soft-gated 120c + Frozen Ranker + 0.25m Safety Check)

Usage:
  python scripts/eval_navtest_3seed.py \
      --config configs/moead_r34.json \
      --decoder-checkpoint ${MOEAD_ASSETS_DIR}/checkpoints/moead_best.pt \
      --output outputs/eval_navtest_3seed.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import importlib
import io
import json
import lzma
import multiprocessing as mp
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import moead  # noqa: F401 - ensures huggingface_hub compatibility shim

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from navsim.agents.diffusiondrive.transfuser_features import TransfuserFeatureBuilder
from navsim.common.dataclasses import SensorConfig, Trajectory
from navsim.common.dataloader import MetricCacheLoader, SceneLoader
from navsim.evaluate.pdm_score import pdm_score

from moead.data.metric_cache import MetricUnpickler
from moead.models.decoder import MoEADPlanner
from moead.models.ranker import DifferentiableRankerCritic
from moead.models.safety_check import apply_safety_calibration, compute_ego_footprint_semantic_scores
from moead.utils.config import expand_config_paths


def build_planner_from_checkpoint(cfg: dict, payload: dict, device: torch.device) -> MoEADPlanner:
    """Instantiate MoEADPlanner (or Hom-MoE ablation) and strictly load decoder_state_dict."""
    planner = MoEADPlanner(
        official_checkpoint=cfg["assets"]["official_checkpoint"],
        backbone_path=cfg["assets"]["backbone"],
        anchors_path=cfg["assets"]["anchors"],
        expert_ffn_dim=int(cfg["model"]["expert_ffn_dim"]),
        top_k=int(cfg["model"]["top_k"]),
        router_noise_std=0.0,
        detach_cls=bool(cfg["model"].get("detach_cls", True)),
        homogeneous_ffn=bool(payload.get("homogeneous_ffn", False)),
    ).to(device)
    planner.model._trajectory_head.diff_decoder.load_state_dict(payload["decoder_state_dict"], strict=True)
    planner.eval().requires_grad_(False)
    return planner


def _init_scorer(metric_cache_path: str, root_path: str):
    global _CACHE_PATHS, _SIMULATOR, _SCORER
    for cur, leg in [
        ("numpy._core", "numpy.core"),
        ("numpy._core.multiarray", "numpy.core.multiarray"),
        ("numpy._core.numeric", "numpy.core.numeric"),
    ]:
        sys.modules.setdefault(cur, importlib.import_module(leg))
    torch.set_num_threads(1)
    raw_paths = MetricCacheLoader(Path(metric_cache_path)).metric_cache_paths
    base = Path(metric_cache_path)
    _CACHE_PATHS = {
        tok: (rp if Path(rp).exists() else base / Path(*Path(rp).parts[-4:]))
        for tok, rp in raw_paths.items()
    }
    scoring_cfg = OmegaConf.load(
        Path(root_path) / "navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml"
    )
    _SIMULATOR = instantiate(scoring_cfg.simulator)
    _SCORER = instantiate(scoring_cfg.scorer)


def _score_selected(item: tuple[str, dict[str, np.ndarray]]) -> dict:
    token, trajs = item
    compressed = Path(_CACHE_PATHS[token]).read_bytes()
    cache = MetricUnpickler(io.BytesIO(lzma.decompress(compressed))).load()
    memo = {}
    out = {"token": token}
    for name, t in trajs.items():
        key = np.ascontiguousarray(t, dtype=np.float32).tobytes()
        if key not in memo:
            memo[key] = asdict(pdm_score(cache, Trajectory(t), _SIMULATOR.proposal_sampling, _SIMULATOR, _SCORER))
        out[name] = memo[key]
    return out


def _worker(gpu_id, tokens, cfg, decoder_ckpt, out_shard, scoring_workers, seeds, cal):
    root = Path(__file__).resolve().parents[1]
    torch.cuda.set_device(gpu_id)
    device = torch.device("cuda", gpu_id)
    torch.set_num_threads(1)

    payload = torch.load(decoder_ckpt, map_location="cpu", weights_only=False)
    planner = build_planner_from_checkpoint(cfg, payload, device)
    ranker = DifferentiableRankerCritic(cfg["assets"]["frozen_ranker_checkpoint"]).to(device).eval().requires_grad_(False)

    navtest_yaml = OmegaConf.load(root / "navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml")
    scene_filter = instantiate(navtest_yaml)
    scene_filter.tokens = tokens
    loader = SceneLoader(
        sensor_blobs_path=Path(cfg["data"]["navtest_sensor_blobs"]),
        data_path=Path(cfg["data"]["navtest_log_path"]),
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_all_sensors(include=[3]),
    )
    feat_builder = TransfuserFeatureBuilder(config=planner.model._config)

    cols_20 = list(range(0, 20))
    cols_120 = list(range(0, 120))
    cols_safe100 = list(range(0, 20)) + list(range(40, 120))

    def pick(mat, cols):
        loc = mat[:, cols].argmax(dim=-1).cpu().numpy()
        return [cols[int(j)] for j in loc]

    results = []
    t0 = time.time()
    with ProcessPoolExecutor(
        max_workers=scoring_workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_scorer,
        initargs=(cfg["data"]["navtest_metric_cache"], str(root)),
    ) as pool:
        for start in range(0, len(tokens), 16):
            batch_tokens = tokens[start : start + 16]
            feats_list = [feat_builder.compute_features(loader.get_agent_input_from_token(tok)) for tok in batch_tokens]
            features = {
                k: torch.stack([f[k].float() for f in feats_list], dim=0).to(device, non_blocking=True)
                for k in ("camera_feature", "lidar_feature", "status_feature")
            }
            bs = len(batch_tokens)
            per_tok_trajs = [{} for _ in range(bs)]

            with torch.no_grad():
                scene = planner.extract_frozen_scene(features, use_bf16=False)
                for seed in seeds:
                    gen = torch.Generator(device=device).manual_seed(seed * 100000 + gpu_id * 10000 + start)
                    noise = torch.randn((bs, 20, 8, 2), generator=gen, device=device, dtype=torch.float32)
                    out = planner.forward_ddim_rollout(scene, noise=noise, return_multi_behavior=True)
                    c120 = out["candidates_120"]
                    rk_sc = ranker(c120, scene["ranker_bev"], scene["ranker_agents"], scene["status_feature"])["pred_pdms"]
                    sem = compute_ego_footprint_semantic_scores(scene["bev_semantic_map"], c120)

                    s_r20 = apply_safety_calibration(rk_sc, sem, **{k: cal["ranker_20"][k] for k in ("alpha_dac", "alpha_obs", "beta_center", "prog_mult")})
                    s_f120 = apply_safety_calibration(rk_sc, sem, **{k: cal["full_120"][k] for k in ("alpha_dac", "alpha_obs", "beta_center", "prog_mult")})
                    s_g120 = apply_safety_calibration(rk_sc, sem, **{k: cal["guarded_120"][k] for k in ("alpha_dac", "alpha_obs", "beta_center", "prog_mult")})
                    s_s100 = apply_safety_calibration(rk_sc, sem, **{k: cal["safebank_100"][k] for k in ("alpha_dac", "alpha_obs", "beta_center", "prog_mult")})

                    c120_np = c120.cpu().numpy()
                    picks = {
                        "ranker_20_base": pick(rk_sc, cols_20),
                        "ranker_20_valcal": pick(s_r20, cols_20),
                        "full_120_base": pick(rk_sc, cols_120),
                        "full_120_valcal": pick(s_f120, cols_120),
                        "guarded_120_valcal": pick(s_g120, cols_120),
                        "safebank_100_base": pick(rk_sc, cols_safe100),
                        "safebank_100_valcal": pick(s_s100, cols_safe100),
                    }
                    for i in range(bs):
                        for m_name, idxs in picks.items():
                            per_tok_trajs[i][f"{m_name}_s{seed}"] = c120_np[i, idxs[i]]

            results.extend(list(pool.map(_score_selected, [(tok, per_tok_trajs[i]) for i, tok in enumerate(batch_tokens)])))
            if gpu_id == 0 and ((start // 16) % 30 == 0 or start + 16 >= len(tokens)):
                print(f"[GPU0] {min(start + 16, len(tokens))}/{len(tokens)} scenes in {time.time() - t0:.1f}s", flush=True)

    Path(out_shard).write_text(json.dumps({"results": results}))


def main():
    p = argparse.ArgumentParser(description="Evaluate MoEAD across 3 seeds on full 12,146 NAVSIM navtest.")
    p.add_argument("--config", required=True)
    p.add_argument("--decoder-checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--scoring-workers-per-gpu", type=int, default=4)
    p.add_argument("--alpha-dac", type=float, default=None, help="Override config safety_check.alpha_dac")
    p.add_argument("--alpha-obs", type=float, default=None, help="Override config safety_check.alpha_obs")
    p.add_argument("--beta-center", type=float, default=None, help="Override config safety_check.beta_center")
    p.add_argument("--prog-mult", type=float, default=None, help="Override config safety_check.prog_mult_guarded120")
    args = p.parse_args()

    cfg = expand_config_paths(json.loads(Path(args.config).read_text()))
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    sc = cfg["safety_check"]
    alpha_dac = sc["alpha_dac"] if args.alpha_dac is None else args.alpha_dac
    alpha_obs = sc["alpha_obs"] if args.alpha_obs is None else args.alpha_obs
    beta_center = sc["beta_center"] if args.beta_center is None else args.beta_center
    prog_mult = sc["prog_mult_guarded120"] if args.prog_mult is None else args.prog_mult

    base_c = {"alpha_dac": alpha_dac, "alpha_obs": alpha_obs, "beta_center": beta_center, "prog_mult": 1.0}
    cal = {
        "ranker_20": base_c,
        "full_120": {"alpha_dac": alpha_dac, "alpha_obs": 0.0, "beta_center": beta_center, "prog_mult": 1.0},
        "guarded_120": {**base_c, "prog_mult": prog_mult},
        "safebank_100": base_c,
    }

    all_tokens = sorted(MetricCacheLoader(Path(cfg["data"]["navtest_metric_cache"])).tokens)
    n_gpus = max(torch.cuda.device_count(), 1)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path.parent / (out_path.stem + "_shards")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")
    procs, shard_files = [], []
    for g in range(n_gpus):
        sub = all_tokens[g::n_gpus]
        sf = str(tmp_dir / f"shard_{g}.json")
        shard_files.append(sf)
        proc = ctx.Process(target=_worker, args=(g, sub, cfg, args.decoder_checkpoint, sf, args.scoring_workers_per_gpu, seeds, cal))
        proc.start()
        procs.append(proc)
    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Worker failed with code {proc.exitcode}")

    all_records = []
    for sf in shard_files:
        all_records.extend(json.loads(Path(sf).read_text())["results"])

    keys = [k for k in all_records[0].keys() if k != "token"]
    per_seed = {
        k: {mk: float(np.mean([r[k][mk] for r in all_records]) * 100.0) for mk in all_records[0][k].keys()}
        for k in keys
    }
    methods = [
        "ranker_20_base", "ranker_20_valcal",
        "full_120_base", "full_120_valcal",
        "guarded_120_valcal",
        "safebank_100_base", "safebank_100_valcal",
    ]
    agg = {
        m: {
            mk: {
                "mean": round(float(np.mean([per_seed[f"{m}_s{s}"][mk] for s in seeds])), 4),
                "std": round(float(np.std([per_seed[f"{m}_s{s}"][mk] for s in seeds])), 4),
            }
            for mk in per_seed[f"{m}_s{seeds[0]}"].keys()
        }
        for m in methods
    }

    summary = {
        "decoder_checkpoint": args.decoder_checkpoint,
        "scenes": len(all_records),
        "seeds": seeds,
        "safety_calibration": cal,
        "aggregate_mean_std": agg,
        "per_seed": per_seed,
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(agg, indent=2), flush=True)


if __name__ == "__main__":
    main()
