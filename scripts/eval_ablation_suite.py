"""Diagnostic Ablation Evaluator on Full 12,146 NAVSIM navtest:
  - Single-Expert Causal Isolation Matrix (forcing Ranker to pick only from 1 branch x 20 candidates)
  - Leave-One-Out (LOO) Branch Ablation (removing 1 branch at a time from full 120 candidates)
  - Native Argmax (20c w/o Ranker), 20c / 80c / 100c / 120c Ranker, and Router usage statistics.

Usage:
  python scripts/eval_ablation_suite.py \
      --config configs/moead_r34.json \
      --decoder-checkpoint outputs/moead_r34/checkpoint/moead_best.pt \
      --output outputs/eval_ablation_suite.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import moead  # noqa: F401

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from navsim.agents.diffusiondrive.transfuser_features import TransfuserFeatureBuilder
from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneLoader

from moead.models.ranker import DifferentiableRankerCritic
from moead.utils.config import expand_config_paths
from scripts.eval_navtest_3seed import _init_scorer, _score_selected, build_planner_from_checkpoint


def _worker(gpu_id: int, tokens: list[str], cfg: dict, decoder_ckpt: str, out_shard: str, scoring_workers: int, seed: int):
    root = Path(__file__).resolve().parents[1]
    torch.cuda.set_device(gpu_id)
    device = torch.device("cuda", gpu_id)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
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

    def pick(scores_mat, cols):
        loc = scores_mat[:, cols].argmax(dim=-1).cpu().numpy()
        return [cols[int(j)] for j in loc]

    results = []
    usage_sum = np.zeros(4, dtype=np.float64)
    branch_counts_120 = np.zeros(6, dtype=np.int64)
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
            with torch.no_grad():
                scene = planner.extract_frozen_scene(features, use_bf16=False)
                out = planner.forward_ddim_rollout(scene, noise=None, return_multi_behavior=True)
                c120 = out["candidates_120"]
                rk_sc = ranker(c120, scene["ranker_bev"], scene["ranker_agents"], scene["status_feature"])["pred_pdms"]
                probs = torch.stack([a["router_probs"].mean(dim=(0, 1)) for a in out["aux_list"]], dim=0).mean(dim=0)
                usage_sum += probs.cpu().numpy() * len(batch_tokens)

                idx_120 = pick(rk_sc, list(range(0, 120)))
                for j in idx_120:
                    branch_counts_120[j // 20] += 1

                picks = {
                    "ranker_20": pick(rk_sc, list(range(0, 20))),
                    "ranker_80": pick(rk_sc, list(range(0, 80))),
                    "ranker_100_wo_lc": pick(rk_sc, list(range(0, 100))),
                    "ranker_120": idx_120,
                    "loo_wo_progress": pick(rk_sc, list(range(0, 20)) + list(range(40, 120))),
                    "loo_wo_turn": pick(rk_sc, list(range(0, 40)) + list(range(60, 120))),
                    "loo_wo_yield": pick(rk_sc, list(range(0, 60)) + list(range(80, 120))),
                    "loo_wo_lane_change": pick(rk_sc, list(range(0, 100))),
                    "causal_shared_20": pick(rk_sc, list(range(80, 100))),
                    "causal_progress_20": pick(rk_sc, list(range(20, 40))),
                    "causal_turn_20": pick(rk_sc, list(range(40, 60))),
                    "causal_yield_20": pick(rk_sc, list(range(60, 80))),
                    "causal_lane_change_20": pick(rk_sc, list(range(100, 120))),
                }
                c120_np = c120.cpu().numpy()
                native_np = out["trajectory"].cpu().numpy()

            jobs = [
                (
                    tok,
                    {
                        "native_argmax": native_np[i],
                        **{name: c120_np[i, idxs[i]] for name, idxs in picks.items()},
                    },
                )
                for i, tok in enumerate(batch_tokens)
            ]
            results.extend(list(pool.map(_score_selected, jobs)))
            if gpu_id == 0 and ((start // 16) % 30 == 0 or start + 16 >= len(tokens)):
                print(f"[GPU0] {min(start + 16, len(tokens))}/{len(tokens)} scenes in {time.time() - t0:.1f}s", flush=True)

    Path(out_shard).write_text(
        json.dumps(
            {
                "results": results,
                "usage_sum": usage_sum.tolist(),
                "branch_counts_120": branch_counts_120.tolist(),
            }
        )
    )


def main():
    p = argparse.ArgumentParser(description="Run causal expert isolation & LOO branch ablation on NAVTEST.")
    p.add_argument("--config", required=True)
    p.add_argument("--decoder-checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scoring-workers-per-gpu", type=int, default=4)
    args = p.parse_args()

    cfg = expand_config_paths(json.loads(Path(args.config).read_text()))
    all_tokens = sorted(MetricCacheLoader(Path(cfg["data"]["navtest_metric_cache"])).tokens)
    n_gpus = max(torch.cuda.device_count(), 1)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path.parent / (out_path.stem + "_shards")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")
    procs, shard_files = [], []
    for g in range(n_gpus):
        sf = str(tmp_dir / f"shard_{g}.json")
        shard_files.append(sf)
        proc = ctx.Process(target=_worker, args=(g, all_tokens[g::n_gpus], cfg, args.decoder_checkpoint, sf, args.scoring_workers_per_gpu, args.seed))
        proc.start()
        procs.append(proc)
    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError(f"Worker failed with code {proc.exitcode}")

    all_records = []
    usage_sum = np.zeros(4, dtype=np.float64)
    branch_counts = np.zeros(6, dtype=np.int64)
    for sf in shard_files:
        d = json.loads(Path(sf).read_text())
        all_records.extend(d["results"])
        usage_sum += np.array(d["usage_sum"], dtype=np.float64)
        branch_counts += np.array(d["branch_counts_120"], dtype=np.int64)

    keys = [k for k in all_records[0].keys() if k != "token"]
    summary = {
        "decoder_checkpoint": args.decoder_checkpoint,
        "scenes": len(all_records),
        "router_usage_mean": (usage_sum / len(all_records)).tolist(),
        "branch_counts_120": branch_counts.tolist(),
        "metrics": {
            k: {mk: float(np.mean([r[k][mk] for r in all_records]) * 100.0) for mk in all_records[0][k].keys()}
            for k in keys
        },
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
