"""Controlled Local Baselines on Full 12,146 NAVSIM navtest:
  1. Official DiffusionDrive native_argmax (20 modes)
  2. Official DiffusionDrive (20 modes) + Frozen 435K Ranker
  3. Official DiffusionDrive (5-draw, 100 modes) + Frozen 435K Ranker
  4. Official DiffusionDrive (6-draw, 120 modes) + Frozen 435K Ranker
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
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

from moead.models.decoder import MoEADPlanner
from moead.models.ranker import DifferentiableRankerCritic
from moead.utils.config import expand_config_paths
from scripts.eval_navtest_3seed import _init_scorer, _score_selected


def _worker(gpu_id: int, tokens: list[str], cfg: dict, out_shard: str, scoring_workers: int):
    root = Path(__file__).resolve().parents[1]
    torch.cuda.set_device(gpu_id)
    device = torch.device("cuda", gpu_id)
    torch.set_num_threads(1)

    # Zero-initialized experts guarantee Epoch-0 functional equivalence with official DiffusionDrive
    planner = MoEADPlanner(
        official_checkpoint=cfg["assets"]["official_checkpoint"],
        backbone_path=cfg["assets"]["backbone"],
        anchors_path=cfg["assets"]["anchors"],
        expert_ffn_dim=int(cfg["model"]["expert_ffn_dim"]),
        top_k=int(cfg["model"]["top_k"]),
        router_noise_std=0.0,
    ).to(device).eval().requires_grad_(False)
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
            with torch.no_grad():
                scene = planner.extract_frozen_scene(features, use_bf16=False)
                draws = []
                cls0 = None
                for d_idx in range(6):
                    gen = torch.Generator(device=device).manual_seed(d_idx * 10007 + start)
                    noise = torch.randn((bs, 20, 8, 2), generator=gen, device=device, dtype=torch.float32)
                    out = planner.forward_ddim_rollout(scene, noise=noise, return_multi_behavior=False)
                    draws.append(out["poses_reg"])
                    if d_idx == 0:
                        cls0 = out["poses_cls"]
                c120 = torch.cat(draws, dim=1)
                rk_sc = ranker(c120, scene["ranker_bev"], scene["ranker_agents"], scene["status_feature"])["pred_pdms"]

                idx_native = cls0.argmax(dim=-1).cpu().numpy()
                idx_r20 = rk_sc[:, :20].argmax(dim=-1).cpu().numpy()
                idx_r100 = rk_sc[:, :100].argmax(dim=-1).cpu().numpy()
                idx_r120 = rk_sc.argmax(dim=-1).cpu().numpy()
                c120_np = c120.cpu().numpy()

            jobs = [
                (
                    tok,
                    {
                        "official_native_20": c120_np[i, int(idx_native[i])],
                        "official_ranker_20": c120_np[i, int(idx_r20[i])],
                        "official_ranker_100_5draws": c120_np[i, int(idx_r100[i])],
                        "official_ranker_120_6draws": c120_np[i, int(idx_r120[i])],
                    },
                )
                for i, tok in enumerate(batch_tokens)
            ]
            results.extend(list(pool.map(_score_selected, jobs)))
            if gpu_id == 0 and ((start // 16) % 30 == 0 or start + 16 >= len(tokens)):
                print(f"[GPU0] {min(start + 16, len(tokens))}/{len(tokens)} scenes in {time.time() - t0:.1f}s", flush=True)

    Path(out_shard).write_text(json.dumps({"results": results}))


def main():
    p = argparse.ArgumentParser(description="Evaluate controlled DiffusionDrive baselines on NAVTEST.")
    p.add_argument("--config", required=True)
    p.add_argument("--output", required=True)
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
        proc = ctx.Process(target=_worker, args=(g, all_tokens[g::n_gpus], cfg, sf, args.scoring_workers_per_gpu))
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
    summary = {
        "scenes": len(all_records),
        "metrics": {
            k: {mk: float(np.mean([r[k][mk] for r in all_records]) * 100.0) for mk in all_records[0][k].keys()}
            for k in keys
        },
    }
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
