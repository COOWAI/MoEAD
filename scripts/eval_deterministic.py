"""Deterministic Zero-Noise (z=0) & Antithetic 2-Draw Verification on Full 12,146 NAVSIM navtest."""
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

from moead.models.ranker import DifferentiableRankerCritic
from moead.models.safety_check import apply_safety_calibration, compute_ego_footprint_semantic_scores
from moead.utils.config import expand_config_paths
from scripts.eval_navtest_3seed import _init_scorer, _score_selected, build_planner_from_checkpoint


def _worker(gpu_id: int, tokens: list[str], cfg: dict, decoder_ckpt: str, out_shard: str, scoring_workers: int):
    root = Path(__file__).resolve().parents[1]
    torch.cuda.set_device(gpu_id)
    device = torch.device("cuda", gpu_id)
    torch.set_num_threads(1)

    payload = torch.load(decoder_ckpt, map_location="cpu", weights_only=False)
    planner = build_planner_from_checkpoint(cfg, payload, device)
    ranker = DifferentiableRankerCritic(cfg["assets"]["frozen_ranker_checkpoint"]).to(device).eval().requires_grad_(False)
    sc_cfg = cfg["safety_check"]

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
            with torch.no_grad():
                scene = planner.extract_frozen_scene(features, use_bf16=False)
                z0 = torch.zeros((bs, 20, 8, 2), device=device, dtype=torch.float32)
                out0 = planner.forward_ddim_rollout(scene, noise=z0, return_multi_behavior=True)
                c120_0 = out0["candidates_120"]
                rk0 = ranker(c120_0, scene["ranker_bev"], scene["ranker_agents"], scene["status_feature"])["pred_pdms"]
                sem0 = compute_ego_footprint_semantic_scores(scene["bev_semantic_map"], c120_0)
                s_s100_0 = apply_safety_calibration(
                    rk0, sem0, alpha_dac=sc_cfg["alpha_dac"], alpha_obs=sc_cfg["alpha_obs"], beta_center=sc_cfg["beta_center"]
                )
                s_f120_0 = apply_safety_calibration(
                    rk0, sem0, alpha_dac=sc_cfg["alpha_dac"], alpha_obs=0.0, beta_center=sc_cfg["beta_center"]
                )

                # Antithetic 2-draw (+z, -z)
                gen = torch.Generator(device=device).manual_seed(43 * 100000 + gpu_id * 10000 + start)
                zp = torch.randn((bs, 20, 8, 2), generator=gen, device=device, dtype=torch.float32)
                out_p = planner.forward_ddim_rollout(scene, noise=zp, return_multi_behavior=True)
                out_m = planner.forward_ddim_rollout(scene, noise=-zp, return_multi_behavior=True)
                c_anti = torch.cat([out_p["candidates_safebank_100"], out_m["candidates_safebank_100"]], dim=1)
                rk_anti = ranker(c_anti, scene["ranker_bev"], scene["ranker_agents"], scene["status_feature"])["pred_pdms"]
                sem_anti = compute_ego_footprint_semantic_scores(scene["bev_semantic_map"], c_anti)
                s_anti = apply_safety_calibration(
                    rk_anti, sem_anti, alpha_dac=sc_cfg["alpha_dac"], alpha_obs=sc_cfg["alpha_obs"], beta_center=sc_cfg["beta_center"]
                )

                c120_0_np = c120_0.cpu().numpy()
                c_anti_np = c_anti.cpu().numpy()
                native_np = out0["trajectory"].cpu().numpy()
                i_r20 = pick(s_s100_0, cols_20)
                i_f120 = pick(s_f120_0, cols_120)
                i_s100 = pick(s_s100_0, cols_safe100)
                i_anti = s_anti.argmax(dim=-1).cpu().numpy()

            jobs = [
                (
                    tok,
                    {
                        "z0_native_20": native_np[i],
                        "z0_ranker_20_valcal": c120_0_np[i, i_r20[i]],
                        "z0_full_120_valcal": c120_0_np[i, i_f120[i]],
                        "z0_safebank_100_valcal": c120_0_np[i, i_s100[i]],
                        "antithetic_2draw_200_valcal": c_anti_np[i, int(i_anti[i])],
                    },
                )
                for i, tok in enumerate(batch_tokens)
            ]
            results.extend(list(pool.map(_score_selected, jobs)))
            if gpu_id == 0 and ((start // 16) % 30 == 0 or start + 16 >= len(tokens)):
                print(f"[GPU0] {min(start + 16, len(tokens))}/{len(tokens)} scenes in {time.time() - t0:.1f}s", flush=True)

    Path(out_shard).write_text(json.dumps({"results": results}))


def main():
    p = argparse.ArgumentParser(description="Evaluate deterministic z=0 and antithetic 2-draw MoEAD on NAVTEST.")
    p.add_argument("--config", required=True)
    p.add_argument("--decoder-checkpoint", required=True)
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
        proc = ctx.Process(target=_worker, args=(g, all_tokens[g::n_gpus], cfg, args.decoder_checkpoint, sf, args.scoring_workers_per_gpu))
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
        "decoder_checkpoint": args.decoder_checkpoint,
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
