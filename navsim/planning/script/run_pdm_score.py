from typing import Any, Dict, List, Union, Tuple
from pathlib import Path
from dataclasses import asdict
from datetime import datetime
import traceback
import logging
import lzma
import pickle
import os
import uuid
import json

import numpy as np
import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
import pandas as pd

from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.utils.multithreading.worker_utils import worker_map, chunk_list
from nuplan.planning.utils.multithreading.worker_pool import Task

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataloader import SceneLoader, SceneFilter, MetricCacheLoader
from navsim.common.dataclasses import SensorConfig, Trajectory
from navsim.evaluate.pdm_score import pdm_score
from navsim.planning.script.builders.worker_pool_builder import build_worker
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.metric_caching.metric_cache import MetricCache
from navsim.common.safe_metric_cache import load_metric_cache

logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"


def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[Dict[str, Any]]:
    """
    Helper function to run PDMS evaluation in.
    :param args: input arguments
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]
    gpu_eval = os.environ.get("DD_EVAL_GPU") == "1"
    if gpu_eval:
        import random
        import numpy as np
        import torch
        seed = int(os.environ.get("DD_EVAL_SEED", "0"))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        logger.info("GPU evaluation worker seed=%s, CUDA_VISIBLE_DEVICES=%s, FP32", seed, os.environ.get("CUDA_VISIBLE_DEVICES"))

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert (
        simulator.proposal_sampling == scorer.proposal_sampling
    ), "Simulator and scorer proposal sampling has to be identical"
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()
    if gpu_eval:
        if not torch.cuda.is_available():
            raise RuntimeError("Ray GPU task has no CUDA device")
        agent.to(device=torch.device("cuda:0"), dtype=torch.float32)
        agent.eval()

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )

    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    if gpu_eval:
        tokens_to_evaluate.sort()
    pdm_results: List[Dict[str, Any]] = []
    for idx, (token) in enumerate(tokens_to_evaluate):
        logger.info(
            f"Processing scenario {idx + 1} / {len(tokens_to_evaluate)} in thread_id={thread_id}, node_id={node_id}"
        )
        score_row: Dict[str, Any] = {"token": token, "valid": True}
        try:
            metric_cache_path = metric_cache_loader.metric_cache_paths[token]
            metric_cache: MetricCache = load_metric_cache(metric_cache_path)

            agent_input = scene_loader.get_agent_input_from_token(token)
            if agent.requires_scene:
                scene = scene_loader.get_scene_from_token(token)
                trajectory = agent.compute_trajectory(agent_input, scene)
            else:
                trajectory = agent.compute_trajectory(agent_input)
            pdm_result = pdm_score(
                metric_cache=metric_cache,
                model_trajectory=trajectory,
                future_sampling=simulator.proposal_sampling,
                simulator=simulator,
                scorer=scorer,
            )
            score_row.update(asdict(pdm_result))
        except Exception as e:
            logger.warning(f"----------- Agent failed for token {token}:")
            traceback.print_exc()
            score_row["valid"] = False

        pdm_results.append(score_row)
    return pdm_results


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    :param cfg: omegaconf dictionary
    """

    build_logger(cfg)
    worker = build_worker(cfg)

    # Extract scenes based on scene-loader to know which tokens to distribute across workers
    # TODO: infer the tokens per log from metadata, to not have to load metric cache and scenes here
    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    num_missing_metric_cache_tokens = len(set(scene_loader.tokens) - set(metric_cache_loader.tokens))
    num_unused_metric_cache_tokens = len(set(metric_cache_loader.tokens) - set(scene_loader.tokens))
    if num_missing_metric_cache_tokens > 0:
        logger.warning(f"Missing metric cache for {num_missing_metric_cache_tokens} tokens. Skipping these tokens.")
    if num_unused_metric_cache_tokens > 0:
        logger.warning(f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens.")
    data_points = [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_list,
        }
        for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items()
    ]
    if os.environ.get("DD_EVAL_GPU") == "1" and os.environ.get("DD_ORACLE_LIMIT"):
        selected = set(sorted(set(scene_loader.tokens) & set(metric_cache_loader.tokens))[:int(os.environ["DD_ORACLE_LIMIT"])])
        for item in data_points:
            item["tokens"] = sorted(set(item["tokens"]) & selected)
    logger.info("Starting pdm scoring of %s scenarios...", str(sum(len(item["tokens"]) for item in data_points)))
    if os.environ.get("DD_EVAL_GPU") == "1":
        expected = set(cfg.train_test_split.scene_filter.tokens)
        limit_value = os.environ.get("DD_ORACLE_LIMIT") if os.environ.get("DD_PDM_ORACLE_DIAGNOSTIC") == "1" else None
        if limit_value:
            limit = int(limit_value)
            if limit < 1 or limit >= 12146:
                raise RuntimeError("DD_ORACLE_LIMIT must be in [1, 12145]")
            selected = set(sorted(set(scene_loader.tokens) & set(metric_cache_loader.tokens))[:limit])
            expected = selected
        if ((not limit_value and len(expected) != 12146)
                or not expected.issubset(set(scene_loader.tokens))
                or not expected.issubset(set(metric_cache_loader.tokens))):
            raise RuntimeError("GPU official evaluation requires the exact full 12,146-token navtest and matching metric cache")
        data_points.sort(key=lambda item: item["log_file"])
        object_chunks = chunk_list(data_points, 4)
        assigned = [token for chunk in object_chunks for point in chunk for token in point["tokens"]]
        if (len(object_chunks) != 4 or len(assigned) != len(expected)
                or len(set(assigned)) != len(expected) or set(assigned) != expected):
            raise RuntimeError("Four GPU task chunks must cover the selected evaluation tokens exactly once")
        metadata = {
            "mode": ("six-candidate oracle diagnostics" if limit_value or os.environ.get("DD_PDM_ORACLE_DIAGNOSTIC") == "1"
                     else "official checkpoint full navtest") + ", four Ray tasks, one GPU per task",
            "checkpoint_path": cfg.agent.checkpoint_path,
            "seed_per_worker": int(os.environ.get("DD_EVAL_SEED", "0")),
            "randomness": "seed set once before agent construction in each worker; same sorted log chunks and scenario order as official method; exactly one official forward per scene",
            "precision": "FP32, no autocast; CUDA matmul and cuDNN TF32 disabled",
            "num_gpus": 4, "expected_tokens": len(expected),
            "tokens_per_chunk": [sum(len(point["tokens"]) for point in chunk) for chunk in object_chunks],
            "logs_per_chunk": [len(chunk) for chunk in object_chunks],
            "metric_cache_path": cfg.metric_cache_path,
        }
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
        (Path(cfg.output_dir) / "gpu_eval_protocol.json").write_text(json.dumps(metadata, indent=2) + "\n")
        chunk_results = worker.map(Task(fn=run_pdm_score, num_gpus=1, num_cpus=1), object_chunks)
        score_rows = [row for chunk in chunk_results for row in chunk]
    else:
        score_rows: List[Tuple[Dict[str, Any], int, int]] = worker_map(worker, run_pdm_score, data_points)

    pdm_score_df = pd.DataFrame(score_rows)
    num_sucessful_scenarios = pdm_score_df["valid"].sum()
    num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
    numeric_columns = pdm_score_df.select_dtypes(include=["number"]).columns
    average_row = pdm_score_df[numeric_columns].mean(skipna=True)
    average_row["token"] = "average"
    average_row["valid"] = pdm_score_df["valid"].all()
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    save_path = Path(cfg.output_dir)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    pdm_score_df.to_csv(save_path / f"{timestamp}.csv")

    final_score_column = "selector_score" if os.environ.get("DD_PDM_ORACLE_DIAGNOSTIC") == "1" else "score"
    logger.info(
        f"""
        Finished running evaluation.
            Number of successful scenarios: {num_sucessful_scenarios}.
            Number of failed scenarios: {num_failed_scenarios}.
            Final average score of valid results: {pdm_score_df[final_score_column].mean()}.
            Results are stored in: {save_path / f"{timestamp}.csv"}.
        """
    )


if __name__ == "__main__":
    main()
