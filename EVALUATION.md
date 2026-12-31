# Inference & Evaluation Reproduction Guide

This guide documents the directory layout, pre-trained checkpoints, SHA256 checksums, and evaluation commands required to reproduce all closed-loop **NAVSIM v1.1 `navtest`** metrics and single-GPU runtime benchmarks reported in **MoEAD** ([arXiv:2612.43201](https://arxiv.org/abs/2612.43201)).

> **Release Scope:** This repository provides the complete **inference and closed-loop evaluation codebase** for reproducing our published results. Training pipelines, multi-task optimization code (`AnchorGrad`), and offline training data banks are not included in this release.

---

## 1. Environment Setup

```bash
pip install -r requirements.txt
pip install -e .

# Optional: required only for full closed-loop PDM simulation from raw NAVSIM navtest logs
pip install "nuplan-devkit @ git+https://github.com/motional/nuplan-devkit/@nuplan-devkit-v1.2"
```

---

## 2. Environment Variables & Directory Layout

All paths in [`configs/moead_r34.json`](configs/moead_r34.json) expand two environment variables:

```bash
export MOEAD_ASSETS_DIR=/path/to/moead_assets
export MOEAD_DATA_DIR=/path/to/navsim_data
```

### `MOEAD_ASSETS_DIR` (Pre-Trained Weights & Trajectory Anchors)

```text
${MOEAD_ASSETS_DIR}/
├── diffusiondrive_navsim_88p1_PDMS     # Official ResNet-34 DiffusionDrive checkpoint (88.1 PDMS)
├── resnet34.a1_in1k.bin                # timm ResNet-34 ImageNet-1K pre-trained weights
├── kmeans_navsim_traj_20.npy           # (20, 8, 2) float32 K-means trajectory anchors
├── trajectory_ranker_435k.pt           # Frozen 435K Trajectory Ranker checkpoint
└── checkpoints/
    └── moead_best.pt                   # MoEAD Hetero-MoE Decoder checkpoint (12,563,770 params)
```

- **Base Perception & Anchor Assets**: Obtain `diffusiondrive_navsim_88p1_PDMS`, `resnet34.a1_in1k.bin`, and `kmeans_navsim_traj_20.npy` from the official [DiffusionDrive](https://github.com/hustvl/DiffusionDrive) release.
  - Verified SHA256 for `diffusiondrive_navsim_88p1_PDMS`: `008ffc39cc6c57ff9007025217e601f408818afa036c0bae4e543907993a005b` (checked automatically on load).
- **MoEAD Checkpoints** (`moead_best.pt` and `trajectory_ranker_435k.pt`): Released via GitHub Releases / Hugging Face (link to be attached upon checkpoint upload). You can immediately verify checkpoint `strict=True` key compatibility via:
  ```bash
  MOEAD_VERIFY_CKPT=${MOEAD_ASSETS_DIR}/checkpoints/moead_best.pt pytest
  ```

### `MOEAD_DATA_DIR` (NAVSIM v1.1 `navtest` Evaluation Split Only)

Follow the official [NAVSIM v1.1](https://github.com/autonomousvision/navsim) instructions to prepare the `navtest` logs, sensor blobs, and PDM metric cache (`12,146` scenes). No `navtrain` data is required for inference or evaluation:

```text
${MOEAD_DATA_DIR}/
├── navsim_logs/
│   └── test/                           # Official NAVSIM v1.1 navtest logs (12,146 scenes)
├── sensor_blobs/
│   └── test/                           # Multi-view cameras & LiDAR sweeps for navtest
└── cache/
    └── navtest_metric_cache/           # PDM-Closed metric cache for navtest (12,146 unique tokens)
```

---

## 3. Paper Table-to-Script Reproduction Map

All evaluation scripts automatically shard across available CUDA GPUs and output structured JSON summaries matching [`results/verified_metrics_summary.json`](results/verified_metrics_summary.json).

| Paper Table | Description | Command |
| :--- | :--- | :--- |
| **Table 1, Table 2 & Appendix Table 8** | Main 3-seed (`42, 43, 44`) `navtest` evaluation (`MoEAD-20`, `MoEAD-120`, `SafeBank-100`, `Guarded-120`, with/without `0.25m` Safety Check) | `python scripts/eval_navtest_3seed.py --config configs/moead_r34.json --decoder-checkpoint ${MOEAD_ASSETS_DIR}/checkpoints/moead_best.pt --output outputs/eval_navtest_3seed.json` |
| **Table 1 & Table 2** | Controlled local DiffusionDrive baselines (`20c` native, `20c` + Ranker, `5-draw 100c`, `6-draw 120c`) | `python scripts/eval_baselines.py --config configs/moead_r34.json --output outputs/eval_baselines.json` |
| **Table 1 & Appendix Table 8** | Deterministic zero-noise (`z=0`) inference & Antithetic 2-draw (`±z`, 200c) verification | `python scripts/eval_deterministic.py --config configs/moead_r34.json --decoder-checkpoint ${MOEAD_ASSETS_DIR}/checkpoints/moead_best.pt --output outputs/eval_deterministic.json` |
| **Table 5** | Single-branch causal isolation (`20c` per expert) & post-hoc Leave-One-Out (`LOO`) analysis | `python scripts/eval_ablation_suite.py --config configs/moead_r34.json --decoder-checkpoint ${MOEAD_ASSETS_DIR}/checkpoints/moead_best.pt --output outputs/eval_ablation_suite.json` |
| **Table 6 & Appendix Table 9** | Single-frame (`batch_size=1`) Eager FP32 & static CUDA Graph FP32 latency, peak VRAM, and 200-scene parity audit | `python scripts/benchmark_runtime.py --config configs/moead_r34.json --decoder-checkpoint ${MOEAD_ASSETS_DIR}/checkpoints/moead_best.pt --output outputs/runtime_bench.json` |
| **Reference Metrics** | Consolidated verified metrics across all 12,146 `navtest` scenes | [`results/verified_metrics_summary.json`](results/verified_metrics_summary.json) |
