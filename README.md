<div align="center">

# MoEAD: Efficient Heterogeneous Behavior Mixture-of-Experts for Real-Time End-to-End Diffusion Driving

**Runxi Zhang**<sup>1</sup> · **Hengke Chen**<sup>2</sup> · **Wenlong Liao**<sup>2</sup> · **Hui Xue**<sup>2,*</sup> · **Wenhao Li**<sup>3</sup> · **Bo Jin**<sup>1,3,†</sup>

<sup>1</sup>Shanghai Research Institute for Intelligent Autonomous Systems, Tongji University &nbsp;·&nbsp; <sup>2</sup>Coowa Robotics Co., Ltd. &nbsp;·&nbsp; <sup>3</sup>School of Computer Science and Technology, Tongji University  
<sup>*</sup>Project lead &nbsp;·&nbsp; <sup>†</sup>Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2612.43201-b31b1b?style=for-the-badge)](https://arxiv.org/abs/2612.43201)
[![Project Page](https://img.shields.io/badge/Project_Page-GitHub_Pages-1d4ed8?style=for-the-badge)](https://coowai.github.io/MoEAD/)
[![Paper](https://img.shields.io/badge/Paper-PDF-0b162c?style=for-the-badge)](docs/paper.pdf)
[![License](https://img.shields.io/badge/License-MIT-10b981?style=for-the-badge)](LICENSE)

<br>

<img src="docs/assets/figures/fig2_architecture.webp" alt="MoEAD overall pipeline, Hetero-MoE diffusion decoder layer, and training-only AnchorGrad" width="100%">

*Figure 2: MoEAD pairs a frozen ResNet-34 TransFuser backbone with a 12.56M 2-layer Hetero-MoE Diffusion Decoder (four modality-isolated behavior experts + per-trajectory Top-2 routing) to generate 6 × 20 multi-behavior trajectories in a single two-step DDIM pass, scored by a frozen 435K Ranker and zero-parameter 0.25 m Safety Check.*

</div>

---

> **Release Scope:** This repository contains the official **inference & closed-loop evaluation codebase** and **project page** for reproducing all NAVSIM v1.1 `navtest` results and single-GPU runtime benchmarks reported in [arXiv:2612.43201](https://arxiv.org/abs/2612.43201). Training code, multi-task optimization (`AnchorGrad`), and offline training data pipelines are not included in this release.

## Highlights

- **90.04 Peak PDMS without Online RL**: Achieves **89.98 ± 0.06** 3-seed mean PDMS (peak **90.04**) across all **12,146 NAVSIM v1.1 `navtest`** scenes with only **12.56M** trainable decoder parameters atop a frozen ResNet-34 backbone.
- **Real-Time Speed & Compact Memory**: Runs at **39.2 FPS** (`25.5 ms`) in Eager FP32 with **322 MB** peak VRAM and **110.4 FPS** (`9.06 ms`, **100.0% Top-1 parity** vs. Eager FP32) under static FP32 CUDA Graph replay on an NVIDIA RTX PRO 6000 (`batch_size=1`).
- **167× Faster & 82× Less VRAM than 8.4B VLA**: Compared against WAM-Diff at its default reduced precision on the same GPU, MoEAD in Eager FP32 achieves a **167×** inference speedup with **1/82** of the peak GPU memory.
- **+1.0 ms for 5× Candidate Expansion**: Sharing perception and the first denoising step expands the candidate pool from 20 to 100 trajectories for only **+1.0 ms** (vs. **+23.0 ms** for repeated 5-draw DiffusionDrive sampling).
- **Modality-Isolated Behavior Specialization**: Four zero-initialized experts specialize in **Progress** (`BEV + Status`, 24-pt lookahead), **Turn** (`BEV only`, ±1.5 m bilateral boundary probes), **Yield** (`Agents + Status`, BEV-isolated), and **Lane Change** (`BEV → Agents` cascade).

---

## Verified NAVSIM v1.1 `navtest` Results (12,146 Closed-Loop Scenes)

All controlled local models share the exact same frozen ResNet-34 TransFuser trunk (`56.49M`) and frozen `435K` Trajectory Ranker (`moead/models/ranker.py`), with zero online RL.

| Method | Candidates | NC ↑ | DAC ↑ | TTC ↑ | Comf. ↑ | EP ↑ | **PDMS ↑** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DiffusionDrive *(Official, Local Native Repro.)* | 20 | 98.23 | 96.25 | 94.75 | 99.98 | 82.23 | 88.09 |
| DiffusionDrive + Ranker *(1-draw)* | 20 | 98.12 | 97.01 | 93.72 | 99.98 | 84.29 | 88.88 |
| DiffusionDrive + Ranker *(6-draw)* | 120 | 98.09 | 96.92 | 93.63 | 99.97 | 84.34 | 88.80 |
| External Multi-Expert *(6 Decoders, 25.4M)* + Ranker | 120 | 97.94 | 97.45 | 93.60 | 99.79 | 85.29 | 89.39 |
| Homogeneous MoE *(4×FFN, 13.10M, bare Ranker)* | 120 | 97.90 | 97.09 | 93.82 | 99.95 | 85.48 | 89.41 |
| MoEAD *(Native, w/o Ranker/Safety, `z=0`)* | 20 | 98.15 | 96.19 | 94.65 | **100.00** | 83.57 | **88.55** |
| **MoEAD-20** *(Fused only + Selector, 3-seed / peak)* | 20 | 98.06 | 97.46 | 93.90 | 99.98 | 85.52 | **89.67 ± 0.03** *(89.69)* |
| **MoEAD-120** *(All 6 branches + Selector, 3-seed / peak)* | 120 | 98.06 | 97.70 | 93.97 | 99.98 | **85.77** | **89.89 ± 0.07** *(89.96)* |
| **MoEAD (Full, SafeBank-100 + Selector, 3-seed mean)** | 100 | **98.16** | 97.63 | **94.21** | **99.99** | 85.64 | **89.98 ± 0.06** |
| **MoEAD (Full, SafeBank-100 Peak Seed)** | 100 | 98.11 | **97.72** | 94.20 | 99.98 | 85.68 | **90.04** |

### Single-Frame Inference Runtime (`batch_size=1`, NVIDIA RTX PRO 6000)

| Configuration | Params Total / Active | Peak VRAM ↓ | Eager FP32 (ms / FPS) | CUDA Graph FP32 (ms / FPS) | CUDA Graph FP16 (ms / FPS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| WAM-Diff* *(8.4B VLA MoE, default precision)* | 9,143M | 26,398 MB | 4,256.6 / 0.23 | — | — |
| DriveMoE* *(3B VLA MoE, default precision)* | 3,921M | 7,613 MB | 265.7 / 3.8 | — | — |
| DiffusionDrive *(Native 20c)* | 60.7M | 289 MB | 13.1 / 76.2 | 5.5 / 182.3 | 4.1 / 243.3 |
| DiffusionDrive *(5-Draw 100c + Ranker)* | 61.2M / 60.9M | 290 MB | 36.7 / 27.3 | 10.5 / 95.0 | 8.3 / 120.2 |
| **MoEAD-20** *(+ Ranker + 0.25 m Safety)* | 69.5M / 65.1M | 322 MB | 24.5 / 40.9 | 8.8 / 113.8 | 7.0 / 143.1 |
| **MoEAD (Full, SafeBank-100 + Selector)** | **69.5M / 65.1M** | **322 MB** | **25.5 / 39.2** | **9.1 / 110.4** | **7.2 / 139.1** |

<p align="center">
  <img src="docs/assets/figures/fig5_expert_pareto.webp" alt="Single-branch specialization heatmap and accuracy-latency Pareto frontier" width="100%">
</p>

*Figure 5: (a) Causal single-branch specialization heatmap across 12,146 `navtest` scenes. (b) Accuracy–latency Pareto frontier (`batch_size=1`, RTX PRO 6000).*

---

## Qualitative Closed-Loop Comparisons

<p align="center">
  <img src="docs/assets/figures/fig4_qualitative.webp" alt="Qualitative closed-loop comparison in four urban NAVSIM navtest scenarios" width="100%">
</p>

*Figure 4: Closed-loop urban scenarios comparing Human GT, DiffusionDrive, and MoEAD across an unprotected left turn, dynamic vehicle cut-in, narrow parked-vehicle corridor, and yield-controlled sharp right turn.*

---

## Inference & Evaluation Quick Start

### 1. Zero-Dataset Inference Verification (`<3s`, CPU or GPU)

Verify the complete MoEAD Hetero-MoE Decoder (`12.56M`), zero-init equivalence, Top-2 sparse routing, 6-branch parallel decoding, frozen `435K` Ranker, and `0.25 m` Safety Check without downloading NAVSIM:

```bash
pip install -r requirements.txt
pip install -e .

# Run standalone inference verification demo (<3s)
python scripts/quick_demo.py

# Run inference unit & smoke tests
pytest
```

### 2. Full 12,146-Scene NAVSIM v1.1 `navtest` Evaluation & Runtime Benchmark

See [`EVALUATION.md`](EVALUATION.md) for asset directory setup (`MOEAD_ASSETS_DIR`, `MOEAD_DATA_DIR`), checkpoint checksums, and the full paper table-to-script reproduction map:

```bash
export MOEAD_ASSETS_DIR=/path/to/moead_assets
export MOEAD_DATA_DIR=/path/to/navsim_data

# Main 3-seed navtest evaluation (Table 1, Table 2 & Appendix Table 8)
python scripts/eval_navtest_3seed.py \
    --config configs/moead_r34.json \
    --decoder-checkpoint ${MOEAD_ASSETS_DIR}/checkpoints/moead_best.pt \
    --output outputs/eval_navtest_3seed.json

# Single-expert causal isolation & Leave-One-Out branch audit (Table 5)
python scripts/eval_ablation_suite.py \
    --config configs/moead_r34.json \
    --decoder-checkpoint ${MOEAD_ASSETS_DIR}/checkpoints/moead_best.pt \
    --output outputs/eval_ablation_suite.json

# Deterministic z=0 & antithetic 2-draw verification (Appendix Table 8)
python scripts/eval_deterministic.py \
    --config configs/moead_r34.json \
    --decoder-checkpoint ${MOEAD_ASSETS_DIR}/checkpoints/moead_best.pt \
    --output outputs/eval_deterministic.json

# Single-GPU Eager & CUDA Graph FP32 latency, VRAM & parity audit (Table 6 & Table 9)
python scripts/benchmark_runtime.py \
    --config configs/moead_r34.json \
    --decoder-checkpoint ${MOEAD_ASSETS_DIR}/checkpoints/moead_best.pt \
    --output outputs/runtime_bench.json
```

---

## Repository Structure

```text
MoEAD/
├── configs/
│   └── moead_r34.json                 # Inference & evaluation config (${MOEAD_ASSETS_DIR}, ${MOEAD_DATA_DIR})
├── docs/                              # GitHub Pages project website (served from main /docs)
│   ├── index.html                     # Interactive project page
│   ├── styles.css & script.js         # Responsive styling, expert inspector, benchmark charts & lightbox
│   ├── paper.pdf                      # Published paper PDF (arXiv:2612.43201)
│   └── assets/                        # High-resolution paper figures & cropped urban scenario panels
├── moead/                             # Inference-only Python package (zero training/optimization code)
│   ├── models/
│   │   ├── decoder.py                 # Hetero-MoE Decoder, 4 behavior experts, Top-2 Router & MoEADPlanner
│   │   ├── ranker.py                  # Frozen 435K TrajectoryRanker & DifferentiableRankerCritic
│   │   └── safety_check.py            # Zero-parameter 0.25m 4-corner semantic BEV safety check
│   ├── data/
│   │   └── metric_cache.py            # Restricted MetricUnpickler for NAVSIM metric caches
│   └── utils/
│       ├── checkpoint.py              # SHA256 checkpoint integrity helpers
│       └── config.py                  # Env-var config expansion helpers
├── navsim/                            # Upstream NAVSIM v1.1 + DiffusionDrive backbone/evaluator runtime
├── scripts/
│   ├── quick_demo.py                  # Standalone <3s CPU/GPU inference & selector verification demo
│   ├── eval_navtest_3seed.py          # Main 3-seed navtest evaluation (12,146 scenes)
│   ├── eval_ablation_suite.py         # Single-expert causal isolation & Leave-One-Out branch audit
│   ├── eval_deterministic.py          # Deterministic (z=0) & antithetic 2-draw verification
│   ├── eval_baselines.py              # Controlled DiffusionDrive 20c / 5-draw / 6-draw baselines
│   └── benchmark_runtime.py           # Single-GPU Eager & CUDA Graph FP32 latency, VRAM & parity audit
├── results/
│   └── verified_metrics_summary.json  # Consolidated reference metrics across all 12,146 navtest scenes
├── tests/
│   └── test_smoke.py                  # Inference smoke tests & optional strict checkpoint verification
└── EVALUATION.md                      # Asset layout, checksums & paper table-to-script reproduction map
```

---

## Citation

If you find **MoEAD** helpful in your research, please cite:

```bibtex
@article{zhang2026moead,
  title   = {MoEAD: Efficient Heterogeneous Behavior Mixture-of-Experts for Real-Time End-to-End Diffusion Driving},
  author  = {Zhang, Runxi and Chen, Hengke and Liao, Wenlong and Xue, Hui and Li, Wenhao and Jin, Bo},
  journal = {arXiv preprint arXiv:2612.43201},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.43201}
}
```

---

## License & Acknowledgements

This repository is released under the [MIT License](LICENSE). It builds upon [NAVSIM](https://github.com/autonomousvision/navsim) (Apache-2.0) and [DiffusionDrive](https://github.com/hustvl/DiffusionDrive) (MIT).
