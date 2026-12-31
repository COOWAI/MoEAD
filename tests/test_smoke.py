"""Inference and evaluation smoke tests for MoEAD (architecture, selector, safety check, and checkpoint loading)."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import torch

from navsim.agents.diffusiondrive.transfuser_config import TransfuserConfig

from moead.models.decoder import (
    HeterogeneousBehaviorMoEDecoder,
    HeterogeneousBehaviorMoEDecoderLayer,
)
from moead.models.ranker import DifferentiableRankerCritic, build_ranker
from moead.models.safety_check import apply_safety_calibration, compute_ego_footprint_semantic_scores


def _make_dummy_config(tmp_path: Path) -> TransfuserConfig:
    anchors_file = tmp_path / "anchors.npy"
    anchors = np.zeros((20, 8, 2), dtype=np.float32)
    for m in range(20):
        anchors[m, :, 0] = np.linspace(1.0, 20.0, 8)
        anchors[m, :, 1] = (m - 10) * 0.25
    np.save(anchors_file, anchors)
    return TransfuserConfig(bkb_path="", plan_anchor_path=str(anchors_file))


def test_hetero_and_hom_decoder_shapes_and_zero_init(tmp_path: Path):
    cfg = _make_dummy_config(tmp_path)
    layer_het = HeterogeneousBehaviorMoEDecoderLayer(
        num_poses=8, d_model=256, d_ffn=1024, config=cfg, expert_ffn_dim=512, top_k=2, detach_cls=True, homogeneous_ffn=False
    )
    dec_het = HeterogeneousBehaviorMoEDecoder(layer_het, num_layers=2).eval()

    layer_hom = HeterogeneousBehaviorMoEDecoderLayer(
        num_poses=8, d_model=256, d_ffn=1024, config=cfg, expert_ffn_dim=512, top_k=2, detach_cls=True, homogeneous_ffn=True
    )
    dec_hom = HeterogeneousBehaviorMoEDecoder(layer_hom, num_layers=2).eval()

    n_het = sum(p.numel() for p in dec_het.parameters())
    n_hom = sum(p.numel() for p in dec_hom.parameters())
    assert n_het == 12_563_770, f"Unexpected Hetero-MoE decoder params: {n_het}"
    assert n_hom == 13_097_258, f"Unexpected Hom-MoE decoder params: {n_hom}"
    assert n_hom > n_het

    bs = 2
    traj_feat = torch.randn(bs, 20, 256)
    noisy_pts = torch.randn(bs, 20, 8, 2)
    bev = torch.randn(bs, 256, 32, 32)
    agents = torch.randn(bs, 30, 256)
    ego = torch.randn(bs, 1, 256)
    t_emb = torch.randn(bs, 1, 256)
    status = torch.randn(bs, 1, 256)

    with torch.no_grad():
        reg_l, cls_l, aux_l = dec_het(
            traj_feat, noisy_pts, bev, (32, 32), agents, ego, t_emb, status, return_multi_behavior=True
        )
    assert len(reg_l) == 2 and reg_l[-1].shape == (bs, 20, 8, 3)
    assert cls_l[-1].shape == (bs, 20)
    # At zero-init, every individual expert branch equals the fused & shared branch identically
    for key in ("prog_reg", "turn_reg", "inter_reg", "lc_reg", "shared_reg"):
        assert torch.allclose(aux_l[-1][key], reg_l[-1], atol=1e-6), f"Zero-init mismatch on {key}"

    # Verify Top-2 sparse routing weights sum to 1 and have at most 2 active experts
    sw = aux_l[-1]["sparse_weights"]
    assert torch.allclose(sw.sum(dim=-1), torch.ones(bs, 20), atol=1e-5)
    assert ((sw > 0).sum(dim=-1) <= 2).all()


def test_ranker_and_safety_check():
    bs, n_cand = 2, 100
    cands = torch.randn(bs, n_cand, 8, 3)
    cands[..., 0] = cands[..., 0].abs() + 2.0
    bev = torch.randn(bs, 64, 256)
    agents = torch.randn(bs, 30, 256)
    status = torch.randn(bs, 8)
    sem_logits = torch.randn(bs, 7, 128, 256)

    critic = DifferentiableRankerCritic(checkpoint_path=None)
    critic.ranker = build_ranker({"ranker": {"dimension": 128, "ego_source": "official_status_embedding"}}).eval()
    assert sum(p.numel() for p in critic.ranker.parameters()) == 435_334

    with torch.no_grad():
        out = critic(cands, bev, agents, status)
        sem = compute_ego_footprint_semantic_scores(sem_logits, cands)
        cal = apply_safety_calibration(out["pred_pdms"], sem, alpha_dac=0.02, alpha_obs=0.04, beta_center=0.02)

    assert out["pred_pdms"].shape == (bs, n_cand)
    assert (out["pred_pdms"] >= 0).all() and (out["pred_pdms"] <= 1).all()
    assert sem["p_drivable_min"].shape == (bs, n_cand)
    assert cal.shape == (bs, n_cand)


def test_optional_sealed_checkpoint_strict_load(tmp_path: Path):
    """If a released MoEAD checkpoint is provided via MOEAD_VERIFY_CKPT, verify strict=True state_dict parity."""
    ckpt = os.environ.get("MOEAD_VERIFY_CKPT")
    if not ckpt or not Path(ckpt).exists():
        return
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = payload["decoder_state_dict"]
    cfg = _make_dummy_config(tmp_path)
    layer = HeterogeneousBehaviorMoEDecoderLayer(
        num_poses=8, d_model=256, d_ffn=1024, config=cfg, expert_ffn_dim=512, top_k=2, detach_cls=True, homogeneous_ffn=False
    )
    dec = HeterogeneousBehaviorMoEDecoder(layer, num_layers=2)
    dec.load_state_dict(sd, strict=True)
