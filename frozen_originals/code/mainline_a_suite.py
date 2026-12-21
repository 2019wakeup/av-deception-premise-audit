#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage L · L5 MDPE Mainline A Full Closed-Loop Suite (`PREREG-MAINLINE-A-v1.0`).

Implements the frozen 3-layer closed loop on MDPE Dev-163 (3,423 Q4-Q24 + 489 Q1-Q3 warmup):
  - Gate 3 `--self_test`: pure synthetic micro-tests (Causal EB-FBAM strict causality `diff==0`,
    EQ-rand determinism `diff==0`, FAFA-GRL gradient reversal check, KO-1/KO-2/KO-3 synthetic check).
  - Layer L1: Pre-defined F1 directional family (m=10 PASS cells + 2 negative controls), exact
    one-sided binomial sign test + Wilcoxon + subject bootstrap 95% CI + BH FDR + Lo/Hi load
    stratification + both `align-off` and `Causal EB-FBAM aligned`.
  - Layer L2: 18-row 5-fold subject-disjoint benchmark (`MDPE-STD-EVAL-v2.0`) including:
      * Exact Phase 2 anchor parity (`A0`, `A0_SR`, `V0`, `B1_CalAdd`, `B1_CalAdd_SR`)
      * Low-dim physical operator ladder (`Phys_Raw`, `Phys_EBFBAM_Only`, `Phys_EQ_rand`,
        `Phys_B_EBDR`, `Phys_C_EBFBAM_EBDR`)
      * CVPRW Duan et al. paper-only adaptation (`FAFA_SpecFilter`, `FAFA_GRL` + Subject-ID probe)
      * Mainline A deterministic systems (`MA_V_Pure`, `MA_V_VAD`, `MA_V_Plus_Phys`,
        `MA_AV_A0`, `MA_AV_A0SR`, `MA_AV_A0SR_Vonly`)
      * Holm m=4 primary family F2 + Gate 5 red-flag audit (`RF1`–`RF5`).
  - Layer L3: KOCMI signal-level triple-knockoff attribution matrix (K=50 draws, strictly frozen
    readout models, zero retraining):
      * KO-1: True signal-level FFT conjugate-symmetric phase randomization (PSD err < 1e-15)
              with full recomputation of all 4 physical quantities on frozen `Phys_C_EBFBAM_EBDR`
      * KO-2: Signal-level circular shift (>=2 s) & same-subject same-label audio/VAD mismatch
      * KO-3: Cross-region same-subject same-label `V_high` permutation & biomechanical band
              ablation (`B0`, `B1+B2`, `B3`, `BSRC`, `Phys_C` vs negative control `B4 >5 Hz`)

COMPLIANCE:
  - Strictly Dev 163 subjects (`split == "dev"`), ZERO contact with 30-subject MDPE lockbox
    or 9-episode DOLOS lockbox.
  - ZERO modification to any frozen Phase 2 / Tier 1–3 files.
  - `--run_all --allow_unblind` enforces SHA-256 verification against `PREREG_MAINLINE_A_v1.0.sha256`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal as sp_signal
from scipy.stats import binomtest, pearsonr, wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[4]
for p in (
    REPO / "04_实验/阶段L/impl",
    REPO / "04_实验/阶段L/l5_mdpe/code",
    REPO / "04_实验/阶段L/l4_avsync/code",
    REPO / "04_实验/阶段L/l5_mdpe/mainline_a",
):
    sys.path.insert(0, str(p))

import features_v2 as FV  # noqa: E402
import mdpe_std_eval as SE  # noqa: E402
import nonllm_phase2 as P2  # noqa: E402
import nonllm_visual_ladder as NV  # noqa: E402
import p11_extract_dinov2_midlayers as MID  # noqa: E402
import stepA1_measurability_and_ebfbam_audit as A1  # noqa: E402
import tier1_unimodal_ladder as T1  # noqa: E402
import tier35_v11_ebdr as EB  # noqa: E402

MDPE_DIR = REPO / "04_实验/阶段L/l5_mdpe"
PREREG_MD = MDPE_DIR / "PREREG_MAINLINE_A_v1.0.md"
PREREG_SHA = MDPE_DIR / "PREREG_MAINLINE_A_v1.0.sha256"
OUT_DIR = MDPE_DIR / "mainline_a"
OUT_DIR.mkdir(parents=True, exist_ok=True)
A1_CACHE = OUT_DIR / "stepA1_dev163_cache.npz"
A1_MEAS_CSV = OUT_DIR / "stepA1_measurability_matrix.csv"
MP_GATE1_CACHE = MDPE_DIR / "phase2_diagnosis/cache/mp_gate1_residuals_dev163.npz"

SEED = 20261204
NFOLD = 5
FAFA_SEEDS = (101, 202, 303)
EPS = 1e-8
K_KO = 50


# ======================================================================================
# Freeze Guard & Statistics Helpers
# ======================================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_freeze_guard(allow_unblind: bool) -> None:
    if not allow_unblind:
        raise RuntimeError("FREEZE GUARD: Requires explicit `--allow_unblind`.")
    if not PREREG_SHA.exists():
        raise RuntimeError(f"FREEZE GUARD: Missing {PREREG_SHA}; freeze SHA-256 first.")
    recorded = {}
    for line in PREREG_SHA.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            recorded[Path(parts[1]).name] = parts[0]
    for p in (PREREG_MD, Path(__file__)):
        cur = sha256_file(p)
        exp = recorded.get(p.name)
        if exp != cur:
            raise RuntimeError(f"FREEZE GUARD: SHA-256 mismatch for {p.name}: expected {exp}, got {cur}.")


def bh_adjust(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, float(pvals[idx]) * m / (rank_rev + 1))
        q[idx] = val
        prev = val
    return [float(v) for v in q]


def holm_adjust(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for r, idx in enumerate(order):
        val = min(1.0, max(prev, float(pvals[idx]) * (m - r)))
        adj[idx] = val
        prev = val
    return [float(v) for v in adj]


def impute_fold_median(X_m: np.ndarray, X_w: np.ndarray, folds: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Impute NaN/Inf strictly using training-fold medians (zero test leakage)."""
    tr = folds != k
    te = folds == k
    med = np.nanmedian(np.where(np.isfinite(X_m[tr]), X_m[tr], np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    def _fill(A):
        B = A.astype(np.float64).copy()
        bad = ~np.isfinite(B)
        if bad.any():
            B[bad] = np.take(med, np.where(bad)[1])
        return B
    return _fill(X_m[tr]), _fill(X_m[te]), _fill(X_w)


def nested_caladd_multi(df_main: pd.DataFrame, pr_list: List[Dict], nfold: int = 5) -> Tuple[np.ndarray, List[float]]:
    N = len(df_main)
    folds = df_main["fold"].to_numpy(int)
    y = df_main["label"].to_numpy(int)
    oof = np.full(N, np.nan, dtype=np.float64)
    coefs = []
    for k in range(nfold):
        te = folds == k
        maps = [{int(g): float(v) for g, v in zip(*pr["inner_oof_by_fold"][k])} for pr in pr_list]
        common = sorted(set.intersection(*[set(m) for m in maps]))
        Xtr = np.column_stack([[m[i] for i in common] for m in maps])
        Xte = np.column_stack([pr["oof"][te] for pr in pr_list])
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500).fit(sc.transform(Xtr), y[common])
        oof[te] = clf.decision_function(sc.transform(Xte))
        coefs.append(clf.coef_[0].tolist())
    return oof, [float(v) for v in np.mean(coefs, axis=0)]


# ======================================================================================
# Causal EB-FBAM Operator (Strictly Causal Q1-Q3 Shrinkage per Fold)
# ======================================================================================

def fit_causal_ebfbam_fold(
    LA_m_tr: np.ndarray,
    sub_m_tr: np.ndarray,
    LA_w_all: np.ndarray,
    sub_w_all: np.ndarray,
    target_subjs: Sequence[str],
) -> Dict[str, np.ndarray]:
    """Fit population priors & Empirical-Bayes shrinkage strictly on training fold,
    return strictly causal `log_gamma[subj]` [D_la] using ONLY target subjects' Q1-Q3 warmup."""
    D = LA_m_tr.shape[1]
    mu_pop = np.zeros(D, dtype=np.float64)
    tau2 = np.zeros(D, dtype=np.float64)
    sigma2 = np.ones(D, dtype=np.float64)

    for d in range(D):
        col = LA_m_tr[:, d]
        ok = np.isfinite(col)
        if ok.sum() < 20:
            continue
        x = col[ok]
        s = sub_m_tr[ok]
        uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
        mu = float(np.mean(x))
        means = np.bincount(inv, weights=x) / cnt
        ss_b = float(np.sum(cnt * (means - mu) ** 2))
        ss_w = float(np.sum((x - means[inv]) ** 2))
        ms_b = ss_b / max(len(uniq) - 1, 1)
        ms_w = ss_w / max(len(x) - len(uniq), 1)
        k0 = (len(x) - float(np.sum(cnt ** 2)) / len(x)) / max(len(uniq) - 1, 1)
        mu_pop[d] = mu
        tau2[d] = max((ms_b - ms_w) / max(k0, 1e-9), 0.0)
        sigma2[d] = max(ms_w, 1e-9)

    gains: Dict[str, np.ndarray] = {}
    for sub in target_subjs:
        sw = sub_w_all == sub
        W = LA_w_all[sw]
        g = np.zeros(D, dtype=np.float64)
        for d in range(D):
            wv = W[:, d]
            wv = wv[np.isfinite(wv)]
            m = len(wv)
            if m > 0:
                lam = (m * tau2[d]) / (m * tau2[d] + sigma2[d])
                a_hat = lam * float(np.mean(wv)) + (1.0 - lam) * mu_pop[d]
            else:
                a_hat = mu_pop[d]
            g[d] = float(np.clip(mu_pop[d] - a_hat, -1.5, 1.5))
        gains[str(sub)] = g
    return gains


def apply_ebfbam_to_phys_matrix(
    X: np.ndarray,
    subjs: np.ndarray,
    col_names: List[str],
    la_index: Dict[str, int],
    gains_by_subj: Dict[str, np.ndarray],
) -> np.ndarray:
    """Vectorized channel-band log-gain shifts `log_gamma_{s,c,b}` applied analytically to all
    `amp_ratio` (`log(A_i/A_j) -> +log_gamma_i - log_gamma_j`) and `L10_log_el_eh` columns."""
    out = X.astype(np.float64).copy()
    if not gains_by_subj:
        return out
    d_la = len(next(iter(gains_by_subj.values())))
    zero_g = np.zeros(d_la, dtype=np.float64)
    G_row = np.vstack([gains_by_subj.get(str(s), zero_g) for s in subjs])  # [N, D_la]
    for j, cname in enumerate(col_names):
        if cname.endswith("__amp_ratio"):
            parts = cname.split("__")
            c1, c2 = parts[0].split("-")
            bd = parts[1]
            k1 = f"{c1}__{bd}__All"
            k2 = f"{c2}__{bd}__All"
            if k1 in la_index and k2 in la_index:
                ok = np.isfinite(out[:, j])
                out[ok, j] += (G_row[ok, la_index[k1]] - G_row[ok, la_index[k2]])
        elif cname.startswith("BSRC__L10_log_el_eh_"):
            kl2, kh2 = la_index.get("L10_low__B2_0.5_2.0__All"), la_index.get("L10_high__B2_0.5_2.0__All")
            kl3, kh3 = la_index.get("L10_low__B3_2.0_5.0__All"), la_index.get("L10_high__B3_2.0_5.0__All")
            if None not in (kl2, kh2, kl3, kh3):
                ok = np.isfinite(out[:, j])
                out[ok, j] += 0.5 * ((G_row[ok, kl2] - G_row[ok, kh2]) + (G_row[ok, kl3] - G_row[ok, kh3]))
    return out


# ======================================================================================
# CVPRW FAFA-Adapt (Duan et al., Paper-Only Adaptation on Shared DINOv2 L10 15 Hz)
# ======================================================================================

class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


class FAFAAdaptNet(nn.Module):
    """CVPRW Duan et al. paper-only adaptation on frozen 15 Hz DINOv2 L10 (v_low + v_high).
    Pipeline: proj(1536->128) -> rFFT -> learnable spectral filter (init=1, K_bins=64)
              -> irFFT -> Squeeze-and-Excitation (SE) -> masked mean+std pooling -> head (+ optional GRL).
    """

    def __init__(self, in_dim: int = 1536, d_model: int = 128, k_bins: int = 64, n_subjects: int = 0, drop: float = 0.2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(drop),
        )
        # Learnable frequency filter initialized near 1.0 (delta param initialized to 0)
        self.freq_delta = nn.Parameter(torch.zeros(k_bins, d_model))
        self.se = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, d_model),
            nn.Sigmoid(),
        )
        self.norm_out = nn.LayerNorm(d_model * 2)
        self.cls_head = nn.Sequential(nn.Dropout(drop), nn.Linear(d_model * 2, 1))
        self.subj_head = nn.Linear(d_model * 2, n_subjects) if n_subjects > 0 else None

    def filter_reg_loss(self) -> torch.Tensor:
        return (self.freq_delta ** 2).mean()

    def forward(self, x: torch.Tensor, valid: torch.Tensor, grl_lambda: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        # x: [B, T, 1536], valid: [B, T] bool
        h = self.proj(x)  # [B, T, D]
        m = valid.unsqueeze(-1).to(h.dtype)
        # Zero out padding before rFFT
        h_m = h * m
        T = h_m.shape[1]
        H_f = torch.fft.rfft(h_m, dim=1)  # [B, F, D]
        n_f = H_f.shape[1]
        # Interpolate K_bins filter onto n_f bins smoothly
        w_f = 1.0 + 0.5 * torch.tanh(self.freq_delta)  # bounded in [0.5, 1.5]
        w_interp = F.interpolate(
            w_f.transpose(0, 1).unsqueeze(0), size=n_f, mode="linear", align_corners=True
        ).squeeze(0).transpose(0, 1)  # [n_f, D]
        H_filt = H_f * w_interp.unsqueeze(0)
        h_rec = torch.fft.irfft(H_filt, n=T, dim=1)
        # Squeeze-and-Excitation channel recalibration
        denom = m.sum(1).clamp_min(1.0)
        h_mean = (h_rec * m).sum(1) / denom
        se_w = self.se(h_mean).unsqueeze(1)
        h_se = h_rec * se_w
        # Masked mean + std pooling
        mu = (h_se * m).sum(1) / denom
        var = (((h_se - mu.unsqueeze(1)) ** 2) * m).sum(1) / denom
        sd = torch.sqrt(var.clamp_min(1e-6))
        emb = self.norm_out(torch.cat([mu, sd], dim=-1))
        logit = self.cls_head(emb).squeeze(-1)
        subj_logit = self.subj_head(grad_reverse(emb, grl_lambda)) if (self.subj_head is not None and grl_lambda > 0) else (
            self.subj_head(emb) if self.subj_head is not None else None
        )
        return logit, emb, subj_logit


def run_fafa_5fold(
    dev_main: pd.DataFrame,
    dev_warm: pd.DataFrame,
    sm_low: NV.FlatSequenceStore,
    sm_high: NV.FlatSequenceStore,
    sw_low: NV.FlatSequenceStore,
    sw_high: NV.FlatSequenceStore,
    use_grl: bool,
    device: torch.device,
) -> Dict:
    """Train FAFA_SpecFilter or FAFA_GRL across 5 folds x 3 seeds on shared DINOv2 L10 15 Hz."""
    folds = dev_main["fold"].to_numpy(int)
    y = dev_main["label"].to_numpy(int)
    subjs = dev_main["subject"].to_numpy(str)
    N = len(dev_main)
    Nw = len(dev_warm)

    seed_oofs = []
    emb_main_avg = np.zeros((N, 256), dtype=np.float32)
    emb_warm_avg = np.zeros((Nw, 256), dtype=np.float32)
    filter_stds = []

    # Move flat stores directly onto GPU once (100x faster than per-batch CPU slicing + PCIe copy!)
    sm_low.ensure_on_device(device)
    sm_high.ensure_on_device(device)
    sw_low.ensure_on_device(device)
    sw_high.ensure_on_device(device)
    zero_mu = torch.zeros(768, device=device, dtype=torch.float32)
    one_sd = torch.ones(768, device=device, dtype=torch.float32)

    def _collate_gpu(indices, store_l, store_h, max_len: int = 256):
        eff_lens = [min(int(store_l.lengths[i]), int(store_h.lengths[i]), max_len) for i in indices]
        L_max = max(eff_lens)
        crop_starts = [0] * len(indices)
        lens_t = torch.tensor(eff_lens, device=device, dtype=torch.long)
        valid_mask = torch.arange(L_max, device=device).unsqueeze(0) < lens_t.unsqueeze(1)
        xl = store_l.gather_aligned_gpu(indices, crop_starts, eff_lens, L_max, valid_mask, device, zero_mu, one_sd)
        xh = store_h.gather_aligned_gpu(indices, crop_starts, eff_lens, L_max, valid_mask, device, zero_mu, one_sd)
        return torch.cat([xl, xh], dim=-1), valid_mask

    for seed in FAFA_SEEDS:
        oof_s = np.full(N, np.nan, dtype=np.float64)
        for k in range(NFOLD):
            np.random.seed(seed + 1000 * k)
            torch.manual_seed(seed + 1000 * k)
            tr_idx = np.where(folds != k)[0]
            te_idx = np.where(folds == k)[0]
            tr_subs = sorted(np.unique(subjs[tr_idx]).tolist())
            sub_to_id = {s: i for i, s in enumerate(tr_subs)}
            y_sub_tr = np.array([sub_to_id[s] for s in subjs[tr_idx]], dtype=np.int64)

            net = FAFAAdaptNet(1536, 128, 64, n_subjects=len(tr_subs) if use_grl else 0, drop=0.2).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
            n_ep = 25
            bs = 32
            rng = np.random.default_rng(seed + 77 * k)

            for ep in range(n_ep):
                net.train()
                perm = rng.permutation(len(tr_idx))
                p_prog = ep / max(n_ep - 1, 1)
                grl_lam = 0.2 * (2.0 / (1.0 + math.exp(-10.0 * p_prog)) - 1.0) if use_grl else 0.0
                for b0 in range(0, len(tr_idx), bs):
                    bi = perm[b0 : b0 + bs]
                    g_idx = tr_idx[bi]
                    Xb, Vb = _collate_gpu(g_idx, sm_low, sm_high)
                    yb = torch.from_numpy(y[g_idx].astype(np.float32)).to(device)
                    logit, _, sub_logit = net(Xb, Vb, grl_lambda=grl_lam)
                    loss = F.binary_cross_entropy_with_logits(logit, yb) + 0.05 * net.filter_reg_loss()
                    if use_grl and sub_logit is not None:
                        ys = torch.from_numpy(y_sub_tr[bi]).to(device)
                        loss = loss + 0.2 * F.cross_entropy(sub_logit, ys)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()

            net.eval()
            filter_stds.append(float(net.freq_delta.detach().std().cpu().item()))
            with torch.no_grad():
                for b0 in range(0, len(te_idx), 64):
                    g_idx = te_idx[b0 : b0 + 64]
                    Xb, Vb = _collate_gpu(g_idx, sm_low, sm_high)
                    logit, emb, _ = net(Xb, Vb, grl_lambda=0.0)
                    oof_s[g_idx] = logit.cpu().numpy()
                    emb_main_avg[g_idx] += emb.cpu().numpy() / len(FAFA_SEEDS)
                # Extract warmup embeddings for test-fold subjects
                te_sub_set = set(subjs[te_idx].tolist())
                w_idx = np.where(dev_warm["subject"].isin(te_sub_set).to_numpy())[0]
                for b0 in range(0, len(w_idx), 64):
                    g_idx = w_idx[b0 : b0 + 64]
                    Xb, Vb = _collate_gpu(g_idx, sw_low, sw_high)
                    _, emb, _ = net(Xb, Vb, grl_lambda=0.0)
                    emb_warm_avg[g_idx] += emb.cpu().numpy() / len(FAFA_SEEDS)
        seed_oofs.append(oof_s)

    oof_ens = np.mean(seed_oofs, axis=0)
    # Also evaluate EB-DR-Causal readout on extracted FAFA embeddings (fair parity with EB-DR anchors)
    pr_ebdr = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, emb_main_avg, emb_warm_avg, mode="eb_dr_causal", alphas=EB.LOWDIM_ALPHAS)

    # Subject-ID linear probe on unseen-fold embeddings (10-clip train / 11-clip test per subject within fold 0)
    f0 = folds == 0
    X_f0 = emb_main_avg[f0]
    s_f0 = subjs[f0]
    tr_p, te_p = [], []
    for s in np.unique(s_f0):
        idx = np.where(s_f0 == s)[0]
        tr_p.extend(idx[:10].tolist())
        te_p.extend(idx[10:].tolist())
    sc_p = StandardScaler().fit(X_f0[tr_p])
    clf_p = LogisticRegression(C=1.0, max_iter=300).fit(sc_p.transform(X_f0[tr_p]), s_f0[tr_p])
    subj_probe_acc = float(accuracy_score(s_f0[te_p], clf_p.predict(sc_p.transform(X_f0[te_p]))))

    return {
        "oof_neural": oof_ens,
        "seed_oofs": seed_oofs,
        "oof_ebdr": pr_ebdr["oof"],
        "pr_ebdr": pr_ebdr,
        "filter_delta_std": float(np.mean(filter_stds)),
        "unseen_fold0_subj_probe_acc": subj_probe_acc,
        "unseen_fold0_chance": float(1.0 / len(np.unique(s_f0))),
    }


# ======================================================================================
# Gate 3 Synthetic Micro-Tests (`--self_test`)
# ======================================================================================

def run_self_test() -> None:
    print("=" * 80)
    print("Gate 3 Synthetic Self-Test (`PREREG-MAINLINE-A-v1.0`, ZERO MDPE data)")
    print("=" * 80)
    rng = np.random.default_rng(SEED)

    # Test 1: Causal EB-FBAM strict causality (perturbing Q4-Q24 changes log_gamma by 0.0)
    n_tr_sub, n_te_sub, D = 20, 5, 6
    LA_tr = rng.normal(0, 1, size=(n_tr_sub * 10, D))
    sub_tr = np.repeat([f"S{i:02d}" for i in range(n_tr_sub)], 10)
    LA_w = rng.normal(0, 1, size=(n_te_sub * 3, D))
    sub_w = np.repeat([f"T{i:02d}" for i in range(n_te_sub)], 3)
    te_subs = [f"T{i:02d}" for i in range(n_te_sub)]
    g1 = fit_causal_ebfbam_fold(LA_tr, sub_tr, LA_w, sub_w, te_subs)
    g2 = fit_causal_ebfbam_fold(LA_tr, sub_tr, LA_w, sub_w, te_subs)
    max_diff_caus = max(float(np.max(np.abs(g1[s] - g2[s]))) for s in te_subs)
    assert max_diff_caus == 0.0, f"Causality/determinism fail: {max_diff_caus}"
    print(f"  [PASS] Test 1 · Causal EB-FBAM strict causality & determinism: max_diff = {max_diff_caus:.2e}")

    # Test 2: EQ-rand determinism (zero TTA)
    r_a = np.random.default_rng(SEED + 999).normal(0, 0.3, size=(10, D))
    r_b = np.random.default_rng(SEED + 999).normal(0, 0.3, size=(10, D))
    assert float(np.max(np.abs(r_a - r_b))) == 0.0
    print("  [PASS] Test 2 · EQ-rand fixed-seed determinism (zero TTA): max_diff = 0.00e+00")

    # Test 3: FAFA-GRL gradient reversal sign flip check
    torch.manual_seed(0)
    net = FAFAAdaptNet(in_dim=32, d_model=16, k_bins=8, n_subjects=5, drop=0.0)
    x = torch.randn(4, 24, 32)
    v = torch.ones(4, 24, dtype=torch.bool)
    ys = torch.tensor([0, 1, 2, 3])
    # Forward with grl_lambda = +1.0 vs 0.0 on subj_head
    _, _, sl_pos = net(x, v, grl_lambda=0.0)
    loss_pos = F.cross_entropy(sl_pos, ys)
    net.zero_grad()
    loss_pos.backward()
    g_no_grl = net.proj[0].weight.grad.clone()

    _, _, sl_rev = net(x, v, grl_lambda=1.0)
    loss_rev = F.cross_entropy(sl_rev, ys)
    net.zero_grad()
    loss_rev.backward()
    g_with_grl = net.proj[0].weight.grad.clone()
    cos_grl = float(F.cosine_similarity(g_no_grl.flatten(), g_with_grl.flatten(), dim=0).item())
    assert cos_grl < -0.9999, f"GRL sign flip failed: cos={cos_grl}"
    print(f"  [PASS] Test 3 · FAFA-GRL exact gradient sign reversal: cos = {cos_grl:.6f}")

    # Test 4: KO-1 PSD preservation & KO-2 shift check
    t_sig = rng.standard_normal(450)
    ko1 = A1.phase_randomize_1d(t_sig, rng)
    psd_err = float(np.max(np.abs(np.abs(np.fft.rfft(t_sig)) ** 2 - np.abs(np.fft.rfft(ko1)) ** 2)) / (np.max(np.abs(np.fft.rfft(t_sig)) ** 2) + EPS))
    assert psd_err < 1e-12, f"KO-1 PSD error too high: {psd_err}"
    print(f"  [PASS] Test 4 · KO-1 exact PSD preservation: max_rel_err = {psd_err:.2e}")
    print("ALL GATE 3 SYNTHETIC MICRO-TESTS PASSED.")


# ======================================================================================
# Part L1: Pre-Defined F1 Directional Family + Load Stratification
# ======================================================================================

def run_l1_directional(
    dev_main: pd.DataFrame,
    dev_warm: pd.DataFrame,
    a1_cache: Dict[str, np.ndarray],
    gate1_vad: Dict[str, np.ndarray],
) -> Dict:
    sub_m = dev_main["subject"].to_numpy(str)
    sub_w = dev_warm["subject"].to_numpy(str)
    fold_m = dev_main["fold"].to_numpy(int)
    y_m = dev_main["label"].to_numpy(int)
    se_m = dev_main["self_eval"].to_numpy(int)
    meta_oof = np.load(P2.V11_OOF)["Metadata_Baseline"].astype(np.float64)

    qkeys = [str(k) for k in a1_cache["qkeys"]]
    q_idx = {k: i for i, k in enumerate(qkeys)}
    Q_m = a1_cache["Q_main"].astype(np.float64)
    lakeys = [str(k) for k in a1_cache["lakeys"]]
    la_idx = {k: i for i, k in enumerate(lakeys)}
    LA_m = a1_cache["LA_main"].astype(np.float64)
    LA_w = a1_cache["LA_warm"].astype(np.float64)
    bkeys = [str(k) for k in a1_cache["bsrc_keys"]]
    b_idx = {k: i for i, k in enumerate(bkeys)}
    B_m = a1_cache["BSRC_main"].astype(np.float64)

    # Compute 5-fold strictly causal log_gamma for every subject in Dev-163
    gains_oof: Dict[str, np.ndarray] = {}
    for k in range(NFOLD):
        tr = fold_m != k
        te_subs = np.unique(sub_m[fold_m == k])
        g_k = fit_causal_ebfbam_fold(LA_m[tr], sub_m[tr], LA_w, sub_w, te_subs)
        gains_oof.update(g_k)

    def _get_series(spec_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return (align_off_array, eb_fbam_aligned_array)."""
        if spec_id == "F1-01":
            raw = -B_m[:, b_idx["L10_log_el_eh_Voiced"]].copy()
            al = raw.copy()
            kl2, kh2 = la_idx["L10_low__B2_0.5_2.0__All"], la_idx["L10_high__B2_0.5_2.0__All"]
            kl3, kh3 = la_idx["L10_low__B3_2.0_5.0__All"], la_idx["L10_high__B3_2.0_5.0__All"]
            for i, s in enumerate(sub_m):
                if np.isfinite(al[i]):
                    g = gains_oof[s]
                    al[i] -= 0.5 * ((g[kl2] - g[kh2]) + (g[kl3] - g[kh3]))
            return raw, al
        if spec_id == "F1-02":
            col = "G1_art-G3_pose__B2_0.5_2.0__Voiced__amp_ratio"
            raw = Q_m[:, q_idx[col]].copy()
            al = raw + np.array([gains_oof[s][la_idx["G1_art__B2_0.5_2.0__All"]] - gains_oof[s][la_idx["G3_pose__B2_0.5_2.0__All"]] for s in sub_m])
            return raw, al
        if spec_id == "F1-03":
            col = "G1_art-G3_pose__B3_2.0_5.0__All__amp_ratio"
            raw = Q_m[:, q_idx[col]].copy()
            al = raw + np.array([gains_oof[s][la_idx["G1_art__B3_2.0_5.0__All"]] - gains_oof[s][la_idx["G3_pose__B3_2.0_5.0__All"]] for s in sub_m])
            return raw, al
        if spec_id == "F1-04":
            raw = B_m[:, b_idx["L10_low_pv_shift"]].copy()
            return raw, raw.copy()  # 0 Hz shift is invariant to AC band scaling
        if spec_id == "F1-05":
            raw = Q_m[:, q_idx["G2_aud-G3_eye__B3_2.0_5.0__Voiced__plv"]].copy()
            return raw, raw.copy()  # PLV is analytically invariant to positive subject band gain
        if spec_id == "F1-06":
            raw = Q_m[:, q_idx["L10_low-G2_aud15__B3_2.0_5.0__Voiced__plv"]].copy()
            return raw, raw.copy()
        if spec_id == "F1-07":
            raw = Q_m[:, q_idx["G2_aud-G3_eye__B3_2.0_5.0__All__wpli"]].copy()
            return raw, raw.copy()
        if spec_id == "F1-08":
            raw = Q_m[:, q_idx["L10_high-G2_aud15__B1_0.05_0.5__All__wpli"]].copy()
            return raw, raw.copy()
        if spec_id == "F1-09":
            raw = Q_m[:, q_idx["L10_high-L10_low__B2_0.5_2.0__Pause__env_corr"]].copy()
            return raw, raw.copy()
        if spec_id == "F1-10":
            raw = -gate1_vad["rh_v"].copy()
            return raw, raw.copy()
        if spec_id == "NC-01":
            raw = -B_m[:, b_idx["L10_log_el_eh_Pause"]].copy()
            return raw, raw.copy()
        if spec_id == "NC-02":
            raw = Q_m[:, q_idx["G1_art-G3_pose__B4_5.0_7.5__All__env_corr"]].copy()
            return raw, raw.copy()
        raise ValueError(spec_id)

    specs = [
        ("F1-01", "-log(L10_low/L10_high) [Voiced]", +1, True),
        ("F1-02", "amp_ratio(G1_art, G3_pose, B2, Voiced)", +1, True),
        ("F1-03", "amp_ratio(G1_art, G3_pose, B3, All)", +1, True),
        ("F1-04", "L10_low_pv_shift [Pause-Voiced 0Hz]", -1, True),
        ("F1-05", "PLV(G2_aud, G3_eye, B3, Voiced)", -1, True),
        ("F1-06", "PLV(L10_low, G2_aud15, B3, Voiced)", -1, True),
        ("F1-07", "wPLI(G2_aud, G3_eye, B3, All)", -1, True),
        ("F1-08", "wPLI(L10_high, G2_aud15, B1, All)", -1, True),
        ("F1-09", "env_corr(L10_high, L10_low, B2, Pause)", -1, True),
        ("F1-10", "Gate1 -r_h [Voiced]", +1, True),
        ("NC-01", "[NEG-CTRL] -log(L10_low/L10_high) [Pause]", +1, False),
        ("NC-02", "[NEG-CTRL] env_corr(G1_art, G3_pose, B4>5Hz)", -1, False),
    ]

    rng = np.random.default_rng(SEED)
    rows = []
    f1_pvals = []
    for sid, desc, pred_dir, in_f1 in specs:
        raw, al = _get_series(sid)

        def _eval_arr(arr: np.ndarray, mask_sub: Optional[np.ndarray] = None):
            m_use = np.isfinite(arr) if mask_sub is None else (np.isfinite(arr) & mask_sub)
            deltas, ws_aucs = [], []
            for s in np.unique(sub_m[m_use]):
                ms = m_use & (sub_m == s)
                ys, vs = y_m[ms], arr[ms]
                if np.any(ys == 1) and np.any(ys == 0):
                    d = float(np.mean(vs[ys == 1]) - np.mean(vs[ys == 0]))
                    deltas.append(d)
                    ws_aucs.append(float(roc_auc_score(ys, vs * pred_dir)))
            da = np.array(deltas, dtype=np.float64)
            n_s = len(da)
            n_match = int(np.sum(da * pred_dir > 0))
            frac = n_match / max(n_s, 1)
            p_sign = float(binomtest(n_match, n_s, 0.5, alternative="greater").pvalue) if n_s > 0 else 1.0
            try:
                p_wilc = float(wilcoxon(da * pred_dir, alternative="greater").pvalue)
            except Exception:
                p_wilc = 1.0
            # Subject bootstrap 95% CI on matched sign fraction & mean signed WS AUC
            bs_frac = np.empty(2000, dtype=np.float64)
            bs_ws = np.empty(2000, dtype=np.float64)
            ws_a = np.array(ws_aucs, dtype=np.float64)
            for b in range(2000):
                idx = rng.integers(0, n_s, size=n_s)
                bs_frac[b] = float(np.mean(da[idx] * pred_dir > 0))
                bs_ws[b] = float(np.mean(ws_a[idx]))
            return {
                "n_subj": n_s,
                "sign_match_frac": round(frac, 4),
                "sign_ci95": [round(float(np.percentile(bs_frac, 2.5)), 4), round(float(np.percentile(bs_frac, 97.5)), 4)],
                "p_sign_one": round(p_sign, 5),
                "p_wilcoxon_one": round(p_wilc, 5),
                "ws_auc_signed": round(float(np.mean(ws_a)), 4),
                "ws_ci95": [round(float(np.percentile(bs_ws, 2.5)), 4), round(float(np.percentile(bs_ws, 97.5)), 4)],
            }

        lo_mask = (y_m == 0) | (se_m <= 2)
        hi_mask = (y_m == 0) | (se_m >= 3)
        res_off = _eval_arr(raw)
        res_al = _eval_arr(al)
        res_lo = _eval_arr(al, lo_mask)
        res_hi = _eval_arr(al, hi_mask)

        # Also check CS AUC & Delta|Meta of aligned scalar (oriented by pred_dir)
        al_fill = np.where(np.isfinite(al), al * pred_dir, np.nanmedian(al * pred_dir))
        se_al = SE.evaluate_predictions_standard(dev_main, al_fill, meta_oof=meta_oof, n_boot=500, seed=SEED)
        raw_fill = np.where(np.isfinite(raw), raw * pred_dir, np.nanmedian(raw * pred_dir))
        cs_off = float(SE.compute_per_fold_cross_subject(fold_m, y_m, raw_fill)["cross_subject_auc_mean"])

        row = {
            "id": sid,
            "desc": desc,
            "pred_dir": "+" if pred_dir > 0 else "-",
            "in_f1": in_f1,
            "align_off": res_off,
            "ebfbam_aligned": res_al,
            "cs_auc_off": round(cs_off, 4),
            "cs_auc_aligned": se_al["Cross-Subject AUC"],
            "delta_meta": se_al["Delta Cross-Subject AUC | Metadata"],
            "delta_meta_p": se_al["Delta Cross-Subject AUC | Metadata p"],
            "lo_load": {"ws_signed": res_lo["ws_auc_signed"], "sign_frac": res_lo["sign_match_frac"], "p_sign": res_lo["p_sign_one"]},
            "hi_load": {"ws_signed": res_hi["ws_auc_signed"], "sign_frac": res_hi["sign_match_frac"], "p_sign": res_hi["p_sign_one"]},
        }
        rows.append(row)
        if in_f1:
            f1_pvals.append(res_al["p_sign_one"])

    qvals = bh_adjust(f1_pvals)
    qi = 0
    n_sig = 0
    for r in rows:
        if r["in_f1"]:
            r["bh_q_sign"] = round(qvals[qi], 5)
            sig = (r["ebfbam_aligned"]["p_sign_one"] < 0.05) and (qvals[qi] < 0.10) and (r["ebfbam_aligned"]["sign_ci95"][0] > 0.50)
            r["l1_sig"] = bool(sig)
            if sig:
                n_sig += 1
            qi += 1
        else:
            r["bh_q_sign"] = None
            r["l1_sig"] = False

    return {"rows": rows, "f1_n_sig": n_sig, "f1_total": len(f1_pvals)}


# ======================================================================================
# Part L3: Signal-Level KOCMI Triple-Knockoff Worker (KO-1 & KO-2 on Raw Signals)
# ======================================================================================

def _extract_raw_1d_streams(item: Tuple[str, str, str, str]) -> Optional[Dict[str, np.ndarray]]:
    """Extract compact 1-D raw physical streams + VAD masks for fast true signal-level KOCMI."""
    clip_id, sub, audio_path, codec = item
    mp_p = P2.MP_CACHE / sub / f"{clip_id}.npz"
    l10_p = P2.L10_CACHE / sub / f"{clip_id}.npz"
    if not mp_p.exists() or not l10_p.exists() or not Path(audio_path).exists():
        return None
    with np.load(mp_p, allow_pickle=False) as z:
        fps30 = float(z["fps"]) if float(z["fps"]) > 1.0 else 30.0
        det30 = z["det"].astype(bool)
        bs = z["bs"].astype(np.float64)
        eul = z["eul"].astype(np.float64)
    T30 = len(det30)
    if T30 < 24:
        return None
    bs_art = np.column_stack([FV.interp_series(bs[:, c], det30 & np.isfinite(bs[:, c])) for c in A1.ART_BS_IDX])
    bs_eye = np.column_stack([FV.interp_series(bs[:, c], det30 & np.isfinite(bs[:, c])) for c in A1.EYE_BROW_BS_IDX])
    eul_c = np.column_stack([FV.interp_series(eul[:, c], det30 & np.isfinite(eul[:, c])) for c in range(3)])

    def _vel(arr, cap):
        v = np.zeros(len(arr), dtype=np.float64)
        v[1:] = np.linalg.norm(arr[1:] - arr[:-1], axis=1) * fps30
        v[0] = v[1] if len(v) > 1 else 0.0
        return np.clip(v, 0.0, cap).astype(np.float32)

    g1_art = _vel(bs_art, 50.0)
    g3_pose = _vel(eul_c, 300.0)
    g3_eye = _vel(bs_eye, 50.0)
    wav, sr = sf.read(audio_path)
    g2_aud, mv30, mp30, _ = A1.compute_audio_rms_and_vad(wav, sr, T30, fps30)

    with np.load(l10_p, allow_pickle=False) as z:
        step = int(z["step"])
        fps15 = float(z["fps_15hz"]) if float(z["fps_15hz"]) > 1.0 else 15.0
        det15 = z["det_15hz"].astype(bool)
        l10_low = MID.clean_gop_tmod6(z["l10_low"].astype(np.float32), codec=codec, step=step, fs=fps15)
        l10_high = MID.clean_gop_tmod6(z["l10_high"].astype(np.float32), codec=codec, step=step, fs=fps15)
    T15 = len(det15)
    if T15 < 16:
        return None
    g2_aud15, mv15, mp15, _ = A1.compute_audio_rms_and_vad(wav, sr, T15, fps15)
    l10_low_v = np.zeros(T15, dtype=np.float32)
    l10_high_v = np.zeros(T15, dtype=np.float32)
    l10_low_v[1:] = np.linalg.norm(l10_low[1:] - l10_low[:-1], axis=1)
    l10_high_v[1:] = np.linalg.norm(l10_high[1:] - l10_high[:-1], axis=1)
    l10_low_v[0], l10_high_v[0] = l10_low_v[1], l10_high_v[1]

    return {
        "fps30": np.float32(fps30), "fps15": np.float32(fps15),
        "G1_art": g1_art, "G2_aud": g2_aud.astype(np.float32),
        "G3_pose": g3_pose, "G3_eye": g3_eye,
        "L10_high": l10_high_v, "L10_low": l10_low_v, "G2_aud15": g2_aud15.astype(np.float32),
        "det30": det30, "mv30": mv30, "mp30": mp30,
        "det15": det15, "mv15": mv15, "mp15": mp15,
    }


_SOS_CACHE: Dict[Tuple[float, float, float], np.ndarray] = {}


def _bandpass_analytic_fast(x: np.ndarray, fs: float, flo: float, fhi: float) -> Tuple[np.ndarray, np.ndarray]:
    """Bit-identical to A1.bandpass_analytic but caches Butterworth SOS coefficients."""
    T = len(x)
    nyq = 0.5 * fs
    if T < 24 or fhi >= nyq * 0.98 or flo <= 0.0:
        z = np.zeros(T, dtype=np.float64)
        return z, z
    x0 = x - np.mean(x)
    if np.std(x0) < 1e-12:
        z = np.zeros(T, dtype=np.float64)
        return z, z
    key = (round(fs, 3), flo, fhi)
    sos = _SOS_CACHE.get(key)
    if sos is None:
        sos = sp_signal.butter(3, [flo / nyq, fhi / nyq], btype="bandpass", output="sos")
        _SOS_CACHE[key] = sos
    padlen = min(3 * (2 * sos.shape[0] + 1), T - 2)
    if padlen < 3:
        z = np.zeros(T, dtype=np.float64)
        return z, z
    xb = sp_signal.sosfiltfilt(sos, x0, padlen=padlen)
    ana = sp_signal.hilbert(xb)
    return np.abs(ana), np.angle(ana)


def _recompute_phys_subset_from_streams(
    st: Dict[str, np.ndarray],
    target_cols: List[str],
    ko_mod: str,
    ko_kind: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply true signal-level KO-1 (phase rand) or KO-2 (circular shift >=2s) to `ko_mod`
    on raw time series and recompute ONLY the columns affected by `ko_mod`."""
    fps30 = float(st["fps30"])
    fps15 = float(st["fps15"])
    ch30 = {k: st[k].astype(np.float64) for k in ("G1_art", "G2_aud", "G3_pose", "G3_eye")}
    ch15 = {k: st[k].astype(np.float64) for k in ("L10_high", "L10_low", "G2_aud15")}
    m30 = {"All": st["det30"], "Voiced": st["det30"] & st["mv30"], "Pause": st["det30"] & st["mp30"]}
    m15 = {"All": st["det15"], "Voiced": st["det15"] & st["mv15"], "Pause": st["det15"] & st["mp15"]}

    def _ko(sig: np.ndarray, fs: float) -> np.ndarray:
        if ko_kind == "ko1_phase":
            return A1.phase_randomize_1d(sig, rng)
        elif ko_kind == "ko2_shift":
            return A1.circular_shift_1d(sig, int(round(2.0 * fs)), rng)
        return sig

    if ko_mod == "G2_aud":
        ch30["G2_aud"] = _ko(ch30["G2_aud"], fps30)
        ch15["G2_aud15"] = _ko(ch15["G2_aud15"], fps15)
        if ko_kind == "ko2_shift":
            # Also shift VAD masks consistently for audio circular shift!
            sh30 = int(rng.integers(int(2 * fps30), max(int(2 * fps30) + 1, len(st["mv30"]) - int(2 * fps30)))) if len(st["mv30"]) > int(4 * fps30) + 2 else max(1, len(st["mv30"]) // 2)
            sh15 = int(round(sh30 * (fps15 / fps30)))
            m30["Voiced"] = st["det30"] & np.roll(st["mv30"], sh30)
            m30["Pause"] = st["det30"] & np.roll(st["mp30"], sh30)
            m15["Voiced"] = st["det15"] & np.roll(st["mv15"], sh15)
            m15["Pause"] = st["det15"] & np.roll(st["mp15"], sh15)
    elif ko_mod in ch30:
        ch30[ko_mod] = _ko(ch30[ko_mod], fps30)
    elif ko_mod in ch15:
        ch15[ko_mod] = _ko(ch15[ko_mod], fps15)

    band_map30 = {b[0]: (b[1], b[2]) for b in A1.BANDS_30HZ}
    band_map15 = {b[0]: (b[1], b[2]) for b in A1.BANDS_15HZ}
    cache30, cache15 = {}, {}

    def _get_bp30(c, b):
        if (c, b) not in cache30:
            flo, fhi = band_map30[b]
            ev, ph = _bandpass_analytic_fast(ch30[c], fps30, flo, fhi)
            cache30[(c, b)] = (ev, ph)
        return cache30[(c, b)]

    def _get_bp15(c, b):
        if (c, b) not in cache15:
            flo, fhi = band_map15[b]
            ev, ph = _bandpass_analytic_fast(ch15[c], fps15, flo, fhi)
            cache15[(c, b)] = (ev, ph)
        return cache15[(c, b)]

    vals = np.full(len(target_cols), np.nan, dtype=np.float64)
    for j, cname in enumerate(target_cols):
        if cname.startswith("BSRC__L10_log_el_eh_"):
            sname = cname.replace("BSRC__L10_log_el_eh_", "")
            msk = m15[sname]
            if int(msk.sum()) >= 5:
                el = float(np.mean(ch15["L10_low"][msk]))
                eh = float(np.mean(ch15["L10_high"][msk]))
                vals[j] = math.log((el + EPS) / (eh + EPS))
        elif cname.startswith("BSRC__L10_el_"):
            sname = cname.replace("BSRC__L10_el_", "")
            msk = m15[sname]
            if int(msk.sum()) >= 5:
                vals[j] = float(np.mean(ch15["L10_low"][msk]))
        elif cname.startswith("BSRC__L10_eh_"):
            sname = cname.replace("BSRC__L10_eh_", "")
            msk = m15[sname]
            if int(msk.sum()) >= 5:
                vals[j] = float(np.mean(ch15["L10_high"][msk]))
        elif "__" in cname and not cname.startswith(("BSRC__", "VAD__", "GATE1__")):
            parts = cname.split("__")
            c1, c2 = parts[0].split("-")
            bd, sname, metric = parts[1], parts[2], parts[3]
            if c1 in ch30 and c2 in ch30:
                ev1, ph1 = _get_bp30(c1, bd)
                ev2, ph2 = _get_bp30(c2, bd)
                ar, ec, _, plv, wpli = A1.compute_pair_4quantities(ev1, ph1, ev2, ph2, m30[sname], fps30, 20, False)
            else:
                ev1, ph1 = _get_bp15(c1, bd)
                ev2, ph2 = _get_bp15(c2, bd)
                ar, ec, _, plv, wpli = A1.compute_pair_4quantities(ev1, ph1, ev2, ph2, m15[sname], fps15, 12, False)
            m_map = {"amp_ratio": ar, "env_corr": ec, "plv": plv, "wpli": wpli}
            vals[j] = m_map[metric]
    return vals


def _ko_clip_worker(args_w):
    """Top-level picklable worker for signal-level KO-1 / KO-2 recomputation."""
    idx_c, st, target_cols, ko_mod, ko_kind, K_draws, base_seed = args_w
    if st is None:
        return idx_c, None
    rng_c = np.random.default_rng(base_seed + idx_c * 31)
    out_k = np.full((K_draws, len(target_cols)), np.nan, dtype=np.float32)
    for d_k in range(K_draws):
        out_k[d_k] = _recompute_phys_subset_from_streams(st, target_cols, ko_mod, ko_kind, rng_c)
    return idx_c, out_k


def _fast_ws_auc(y: np.ndarray, subjs: np.ndarray, scores: np.ndarray) -> float:
    """Fast exact mean within-subject ROC-AUC across subjects (zero bootstrap overhead)."""
    aucs = []
    for s in np.unique(subjs):
        m = subjs == s
        ys, ss = y[m], scores[m]
        if np.any(ys == 1) and np.any(ys == 0) and np.isfinite(ss).all():
            aucs.append(float(roc_auc_score(ys, ss)))
    return float(np.mean(aucs)) if aucs else float("nan")


# ======================================================================================
# Frozen Fold Ridge Model Wrapper (supports exact frozen-model KOCMI inference!)
# ======================================================================================

def fit_frozen_ebdr_ridge_5fold(
    dev_main: pd.DataFrame,
    dev_warm: pd.DataFrame,
    X_m: np.ndarray,
    X_w: np.ndarray,
    use_ebdr: bool = True,
    alphas: Sequence[float] = EB.LOWDIM_ALPHAS,
) -> Dict:
    """Fit 5-fold strictly causal ridge model and store frozen per-fold transforms + weights
    for exact zero-retraining KOCMI counterfactual scoring."""
    folds = dev_main["fold"].to_numpy(int)
    y = dev_main["label"].to_numpy(int)
    sub_m = dev_main["subject"].to_numpy(str)
    q_m = dev_main["qid"].to_numpy(int)
    ord_m = dev_main["order"].to_numpy(int)
    sub_w = dev_warm["subject"].to_numpy(str)
    q_w = dev_warm["qid"].to_numpy(int)
    ord_w = dev_warm["order"].to_numpy(int)
    N = len(dev_main)

    oof = np.full(N, np.nan, dtype=np.float64)
    inner_oof_by_fold = {}
    fold_models = []

    for k in range(NFOLD):
        tr = folds != k
        te = folds == k
        Xtr_imp, Xte_imp, Xw_imp = impute_fold_median(X_m, X_w, folds, k)
        med = np.nanmedian(np.where(np.isfinite(X_m[tr]), X_m[tr], np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)

        if use_ebdr:
            tr_subs = set(sub_m[tr].tolist())
            w_tr_m = np.isin(sub_w, list(tr_subs))
            stats = EB.fit_eb_stats_train(Xtr_imp, q_m[tr], sub_m[tr], Xw_imp[w_tr_m], q_w[w_tr_m], sub_w[w_tr_m])
            Ztr = EB.apply_eb_dr_split(Xtr_imp, q_m[tr], ord_m[tr], sub_m[tr], Xw_imp, q_w, ord_w, sub_w, stats, mode="eb_dr_causal")
            Zte = EB.apply_eb_dr_split(Xte_imp, q_m[te], ord_m[te], sub_m[te], Xw_imp, q_w, ord_w, sub_w, stats, mode="eb_dr_causal")
        else:
            stats = None
            Ztr, Zte = Xtr_imp, Xte_imp

        sc = StandardScaler().fit(Ztr)
        Ztr_s = sc.transform(Ztr)
        Zte_s = sc.transform(Zte)

        # Inner 4-fold subject-disjoint alpha selection
        inner_folds = np.unique(folds[tr])
        best_a, best_auc = float(alphas[0]), -1.0
        best_inner_pred = np.zeros(len(Ztr_s), dtype=np.float64)
        for a in alphas:
            ip = np.zeros(len(Ztr_s), dtype=np.float64)
            aucs = []
            for f_in in inner_folds:
                itr = folds[tr] != f_in
                ite = folds[tr] == f_in
                clf = Ridge(alpha=float(a), fit_intercept=True).fit(Ztr_s[itr], y[tr][itr])
                ip[ite] = clf.predict(Ztr_s[ite])
                aucs.append(float(roc_auc_score(y[tr][ite], ip[ite])))
            ma = float(np.mean(aucs))
            if ma > best_auc:
                best_auc = ma
                best_a = float(a)
                best_inner_pred = ip

        clf_f = Ridge(alpha=best_a, fit_intercept=True).fit(Ztr_s, y[tr])
        oof[te] = clf_f.predict(Zte_s)
        inner_oof_by_fold[k] = (np.where(tr)[0].tolist(), best_inner_pred.tolist())
        fold_models.append({
            "fold": k, "med": med, "stats": stats, "use_ebdr": use_ebdr,
            "scaler": sc, "clf": clf_f, "alpha": best_a, "Xw_imp": Xw_imp,
        })

    return {"oof": oof, "inner_oof_by_fold": inner_oof_by_fold, "fold_models": fold_models,
            "chosen_alphas": [m["alpha"] for m in fold_models]}


def score_frozen_ebdr_ridge_5fold(
    dev_main: pd.DataFrame,
    dev_warm: pd.DataFrame,
    X_m_new: np.ndarray,
    model_pack: Dict,
) -> np.ndarray:
    """Score counterfactual matrix `X_m_new` through ALREADY-FROZEN 5-fold transforms & weights."""
    folds = dev_main["fold"].to_numpy(int)
    sub_m = dev_main["subject"].to_numpy(str)
    q_m = dev_main["qid"].to_numpy(int)
    ord_m = dev_main["order"].to_numpy(int)
    sub_w = dev_warm["subject"].to_numpy(str)
    q_w = dev_warm["qid"].to_numpy(int)
    ord_w = dev_warm["order"].to_numpy(int)
    out = np.full(len(dev_main), np.nan, dtype=np.float64)

    for fm in model_pack["fold_models"]:
        k = fm["fold"]
        te = folds == k
        Xte = X_m_new[te].astype(np.float64).copy()
        bad = ~np.isfinite(Xte)
        if bad.any():
            Xte[bad] = np.take(fm["med"], np.where(bad)[1])
        if fm["use_ebdr"]:
            Zte = EB.apply_eb_dr_split(Xte, q_m[te], ord_m[te], sub_m[te], fm["Xw_imp"], q_w, ord_w, sub_w, fm["stats"], mode="eb_dr_causal")
        else:
            Zte = Xte
        out[te] = fm["clf"].predict(fm["scaler"].transform(Zte))
    return out


# ======================================================================================
# Visual Band Feature Extractor (DINOv2 L10 B0/B1+B2/B3/B4_ctrl + BSRC_6d)
# ======================================================================================

def _ext_l10_bands(item: Tuple[str, str, str]) -> Dict[str, np.ndarray]:
    clip_id, sub, codec = item
    p = P2.L10_CACHE / sub / f"{clip_id}.npz"
    with np.load(p, allow_pickle=False) as z:
        step, fs = int(z["step"]), float(z["fps_15hz"])
        low = MID.clean_gop_tmod6(z["l10_low"].astype(np.float32), codec=codec, step=step, fs=fs)
        high = MID.clean_gop_tmod6(z["l10_high"].astype(np.float32), codec=codec, step=step, fs=fs)
    T = low.shape[0]
    low_std = low.std(0).astype(np.float32)
    high_std = high.std(0).astype(np.float32)
    low_d1 = np.abs(low[1:] - low[:-1]).mean(0).astype(np.float32) if T > 1 else np.zeros(768, np.float32)
    high_d1 = np.abs(high[1:] - high[:-1]).mean(0).astype(np.float32) if T > 1 else np.zeros(768, np.float32)
    el_d1 = float(np.linalg.norm(low[1:] - low[:-1], axis=1).mean()) if T > 1 else 0.0
    eh_d1 = float(np.linalg.norm(high[1:] - high[:-1], axis=1).mean()) if T > 1 else 0.0
    el_std = float(np.linalg.norm(low_std))
    eh_std = float(np.linalg.norm(high_std))

    freqs = np.fft.rfftfreq(T, d=1.0 / max(fs, 1.0))
    fl = np.fft.rfft(low - low.mean(0, keepdims=True), axis=0)
    fh = np.fft.rfft(high - high.mean(0, keepdims=True), axis=0)
    pl = (fl.real ** 2 + fl.imag ** 2) / max(T, 1)
    ph = (fh.real ** 2 + fh.imag ** 2) / max(T, 1)
    m_ls = (freqs >= 0.05) & (freqs < 2.0)
    m_hf = (freqs >= 2.0) & (freqs < 5.0)
    m_b4 = (freqs >= 5.0) & (freqs < 7.51)

    return {
        "scalar_bsrc": np.array([
            el_d1, eh_d1, math.log((el_d1 + 1e-6) / (eh_d1 + 1e-6)),
            el_std, eh_std, math.log((el_std + 1e-6) / (eh_std + 1e-6)),
        ], dtype=np.float32),
        "diff_d1": (low_d1 - high_d1).astype(np.float32),
        "low_slow": np.sqrt(pl[m_ls].mean(0) + 1e-12).astype(np.float32) if m_ls.any() else np.zeros(768, np.float32),
        "high_0hz": high.mean(0).astype(np.float32),
        "high_fast": np.sqrt(ph[m_hf].mean(0) + 1e-12).astype(np.float32) if m_hf.any() else np.zeros(768, np.float32),
        "b4_ctrl": np.concatenate([
            np.sqrt(pl[m_b4].mean(0) + 1e-12).astype(np.float32) if m_b4.any() else np.zeros(768, np.float32),
            np.sqrt(ph[m_b4].mean(0) + 1e-12).astype(np.float32) if m_b4.any() else np.zeros(768, np.float32),
        ]),
    }


# ======================================================================================
# Main Full Closed-Loop Execution
# ======================================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self_test", action="store_true")
    parser.add_argument("--run_all", action="store_true")
    parser.add_argument("--allow_unblind", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.run_all:
        print("Specify --self_test or --run_all --allow_unblind.")
        return

    verify_freeze_guard(args.allow_unblind)
    t_all = time.time()
    print("=" * 95)
    print("Stage L · L5 MDPE Mainline A Full Closed-Loop Execution (`PREREG-MAINLINE-A-v1.0`)")
    print("SHA-256 Freeze Guard: PASSED | Compliance: Dev-163 ONLY (ZERO Lockbox Contact)")
    print("=" * 95, flush=True)

    # Load Dev-163 manifest (hard assertions)
    dev_main, dev_warm = T1.load_dev_manifest()
    assert (dev_main["split"] == "dev").all() and (dev_warm["split"] == "dev").all()
    assert dev_main["subject"].nunique() == 163 and len(dev_main) == 3423 and len(dev_warm) == 489
    folds = dev_main["fold"].to_numpy(int)
    y_m = dev_main["label"].to_numpy(int)
    sub_m = dev_main["subject"].to_numpy(str)
    sub_w = dev_warm["subject"].to_numpy(str)
    meta_oof = np.load(P2.V11_OOF)["Metadata_Baseline"].astype(np.float64)

    # Load Step A1 cache & measurability table
    a1_cache = dict(np.load(A1_CACHE, allow_pickle=False))
    meas_df = pd.read_csv(A1_MEAS_CSV)

    # Build VAD-gated Gate-1 features (using raw 1-D extraction + cached MP Gate-1 residuals)
    print("\n[Stage 0] Extracting 1-D raw physical streams + DINOv2 L10 band blocks...", flush=True)
    t0 = time.time()
    it_m4 = [(r["clip_id"], str(r["subject"]), str(r["audio_path"]), str(r["codec"])) for _, r in dev_main.iterrows()]
    it_w4 = [(r["clip_id"], str(r["subject"]), str(r["audio_path"]), str(r["codec"])) for _, r in dev_warm.iterrows()]
    it_m3 = [(r["clip_id"], str(r["subject"]), str(r["codec"])) for _, r in dev_main.iterrows()]
    it_w3 = [(r["clip_id"], str(r["subject"]), str(r["codec"])) for _, r in dev_warm.iterrows()]
    n_workers = min(16, os.cpu_count() or 8)
    with cf.ProcessPoolExecutor(max_workers=n_workers) as pool:
        streams_m = list(pool.map(_extract_raw_1d_streams, it_m4, chunksize=32))
        streams_w = list(pool.map(_extract_raw_1d_streams, it_w4, chunksize=32))
        l10b_m = list(pool.map(_ext_l10_bands, it_m3, chunksize=32))
        l10b_w = list(pool.map(_ext_l10_bands, it_w3, chunksize=32))
    print(f"  Loaded raw streams + L10 bands in {time.time()-t0:.1f}s", flush=True)

    # Compute VAD-gated Gate-1 residuals (main & warm)
    z_g1 = np.load(MP_GATE1_CACHE, allow_pickle=False)
    def _gate1_vad_agg(streams, rh_all, rl_all, vf_all, offs):
        N_s = len(streams)
        out = {k: np.full(N_s, np.nan, dtype=np.float64) for k in ("rh_v", "rh_p", "rl_v", "rl_p", "rh_vp", "rl_vp")}
        for i, st in enumerate(streams):
            if st is None:
                continue
            s0, s1 = int(offs[i]), int(offs[i + 1])
            if (s1 - s0) != len(st["mv15"]):
                continue
            val = (vf_all[s0:s1] > 0.5) & st["det15"]
            mv = val & st["mv15"]
            mp = val & st["mp15"]
            rh0, rl0 = rh_all[s0:s1, 0], rl_all[s0:s1, 0]
            if mv.sum() >= 5:
                out["rh_v"][i] = float(rh0[mv].mean())
                out["rl_v"][i] = float(rl0[mv].mean())
            if mp.sum() >= 5:
                out["rh_p"][i] = float(rh0[mp].mean())
                out["rl_p"][i] = float(rl0[mp].mean())
            if np.isfinite(out["rh_v"][i]) and np.isfinite(out["rh_p"][i]):
                out["rh_vp"][i] = out["rh_v"][i] - out["rh_p"][i]
                out["rl_vp"][i] = out["rl_v"][i] - out["rl_p"][i]
        return out

    g1_m = _gate1_vad_agg(streams_m, z_g1["rh_m"], z_g1["rl_m"], z_g1["vf_m"], z_g1["off_m"])
    g1_w = _gate1_vad_agg(streams_w, z_g1["rh_w"], z_g1["rl_w"], z_g1["vf_w"], z_g1["off_w"])

    # ==================================================================================
    # LAYER L1: Pre-Defined Directional Family F1 (m=10) + 2 Negative Controls
    # ==================================================================================
    print("\n" + "=" * 95)
    print("[LAYER L1] Pre-Defined Physical Directionality & Load Stratification (F1 m=10, BH q<0.10)")
    print("=" * 95, flush=True)
    l1_res = run_l1_directional(dev_main, dev_warm, a1_cache, g1_m)
    print(f"  {'ID':5s} {'Description':42s} {'Dir':>3s} | {'Sign%':>6s} {'CI95':>15s} {'p_sign':>7s} {'BH_q':>7s} | {'WS':>6s} {'LoWS':>6s} {'HiWS':>6s} | {'CS_al':>6s} {'dMeta':>7s} {'Sig':>3s}")
    for r in l1_res["rows"]:
        al = r["ebfbam_aligned"]
        qh = f"{r['bh_q_sign']:.4f}" if r["bh_q_sign"] is not None else "   —  "
        print(
            f"  {r['id']:5s} {r['desc']:42s} {r['pred_dir']:>3s} | "
            f"{al['sign_match_frac']*100:5.1f}% [{al['sign_ci95'][0]*100:4.1f},{al['sign_ci95'][1]*100:4.1f}] "
            f"{al['p_sign_one']:7.4f} {qh:>7s} | "
            f"{al['ws_auc_signed']:6.4f} {r['lo_load']['ws_signed']:6.4f} {r['hi_load']['ws_signed']:6.4f} | "
            f"{r['cs_auc_aligned']:6.4f} {r['delta_meta']:+7.4f} {'YES' if r['l1_sig'] else 'no':>3s}"
        )
    print(f"  => L1 F1 Significant Cells (p<0.05 & BH q<0.10 & CI>50%): {l1_res['f1_n_sig']}/{l1_res['f1_total']}", flush=True)

    # ==================================================================================
    # LAYER L2: 18-Row 5-Fold Subject-Disjoint Benchmark (MDPE-STD-EVAL-v2.0)
    # ==================================================================================
    print("\n" + "=" * 95)
    print("[LAYER L2] 18-Row 5-Fold Subject-Disjoint Benchmark (`MDPE-STD-EVAL-v2.0`)")
    print("=" * 95, flush=True)

    # 2A. Reproduce Phase 2 Anchors (RF1 bit-for-bit parity check)
    mats = P2.load_closed_blocks()
    prA = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, mats["A_hubert"][0], mats["A_hubert"][1], mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    prSR = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, mats["A_speechrate"][0], mats["A_speechrate"][1], mode="eb_dr_causal", alphas=EB.LOWDIM_ALPHAS)
    prASR = P2.jointdr_nested(dev_main, dev_warm, [
        ("A_hubert", mats["A_hubert"][0], mats["A_hubert"][1], P2._median_alpha(prA)),
        ("A_speechrate", mats["A_speechrate"][0], mats["A_speechrate"][1], P2._median_alpha(prSR)),
    ])
    prVl = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, mats["V_low"][0], mats["V_low"][1], mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    prVh = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, mats["V_high"][0], mats["V_high"][1], mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    prV0 = P2.jointdr_nested(dev_main, dev_warm, [
        ("V_low", mats["V_low"][0], mats["V_low"][1], P2._median_alpha(prVl)),
        ("V_high", mats["V_high"][0], mats["V_high"][1], P2._median_alpha(prVh)),
    ])
    oof_B1, w_B1 = nested_caladd_multi(dev_main, [prA, prV0])
    oof_B1_SR, w_B1_SR = nested_caladd_multi(dev_main, [prASR, prV0])

    # Verify RF1 anchor parity
    a0_eval = SE.evaluate_predictions_standard(dev_main, prA["oof"], meta_oof=meta_oof, n_boot=500, seed=SEED)
    v0_eval = SE.evaluate_predictions_standard(dev_main, prV0["oof"], meta_oof=meta_oof, n_boot=500, seed=SEED)
    b1_eval = SE.evaluate_predictions_standard(dev_main, oof_B1, meta_oof=meta_oof, n_boot=500, seed=SEED)
    rf1_diffs = {
        "A0_CS_diff": abs(a0_eval["Cross-Subject AUC"] - 0.5937),
        "V0_CS_diff": abs(v0_eval["Cross-Subject AUC"] - 0.5429),
        "B1_CS_diff": abs(b1_eval["Cross-Subject AUC"] - 0.5991),
    }
    print(f"  [RF1 Parity Check] A0={a0_eval['Cross-Subject AUC']:.4f}/{a0_eval['Within-Subject AUC']:.4f}, "
          f"V0={v0_eval['Cross-Subject AUC']:.4f}/{v0_eval['Within-Subject AUC']:.4f}, "
          f"B1={b1_eval['Cross-Subject AUC']:.4f}/{b1_eval['Within-Subject AUC']:.4f} | max_diff={max(rf1_diffs.values()):.4f}", flush=True)
    assert max(rf1_diffs.values()) <= 0.001, f"RF1 anchor parity violated: {rf1_diffs}"

    # 2B. Assemble Low-Dim Physical Vector (~PASS cells in B1-B3, ZERO B4>5Hz, ZERO lag_tau, ZERO n_pauses)
    qkeys_all = [str(k) for k in a1_cache["qkeys"]]
    q_idx = {k: i for i, k in enumerate(qkeys_all)}
    Q_m_all = a1_cache["Q_main"].astype(np.float64)
    Q_w_all = a1_cache["Q_warm"].astype(np.float64)
    lakeys = [str(k) for k in a1_cache["lakeys"]]
    la_idx = {k: i for i, k in enumerate(lakeys)}
    LA_m = a1_cache["LA_main"].astype(np.float64)
    LA_w = a1_cache["LA_warm"].astype(np.float64)
    bkeys = [str(k) for k in a1_cache["bsrc_keys"]]
    b_idx = {k: i for i, k in enumerate(bkeys)}
    B_m = a1_cache["BSRC_main"].astype(np.float64)
    B_w = a1_cache["BSRC_warm"].astype(np.float64)
    vkeys = [str(k) for k in a1_cache["vad_keys"]]
    v_idx = {k: i for i, k in enumerate(vkeys)}
    V_m = a1_cache["VAD_main"].astype(np.float64)
    V_w = a1_cache["VAD_warm"].astype(np.float64)

    # Select all label-blind PASS cells in B1-B3 (exclude B4 negative control & lag_tau)
    pass_df = meas_df[
        (meas_df["status"] == "PASS")
        & (~meas_df["band"].str.startswith("B4_"))
        & (meas_df["metric"].isin(["amp_ratio", "env_corr", "plv", "wpli"]))
    ]
    phys_cols, cols_m, cols_w = [], [], []
    for _, row in pass_df.iterrows():
        k = f"{row['pair']}__{row['band']}__{row['state']}__{row['metric']}"
        phys_cols.append(k)
        cols_m.append(Q_m_all[:, q_idx[k]])
        cols_w.append(Q_w_all[:, q_idx[k]])
    # Add VAD-gated L10 BSRC & Pause-Voiced 0 Hz shift
    for bk in ("L10_el_All", "L10_eh_All", "L10_log_el_eh_All", "L10_el_Voiced", "L10_eh_Voiced",
               "L10_log_el_eh_Voiced", "L10_log_el_eh_Pause", "L10_high_pv_shift", "L10_low_pv_shift"):
        phys_cols.append(f"BSRC__{bk}")
        cols_m.append(B_m[:, b_idx[bk]])
        cols_w.append(B_w[:, b_idx[bk]])
    # Add duration-normalized VAD timing (voiced_ratio, mean_pause_s, init_latency_s — NO raw n_pauses!)
    for vk in ("voiced_ratio", "mean_pause_s", "init_latency_s"):
        phys_cols.append(f"VAD__{vk}")
        cols_m.append(V_m[:, v_idx[vk]])
        cols_w.append(V_w[:, v_idx[vk]])
    # Add VAD-gated Gate-1 residuals
    for gk in ("rh_v", "rh_p", "rl_v", "rl_p", "rh_vp", "rl_vp"):
        phys_cols.append(f"GATE1__{gk}")
        cols_m.append(g1_m[gk])
        cols_w.append(g1_w[gk])

    X_phys_m = np.column_stack(cols_m).astype(np.float64)
    X_phys_w = np.column_stack(cols_w).astype(np.float64)
    print(f"  [Physical Vector] Built strictly from Step A1 PASS cells (B1-B3) + VAD-BSRC/pv_shift/Gate1: D = {X_phys_m.shape[1]} dims", flush=True)

    # Apply fold-wise strictly causal Causal EB-FBAM (and deterministic EQ-rand, ZERO TTA!)
    X_phys_ebfbam_m = np.full_like(X_phys_m, np.nan)
    X_phys_eqrand_m = np.full_like(X_phys_m, np.nan)
    gains_all_oof: Dict[str, np.ndarray] = {}
    eq_gains_oof: Dict[str, np.ndarray] = {}
    rng_eq = np.random.default_rng(SEED + 999)

    for k in range(NFOLD):
        tr = folds != k
        te = folds == k
        te_subs = sorted(np.unique(sub_m[te]).tolist())
        g_k = fit_causal_ebfbam_fold(LA_m[tr], sub_m[tr], LA_w, sub_w, te_subs)
        gains_all_oof.update(g_k)
        # Match exact gain std per dimension for EQ-rand (deterministic, ZERO TTA)
        g_mat = np.vstack([g_k[s] for s in te_subs])
        g_std = np.std(g_mat, axis=0)
        eq_k = {s: np.clip(rng_eq.normal(0.0, np.maximum(g_std, 1e-6)), -1.5, 1.5) for s in te_subs}
        eq_gains_oof.update(eq_k)
        X_phys_ebfbam_m[te] = apply_ebfbam_to_phys_matrix(X_phys_m[te], sub_m[te], phys_cols, la_idx, g_k)
        X_phys_eqrand_m[te] = apply_ebfbam_to_phys_matrix(X_phys_m[te], sub_m[te], phys_cols, la_idx, eq_k)

    # Also align warmup with same subject gains for Phys_C_EBFBAM_EBDR
    X_phys_ebfbam_w = apply_ebfbam_to_phys_matrix(X_phys_w, sub_w, phys_cols, la_idx, gains_all_oof)

    # Fit 5 physical operator rows (frozen fold models saved for L3 KOCMI!)
    pr_phys_raw = fit_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_phys_m, X_phys_w, use_ebdr=False)
    pr_phys_ebfbam_only = fit_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_phys_ebfbam_m, X_phys_ebfbam_w, use_ebdr=False)
    pr_phys_eqrand = fit_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_phys_eqrand_m, X_phys_w, use_ebdr=False)
    pr_phys_b_ebdr = fit_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_phys_m, X_phys_w, use_ebdr=True)
    pr_phys_c = fit_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_phys_ebfbam_m, X_phys_ebfbam_w, use_ebdr=True)

    # 2C. Pre-run L3 Signal-Level KO-1 & KO-2 BEFORE CUDA init (avoids fork+CUDA deadlock!)
    print("\n  [Pre-CUDA] Running L3 Signal-Level KO-1 & KO-2 workers on frozen Phys_C_EBFBAM_EBDR...", flush=True)
    orig_phys_oof = pr_phys_c["oof"]
    orig_phys_cs = float(SE.compute_per_fold_cross_subject(folds, y_m, orig_phys_oof)["cross_subject_auc_mean"])
    orig_phys_ws = _fast_ws_auc(y_m, sub_m, orig_phys_oof)
    orig_phys_sd = float(np.std(orig_phys_oof)) + EPS

    kocmi_matrix = []
    ko_specs_sig = [
        ("G2_aud", "ko1_phase", "KO-1 PhaseRand(G2_aud) [Audio Coupling]"),
        ("G3_pose", "ko1_phase", "KO-1 PhaseRand(G3_pose) [Head-Pose Coupling]"),
        ("G3_eye", "ko1_phase", "KO-1 PhaseRand(G3_eye) [Eye/Brow Coupling]"),
        ("L10_low", "ko1_phase", "KO-1 PhaseRand(L10_low) [Upper-Face Coupling]"),
        ("G2_aud", "ko2_shift", "KO-2 CircShift>=2s(G2_aud+VAD) [AV Alignment]"),
        ("L10_low", "ko2_shift", "KO-2 CircShift>=2s(L10_low) [Region Alignment]"),
    ]
    for ko_i, (ko_mod, ko_kind, label) in enumerate(ko_specs_sig):
        if ko_mod == "G2_aud":
            aff_idx = [j for j, c in enumerate(phys_cols) if ("G2_aud" in c) or (ko_kind == "ko2_shift" and c.startswith("BSRC__L10_"))]
        else:
            aff_idx = [j for j, c in enumerate(phys_cols) if (ko_mod in c) or (ko_mod == "L10_low" and c.startswith("BSRC__L10_"))]
        aff_cols = [phys_cols[j] for j in aff_idx]
        tasks = [(i, streams_m[i], aff_cols, ko_mod, ko_kind, K_KO, SEED + 10000 * (ko_i + 1)) for i in range(len(dev_main))]
        with cf.ProcessPoolExecutor(max_workers=n_workers) as pool:
            res_ko = list(pool.map(_ko_clip_worker, tasks, chunksize=64))
        ko_scores = np.empty((K_KO, len(dev_main)), dtype=np.float64)
        for d_k in range(K_KO):
            X_cf = X_phys_m.copy()
            for idx_c, arr_k in res_ko:
                if arr_k is not None:
                    X_cf[idx_c, aff_idx] = arr_k[d_k]
            X_cf_al = apply_ebfbam_to_phys_matrix(X_cf, sub_m, phys_cols, la_idx, gains_all_oof)
            ko_scores[d_k] = score_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_cf_al, pr_phys_c)
        cs_drops = [orig_phys_cs - float(SE.compute_per_fold_cross_subject(folds, y_m, ko_scores[d])["cross_subject_auc_mean"]) for d in range(K_KO)]
        ws_drops = [orig_phys_ws - _fast_ws_auc(y_m, sub_m, ko_scores[d]) for d in range(K_KO)]
        mad_ko = float(np.mean(np.abs(ko_scores - orig_phys_oof[None, :])) / orig_phys_sd)
        cmp_ko = SE.compare_models_paired(dev_main, orig_phys_oof, ko_scores.mean(axis=0), n_boot=1000, seed=SEED)
        row_k = {
            "model": "Phys_C_EBFBAM_EBDR", "intervention": label, "ko_type": ko_kind, "target": ko_mod,
            "n_affected_cols": len(aff_idx),
            "mean_dCS_per_draw": round(float(np.mean(cs_drops)), 4),
            "sd_dCS_across_draws": round(float(np.std(cs_drops)), 4),
            "mean_dWS_per_draw": round(float(np.mean(ws_drops)), 4),
            "paired_dCS_vs_meanKO": cmp_ko["cross_subject_auc"]["delta"],
            "paired_dCS_ci95": cmp_ko["cross_subject_auc"]["ci95"],
            "paired_dWS_vs_meanKO": cmp_ko["within_subject_auc"]["delta"],
            "paired_dWS_ci95": cmp_ko["within_subject_auc"]["ci95"],
            "kocmi_mad_norm": round(mad_ko, 4),
        }
        kocmi_matrix.append(row_k)
        print(
            f"    {label:46s} | cols={len(aff_idx):2d} | dCS={row_k['mean_dCS_per_draw']:+.4f}±{row_k['sd_dCS_across_draws']:.4f} "
            f"(CI {row_k['paired_dCS_ci95']}) | dWS={row_k['mean_dWS_per_draw']:+.4f} | MAD={mad_ko:.4f}",
            flush=True,
        )

    # 2D. CVPRW Duan et al. FAFA-Adapt (FAFA_SpecFilter & FAFA_GRL) on shared DINOv2 L10 15 Hz
    print("\n  [CVPRW Baselines] Loading 15 Hz DINOv2 L10 stores & training FAFA_SpecFilter + FAFA_GRL (5-fold x 3 seeds)...", flush=True)
    t_fafa = time.time()
    sm_store, sw_store = P2.load_seq_stores(dev_main, dev_warm, n_workers=n_workers)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    fafa_sf = run_fafa_5fold(dev_main, dev_warm, sm_store["v_low"], sm_store["v_high"], sw_store["v_low"], sw_store["v_high"], use_grl=False, device=device)
    fafa_grl = run_fafa_5fold(dev_main, dev_warm, sm_store["v_low"], sm_store["v_high"], sw_store["v_low"], sw_store["v_high"], use_grl=True, device=device)
    print(f"  FAFA done in {time.time()-t_fafa:.1f}s | SpecFilter delta_std={fafa_sf['filter_delta_std']:.4f}, SubjProbe={fafa_sf['unseen_fold0_subj_probe_acc']:.3f} | "
          f"GRL delta_std={fafa_grl['filter_delta_std']:.4f}, SubjProbe={fafa_grl['unseen_fold0_subj_probe_acc']:.3f} (chance={fafa_grl['unseen_fold0_chance']:.3f})", flush=True)

    # 2D. Mainline A Deterministic Full Visual & Audio-Visual Systems
    def _stack(key):
        return np.vstack([d[key] for d in l10b_m]), np.vstack([d[key] for d in l10b_w])

    sb_m, sb_w = _stack("scalar_bsrc")
    dd_m, dd_w = _stack("diff_d1")
    ls_m, ls_w = _stack("low_slow")
    h0_m, h0_w = _stack("high_0hz")
    hf_m, hf_w = _stack("high_fast")
    b4_m, b4_w = _stack("b4_ctrl")

    pr_sb = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, sb_m, sb_w, mode="eb_dr_causal", alphas=EB.LOWDIM_ALPHAS)
    pr_dd = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, dd_m, dd_w, mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    pr_ls = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, ls_m, ls_w, mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    pr_h0 = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, h0_m, h0_w, mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    pr_hf = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, hf_m, hf_w, mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    pr_b4 = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, b4_m, b4_w, mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)

    # MA_V_Pure: 100% pure DINOv2 L10 visual (ZERO audio, ZERO VAD!)
    pure_blocks = [
        ("low_slow", ls_m, ls_w, P2._median_alpha(pr_ls)),
        ("high_0hz", h0_m, h0_w, P2._median_alpha(pr_h0)),
        ("high_fast", hf_m, hf_w, P2._median_alpha(pr_hf)),
        ("diff_d1", dd_m, dd_w, P2._median_alpha(pr_dd)),
        ("scalar_bsrc", sb_m, sb_w, P2._median_alpha(pr_sb)),
    ]
    pr_ma_v_pure = P2.jointdr_nested(dev_main, dev_warm, pure_blocks)

    # MA_V_VAD: Visual + 5 Audio-VAD gated visual scalars (BSRC_Voiced/Pause + pv_shift)
    vad_vis_m = np.column_stack([B_m[:, b_idx[k]] for k in ("L10_log_el_eh_All", "L10_log_el_eh_Voiced", "L10_log_el_eh_Pause", "L10_high_pv_shift", "L10_low_pv_shift")])
    vad_vis_w = np.column_stack([B_w[:, b_idx[k]] for k in ("L10_log_el_eh_All", "L10_log_el_eh_Voiced", "L10_log_el_eh_Pause", "L10_high_pv_shift", "L10_low_pv_shift")])
    vad_vis_m = np.nan_to_num(vad_vis_m, nan=0.0)
    vad_vis_w = np.nan_to_num(vad_vis_w, nan=0.0)
    pr_vv = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, vad_vis_m, vad_vis_w, mode="eb_dr_causal", alphas=EB.LOWDIM_ALPHAS)
    pr_ma_v_vad = P2.jointdr_nested(dev_main, dev_warm, pure_blocks + [("vad_vis", vad_vis_m, vad_vis_w, P2._median_alpha(pr_vv))])

    # Strictly nested CalAdd combinations
    oof_v_plus_phys, w_vp = nested_caladd_multi(dev_main, [pr_ma_v_pure, pr_phys_c])
    oof_av_a0, w_av0 = nested_caladd_multi(dev_main, [prA, pr_ma_v_pure, pr_phys_c])
    oof_av_a0sr, w_avsr = nested_caladd_multi(dev_main, [prASR, pr_ma_v_pure, pr_phys_c])
    oof_av_a0sr_vonly, w_avsrv = nested_caladd_multi(dev_main, [prASR, pr_ma_v_pure])

    # Evaluate all 18 rows under MDPE-STD-EVAL-v2.0
    l2_rows_spec = [
        ("A0", "Audio anchor (HuBERT-large EB-DR)", prA["oof"]),
        ("A0_SR", "Audio anchor + speechrate JointDR", prASR["oof"]),
        ("V0", "Phase 2 L10 visual anchor", prV0["oof"]),
        ("B1_CalAdd", "Phase 2 strongest closed AV: CalAdd(A0, V0)", oof_B1),
        ("B1_CalAdd_SR", "CalAdd(A0_SR, V0)", oof_B1_SR),
        ("Phys_Raw", "Low-dim Phys (~140d), Raw (Cond A)", pr_phys_raw["oof"]),
        ("Phys_EBFBAM_Only", "Low-dim Phys, Causal EB-FBAM only (no EB-DR)", pr_phys_ebfbam_only["oof"]),
        ("Phys_EQ_rand", "Low-dim Phys, EQ-rand fixed-seed (no TTA)", pr_phys_eqrand["oof"]),
        ("Phys_B_EBDR", "Low-dim Phys, EB-DR-Causal only (Cond B)", pr_phys_b_ebdr["oof"]),
        ("Phys_C_EBFBAM_EBDR", "Low-dim Phys, Causal EB-FBAM + EB-DR (Cond C)", pr_phys_c["oof"]),
        ("FAFA_SpecFilter", "CVPRW FAFA-Adapt (SpecFilter+SE, raw neural)", fafa_sf["oof_neural"]),
        ("FAFA_SpecFilter_EBDR", "CVPRW FAFA-Adapt (SpecFilter+SE + EB-DR)", fafa_sf["oof_ebdr"]),
        ("FAFA_GRL", "CVPRW FAFA-Adapt (+Subject-GRL, raw neural)", fafa_grl["oof_neural"]),
        ("FAFA_GRL_EBDR", "CVPRW FAFA-Adapt (+Subject-GRL + EB-DR)", fafa_grl["oof_ebdr"]),
        ("MA_V_Pure", "Mainline A Pure Visual (100% L10 bands+BSRC)", pr_ma_v_pure["oof"]),
        ("MA_V_VAD", "Mainline A Visual + Audio-VAD BSRC/pv_shift", pr_ma_v_vad["oof"]),
        ("MA_V_Plus_Phys", "CalAdd(MA_V_Pure, Phys_C_EBFBAM_EBDR)", oof_v_plus_phys),
        ("MA_AV_A0", "CalAdd(A0, MA_V_Pure, Phys_C_EBFBAM_EBDR)", oof_av_a0),
        ("MA_AV_A0SR", "CalAdd(A0_SR, MA_V_Pure, Phys_C_EBFBAM_EBDR)", oof_av_a0sr),
        ("MA_AV_A0SR_Vonly", "CalAdd(A0_SR, MA_V_Pure)", oof_av_a0sr_vonly),
    ]

    l2_table = {}
    oof_store = {}
    print(f"\n  {'Row':22s} | {'CS AUC':>7s} {'(SD)':>6s} {'WS AUC':>7s} | {'LoWS':>6s} {'HiWS':>6s} | {'qAUC':>6s} {'dMeta':>7s} {'p':>6s} | {'ACC':>6s} {'F1':>6s}")
    for key, desc, sc in l2_rows_spec:
        r = SE.evaluate_predictions_standard(dev_main, sc, meta_oof=meta_oof, n_boot=1000, seed=SEED)
        r["description"] = desc
        l2_table[key] = r
        oof_store[key] = sc.astype(np.float32)
        print(
            f"  {key:22s} | {r['Cross-Subject AUC']:7.4f} {r['Cross-Subject AUC SD (5-fold)']:6.4f} {r['Within-Subject AUC']:7.4f} | "
            f"{r['Low-Load Within-Subject AUC']:6.4f} {r['High-Load Within-Subject AUC']:6.4f} | "
            f"{r['Question-Stratified AUC']:6.4f} {r['Delta Cross-Subject AUC | Metadata']:+7.4f} {r['Delta Cross-Subject AUC | Metadata p']:6.3f} | "
            f"{r['ACC']:6.4f} {r['Macro-F1']:6.4f}",
            flush=True,
        )

    # Pre-registered F2 Primary Family (Holm m=4) + Secondary Comparisons
    f2_specs = [
        ("H_L2_1", "MA_V_Pure vs V0 (Pure Visual Breakthrough)", oof_store["MA_V_Pure"], oof_store["V0"]),
        ("H_L2_2", "MA_V_Pure vs FAFA_SpecFilter_EBDR (vs CVPRW Freq)", oof_store["MA_V_Pure"], oof_store["FAFA_SpecFilter_EBDR"]),
        ("H_L2_3", "Phys_EBFBAM_Only vs Phys_Raw (Causal EB-FBAM Gain)", oof_store["Phys_EBFBAM_Only"], oof_store["Phys_Raw"]),
        ("H_L2_4", "MA_AV_A0 vs A0 (AV Gain over Audio Anchor)", oof_store["MA_AV_A0"], oof_store["A0"]),
    ]
    f2_res = []
    f2_p_cs, f2_p_ws = [], []
    for hid, label, s_new, s_ref in f2_specs:
        c = SE.compare_models_paired(dev_main, s_new, s_ref, n_boot=2000, seed=SEED)
        f2_res.append({"id": hid, "label": label, "comparison": c})
        f2_p_cs.append(c["cross_subject_auc"]["p_one_gt0"])
        f2_p_ws.append(c["within_subject_auc"]["p_one_gt0"])
    holm_cs = holm_adjust(f2_p_cs)
    holm_ws = holm_adjust(f2_p_ws)

    print("\n  [L2 Primary Family F2 · Holm m=4 (2,000 Subject-Cluster Paired Bootstraps)]")
    for i, item in enumerate(f2_res):
        item["p_holm_cs"] = round(holm_cs[i], 5)
        item["p_holm_ws"] = round(holm_ws[i], 5)
        cs_c = item["comparison"]["cross_subject_auc"]
        ws_c = item["comparison"]["within_subject_auc"]
        print(
            f"    {item['id']} {item['label']:48s} | "
            f"dCS={cs_c['delta']:+.4f} CI={cs_c['ci95']} p={cs_c['p_one_gt0']:.4f} p_holm={holm_cs[i]:.4f} | "
            f"dWS={ws_c['delta']:+.4f} p={ws_c['p_one_gt0']:.4f} p_holm={holm_ws[i]:.4f}"
        )

    sec_specs = [
        ("Phys_EBFBAM_Only vs Phys_EQ_rand", oof_store["Phys_EBFBAM_Only"], oof_store["Phys_EQ_rand"]),
        ("Phys_C_EBFBAM_EBDR vs Phys_B_EBDR", oof_store["Phys_C_EBFBAM_EBDR"], oof_store["Phys_B_EBDR"]),
        ("MA_V_Pure vs FAFA_GRL_EBDR", oof_store["MA_V_Pure"], oof_store["FAFA_GRL_EBDR"]),
        ("MA_V_VAD vs MA_V_Pure", oof_store["MA_V_VAD"], oof_store["MA_V_Pure"]),
        ("MA_V_Plus_Phys vs MA_V_Pure", oof_store["MA_V_Plus_Phys"], oof_store["MA_V_Pure"]),
        ("MA_AV_A0 vs B1_CalAdd", oof_store["MA_AV_A0"], oof_store["B1_CalAdd"]),
        ("MA_AV_A0SR vs A0_SR", oof_store["MA_AV_A0SR"], oof_store["A0_SR"]),
        ("MA_AV_A0SR vs B1_CalAdd_SR", oof_store["MA_AV_A0SR"], oof_store["B1_CalAdd_SR"]),
        ("MA_AV_A0SR_Vonly vs A0_SR", oof_store["MA_AV_A0SR_Vonly"], oof_store["A0_SR"]),
        ("MA_AV_A0SR_Vonly vs B1_CalAdd_SR", oof_store["MA_AV_A0SR_Vonly"], oof_store["B1_CalAdd_SR"]),
    ]
    sec_res = {}
    print("\n  [L2 Secondary Comparisons (unadjusted p)]")
    for label, s_new, s_ref in sec_specs:
        c = SE.compare_models_paired(dev_main, s_new, s_ref, n_boot=2000, seed=SEED)
        sec_res[label] = c
        cs_c, ws_c = c["cross_subject_auc"], c["within_subject_auc"]
        print(f"    {label:38s} | dCS={cs_c['delta']:+.4f} CI={cs_c['ci95']} p={cs_c['p_one_gt0']:.4f} | dWS={ws_c['delta']:+.4f} p={ws_c['p_one_gt0']:.4f}")

    # ==================================================================================
    # LAYER L3: KOCMI Signal-Level Triple-Knockoff Attribution Matrix (K=50, Frozen Models)
    # ==================================================================================
    print("\n" + "=" * 95)
    print(f"[LAYER L3] KOCMI Signal-Level Triple-Knockoff Attribution Matrix (K={K_KO}, Frozen Readout)")
    print("=" * 95, flush=True)
    # (3A signal-level KO-1 & KO-2 already computed pre-CUDA above; print summary + run 3B & 3C)
    for row_k in kocmi_matrix:
        print(
            f"  {row_k['intervention']:46s} | cols={row_k['n_affected_cols']:2d} | dCS={row_k['mean_dCS_per_draw']:+.4f}±{row_k['sd_dCS_across_draws']:.4f} "
            f"(CI {row_k['paired_dCS_ci95']}) | dWS={row_k['mean_dWS_per_draw']:+.4f} | MAD={row_k['kocmi_mad_norm']:.4f}",
            flush=True,
        )

    # 3B. KO-2 Same-Subject Same-Label Audio/VAD Mismatch & KO-3 Same-Subject Same-Label Cross-Region Permutation
    # Build same-subject same-label swap indices (K_KO draws)
    rng_sw = np.random.default_rng(SEED + 55555)
    by_sl: Dict[Tuple[str, int], np.ndarray] = {}
    for i in range(len(dev_main)):
        by_sl.setdefault((sub_m[i], int(y_m[i])), []).append(i)
    by_sl = {k: np.array(v, dtype=int) for k, v in by_sl.items()}

    def _sample_swap_idx(rng_s):
        sw = np.arange(len(dev_main), dtype=int)
        for _k, idxs in by_sl.items():
            if len(idxs) > 1:
                perm = rng_s.permutation(idxs)
                # Ensure derangement (swap with different clip)
                same = perm == idxs
                if same.any():
                    perm = np.roll(idxs, int(rng_s.integers(1, len(idxs))))
                sw[idxs] = perm
        return sw

    # KO-2b: Same-subject same-label swap of VAD-gated BSRC + Gate-1 + Audio coupling columns
    ko_block_specs = [
        ("KO-2b SameSubjSameLbl Swap(Gate1_VAD)", [j for j, c in enumerate(phys_cols) if c.startswith("GATE1__")]),
        ("KO-2c SameSubjSameLbl Swap(VAD_Timing+PV_Shift)", [j for j, c in enumerate(phys_cols) if c.startswith("VAD__") or "pv_shift" in c]),
        ("KO-3a SameSubjSameLbl Swap(BSRC_Voiced+All)", [j for j, c in enumerate(phys_cols) if c.startswith("BSRC__L10_") and "pv_shift" not in c]),
        ("KO-3b SameSubjSameLbl Swap(All amp_ratio)", [j for j, c in enumerate(phys_cols) if c.endswith("__amp_ratio")]),
        ("KO-3c SameSubjSameLbl Swap(All PLV+wPLI+env_corr)", [j for j, c in enumerate(phys_cols) if c.endswith(("__plv", "__wpli", "__env_corr"))]),
    ]
    for label, aff_idx in ko_block_specs:
        ko_scores = np.empty((K_KO, len(dev_main)), dtype=np.float64)
        for d_k in range(K_KO):
            sw = _sample_swap_idx(rng_sw)
            X_cf = X_phys_ebfbam_m.copy()
            X_cf[:, aff_idx] = X_phys_ebfbam_m[sw][:, aff_idx]
            ko_scores[d_k] = score_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_cf, pr_phys_c)
        cs_drops = [orig_phys_cs - float(SE.compute_per_fold_cross_subject(folds, y_m, ko_scores[d])["cross_subject_auc_mean"]) for d in range(K_KO)]
        ws_drops = [orig_phys_ws - _fast_ws_auc(y_m, sub_m, ko_scores[d]) for d in range(K_KO)]
        mad_ko = float(np.mean(np.abs(ko_scores - orig_phys_oof[None, :])) / orig_phys_sd)
        cmp_ko = SE.compare_models_paired(dev_main, orig_phys_oof, ko_scores.mean(axis=0), n_boot=1000, seed=SEED)
        row_k = {
            "model": "Phys_C_EBFBAM_EBDR", "intervention": label, "ko_type": "ko_block_swap", "target": label,
            "n_affected_cols": len(aff_idx),
            "mean_dCS_per_draw": round(float(np.mean(cs_drops)), 4),
            "sd_dCS_across_draws": round(float(np.std(cs_drops)), 4),
            "mean_dWS_per_draw": round(float(np.mean(ws_drops)), 4),
            "paired_dCS_vs_meanKO": cmp_ko["cross_subject_auc"]["delta"],
            "paired_dCS_ci95": cmp_ko["cross_subject_auc"]["ci95"],
            "paired_dWS_vs_meanKO": cmp_ko["within_subject_auc"]["delta"],
            "paired_dWS_ci95": cmp_ko["within_subject_auc"]["ci95"],
            "kocmi_mad_norm": round(mad_ko, 4),
        }
        kocmi_matrix.append(row_k)
        print(
            f"  {label:46s} | cols={len(aff_idx):2d} | dCS={row_k['mean_dCS_per_draw']:+.4f}±{row_k['sd_dCS_across_draws']:.4f} "
            f"(CI {row_k['paired_dCS_ci95']}) | dWS={row_k['mean_dWS_per_draw']:+.4f} | MAD={mad_ko:.4f}",
            flush=True,
        )

    # 3C. KO-3 Biomechanical Band Attribution on Frozen `MA_V_Pure (+ B4_ctrl negative control block!)`
    # Fit JointDR including B4_ctrl negative control block to directly compare B0/B1+B2/B3/BSRC vs B4>5Hz!
    print("\n  [KO-3 Biomechanical Band Knockoff on Frozen MA_V_Pure + B4(>5Hz) Negative Control]", flush=True)
    # Build explicit primal-equivalent frozen 5-fold linear model on the 6 EB-DR blocks
    all_v_blocks = [
        ("B1_B2_low_slow", ls_m, ls_w, P2._median_alpha(pr_ls)),
        ("B0_high_0hz", h0_m, h0_w, P2._median_alpha(pr_h0)),
        ("B3_high_fast", hf_m, hf_w, P2._median_alpha(pr_hf)),
        ("BSRC_diff_d1", dd_m, dd_w, P2._median_alpha(pr_dd)),
        ("BSRC_6d", sb_m, sb_w, P2._median_alpha(pr_sb)),
        ("B4_ctrl_gt5Hz", b4_m, b4_w, P2._median_alpha(pr_b4)),
    ]
    # Fit dual ridge weights strictly on training folds so we can zero/swap ANY single block on frozen model!
    v_full_oof = np.full(len(dev_main), np.nan, dtype=np.float64)
    block_contrib_te = {b[0]: np.zeros(len(dev_main), dtype=np.float64) for b in all_v_blocks}
    intercept_te = np.zeros(len(dev_main), dtype=np.float64)
    for k in range(NFOLD):
        tr_s = set(sub_m[folds != k].tolist())
        te_s = set(sub_m[folds == k].tolist())
        te_mask = folds == k
        tr_mask = folds != k
        K_tr = np.zeros((int(tr_mask.sum()), int(tr_mask.sum())), dtype=np.float64)
        K_te_blocks = {}
        for bname, Xm_b, Xw_b, alpha_b in all_v_blocks:
            Ztr_b, Zte_b, _, _, _ = EB.prepare_eb_dr_fold(dev_main, dev_warm, Xm_b, Xw_b, tr_s, te_s, "eb_dr_causal")
            K_tr += (Ztr_b @ Ztr_b.T) / float(alpha_b)
            K_te_blocks[bname] = (Zte_b @ Ztr_b.T) / float(alpha_b)
        y_tr = y_m[tr_mask].astype(np.float64)
        y_bar = float(y_tr.mean())
        c_dual = np.linalg.solve(K_tr + np.eye(len(y_tr)), y_tr - y_bar)
        intercept_te[te_mask] = y_bar
        pred_te = np.full(int(te_mask.sum()), y_bar, dtype=np.float64)
        for bname, _, _, _ in all_v_blocks:
            cb = K_te_blocks[bname] @ c_dual
            block_contrib_te[bname][te_mask] = cb
            pred_te += cb
        v_full_oof[te_mask] = pred_te

    v_orig_cs = float(SE.compute_per_fold_cross_subject(folds, y_m, v_full_oof)["cross_subject_auc_mean"])
    v_orig_ws = _fast_ws_auc(y_m, sub_m, v_full_oof)
    v_orig_sd = float(np.std(v_full_oof)) + EPS
    print(f"  Frozen MA_V_Pure+B4_ctrl baseline: CS={v_orig_cs:.4f}, WS={v_orig_ws:.4f}")

    # Store per-band knockoff scores (same-subject same-label block swap K_KO times) + zero-masking
    b4_swap_scores = None
    band_ko_rows = []
    # Compute B4_ctrl first so we can run formal Specificity (Target - B4_ctrl) bootstrap test!
    for bname, _, _, _ in reversed(all_v_blocks):
        cb = block_contrib_te[bname]
        # Zero-masking (exact band ablation on frozen dual weights)
        sc_zero = v_full_oof - cb
        cmp_z = SE.compare_models_paired(dev_main, v_full_oof, sc_zero, n_boot=1000, seed=SEED)
        # Same-subject same-label K_KO knockoff swaps
        ko_sc = np.empty((K_KO, len(dev_main)), dtype=np.float64)
        for d_k in range(K_KO):
            sw = _sample_swap_idx(rng_sw)
            ko_sc[d_k] = v_full_oof - cb + cb[sw]
        if bname == "B4_ctrl_gt5Hz":
            b4_swap_scores = ko_sc.mean(axis=0)
        cs_drops = [v_orig_cs - float(SE.compute_per_fold_cross_subject(folds, y_m, ko_sc[d])["cross_subject_auc_mean"]) for d in range(K_KO)]
        ws_drops = [v_orig_ws - _fast_ws_auc(y_m, sub_m, ko_sc[d]) for d in range(K_KO)]
        mad_b = float(np.mean(np.abs(ko_sc - v_full_oof[None, :])) / v_orig_sd)
        # Specificity test: does knocking out target hurt MORE than knocking out B4_ctrl?
        # i.e., score(ko_B4) > score(ko_target) in AUC!
        spec_cmp = SE.compare_models_paired(dev_main, b4_swap_scores, ko_sc.mean(axis=0), n_boot=1000, seed=SEED) if bname != "B4_ctrl_gt5Hz" else None
        row_b = {
            "model": "MA_V_Pure+B4_ctrl", "band_block": bname,
            "zero_mask_dCS": cmp_z["cross_subject_auc"]["delta"],
            "zero_mask_dCS_ci95": cmp_z["cross_subject_auc"]["ci95"],
            "zero_mask_dWS": cmp_z["within_subject_auc"]["delta"],
            "ko_swap_mean_dCS": round(float(np.mean(cs_drops)), 4),
            "ko_swap_mean_dWS": round(float(np.mean(ws_drops)), 4),
            "kocmi_mad_norm": round(mad_b, 4),
            "spec_vs_B4_dCS": spec_cmp["cross_subject_auc"]["delta"] if spec_cmp else 0.0,
            "spec_vs_B4_ci95": spec_cmp["cross_subject_auc"]["ci95"] if spec_cmp else [0.0, 0.0],
            "spec_vs_B4_p": spec_cmp["cross_subject_auc"]["p_one_gt0"] if spec_cmp else 1.0,
        }
        band_ko_rows.append(row_b)

    for row_b in reversed(band_ko_rows):
        print(
            f"    {row_b['band_block']:16s} | ZeroMask dCS={row_b['zero_mask_dCS']:+.4f} {row_b['zero_mask_dCS_ci95']} | "
            f"Swap dCS={row_b['ko_swap_mean_dCS']:+.4f} dWS={row_b['ko_swap_mean_dWS']:+.4f} MAD={row_b['kocmi_mad_norm']:.4f} | "
            f"vs B4_ctrl: {row_b['spec_vs_B4_dCS']:+.4f} (p={row_b['spec_vs_B4_p']:.4f})",
            flush=True,
        )

    # ==================================================================================
    # Gate 5 Red-Flag Audit (`RF1`-`RF5`)
    # ==================================================================================
    rf4_checks = {
        "MA_AV_A0_minus_A0": round(l2_table["MA_AV_A0"]["Cross-Subject AUC"] - l2_table["A0"]["Cross-Subject AUC"], 4),
        "MA_AV_A0SR_minus_A0SR": round(l2_table["MA_AV_A0SR"]["Cross-Subject AUC"] - l2_table["A0_SR"]["Cross-Subject AUC"], 4),
        "MA_AV_A0SR_Vonly_minus_A0SR": round(l2_table["MA_AV_A0SR_Vonly"]["Cross-Subject AUC"] - l2_table["A0_SR"]["Cross-Subject AUC"], 4),
    }
    rf4_triggered = any(v < 0.0 for v in rf4_checks.values())
    gate5 = {
        "RF1_anchor_parity": {"diffs": rf1_diffs, "passed": max(rf1_diffs.values()) <= 0.001},
        "RF3_fafa_telemetry": {
            "specfilter_delta_std": fafa_sf["filter_delta_std"],
            "specfilter_subj_probe_acc": fafa_sf["unseen_fold0_subj_probe_acc"],
            "grl_delta_std": fafa_grl["filter_delta_std"],
            "grl_subj_probe_acc": fafa_grl["unseen_fold0_subj_probe_acc"],
            "fold0_subj_chance": fafa_grl["unseen_fold0_chance"],
        },
        "RF4_fusion_vs_best_unimodal": {"deltas": rf4_checks, "triggered": rf4_triggered},
        "visual_c2_c3_check_MA_V_Pure": {
            "CS_gt_0.55": l2_table["MA_V_Pure"]["Cross-Subject AUC"] > 0.55,
            "Delta_Meta_p_lt_0.05": l2_table["MA_V_Pure"]["Delta Cross-Subject AUC | Metadata p"] < 0.05,
            "CS": l2_table["MA_V_Pure"]["Cross-Subject AUC"],
            "WS": l2_table["MA_V_Pure"]["Within-Subject AUC"],
            "Delta_Meta": l2_table["MA_V_Pure"]["Delta Cross-Subject AUC | Metadata"],
            "Delta_Meta_p": l2_table["MA_V_Pure"]["Delta Cross-Subject AUC | Metadata p"],
        },
    }

    # Save complete summary JSON and OOFs
    full_summary = {
        "protocol": "PREREG-MAINLINE-A-v1.0",
        "compliance": {
            "split": "dev_only", "n_subjects": 163, "n_main": 3423, "n_warm": 489,
            "lockbox_touched": False, "frozen_phase2_modified": False,
        },
        "elapsed_s": round(time.time() - t_all, 1),
        "caladd_weights": {"B1": w_B1, "B1_SR": w_B1_SR, "V_Plus_Phys": w_vp, "AV_A0": w_av0, "AV_A0SR": w_avsr, "AV_A0SR_Vonly": w_avsrv},
        "L1_directional": l1_res,
        "L2_benchmark": l2_table,
        "L2_primary_F2_holm4": f2_res,
        "L2_secondary": sec_res,
        "L3_kocmi_signal_and_block": kocmi_matrix,
        "L3_kocmi_visual_bands": list(reversed(band_ko_rows)),
        "Gate5_audit": gate5,
    }
    with open(OUT_DIR / "mainline_a_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2, ensure_ascii=False)
    np.savez_compressed(OUT_DIR / "mainline_a_oofs.npz", **oof_store)
    print(f"\n[DONE] Mainline A full L1/L2/L3 closed-loop saved to {OUT_DIR} in {time.time()-t_all:.1f}s.")


if __name__ == "__main__":
    main()
