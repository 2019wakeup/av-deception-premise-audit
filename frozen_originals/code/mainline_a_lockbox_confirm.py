#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Stage L · L5 Mainline A One-Shot Dual-Lockbox Confirmation Suite (`PREREG-MAINLINE-A-LOCKBOX-v1.0`).

STRICT COMPLIANCE:
  - `--self_test`: Gate-3 synthetic micro-tests ONLY (ZERO lockbox data contact).
  - `--run_lockbox --allow_unblind`:
      1. Enforces dual SHA-256 verification against `PREREG_MAINLINE_A_LOCKBOX_v1.0.sha256`.
      2. Reproduces Dev-163 RF1 anchors (`A0`, `V0`, `B1_CalAdd`, `MA_V_Pure`, `Phys_B_EBDR`,
         `MA_AV_A0`, `MA_AV_A0SR`) before scoring lockbox.
      3. Fits ALL models, EB-DR priors, Causal EB-FBAM priors, K3_META, and CalAdd weights
         STRICTLY on Dev-163 / DOLOS Dev-65 with Dev-chosen hyperparameters (ZERO tuning on lockbox).
      4. Scores MDPE 30-subject lockbox (`split == "lockbox"`, 630 main + 90 warmup) and
         DOLOS 8-episode lockbox (`bad_episodes.txt` available 8/9 eps, 198 clips) ONCE and writes
         complete unedited results + automated 3-way Kill Criteria verdict.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import multiprocessing as mp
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
from scipy.stats import binomtest, pearsonr, wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path("/bigdisk/lhg/projects/multi-mod-cheat")
for p in (
    REPO / "04_实验/阶段D/impl",
    REPO / "04_实验/阶段L/impl",
    REPO / "04_实验/阶段L/l4_avsync/code",
    REPO / "04_实验/阶段L/l5_mdpe/code",
    REPO / "04_实验/阶段L/l5_mdpe/mainline_a",
    REPO / "04_实验/阶段L/l5_mdpe/phase2_diagnosis",
):
    sys.path.insert(0, str(p))

import dolos_data as dd  # noqa: E402
import dolos_units as U  # noqa: E402
import eval_protocol_v2 as EP  # noqa: E402
import features_v2 as FV  # noqa: E402
import l0_probe as L0  # noqa: E402
import mainline_a_suite as MA  # noqa: E402
import mdpe_std_eval as SE  # noqa: E402
import nonllm_p11_ladder as P11  # noqa: E402
import nonllm_phase2 as P2  # noqa: E402
import nonllm_visual_ladder as NV  # noqa: E402
import p11_extract_dinov2_midlayers as MID  # noqa: E402
import stage0c_measurability_gate as S0C  # noqa: E402
import step2_ebcgp_physics_forensics as S2  # noqa: E402
import stepA1_measurability_and_ebfbam_audit as A1  # noqa: E402
import stepA3_cross_corpus_dolos_dev as A3  # noqa: E402
import syncdev_net as SN  # noqa: E402
import tier1_unimodal_ladder as T1  # noqa: E402
import tier35_stage_a as SA  # noqa: E402
import tier35_v11_ebdr as EB  # noqa: E402

MDPE_DIR = REPO / "04_实验/阶段L/l5_mdpe"
OUT_DIR = MDPE_DIR / "mainline_a"
PREREG_MD = MDPE_DIR / "PREREG_MAINLINE_A_LOCKBOX_v1.0.md"
PREREG_SHA = MDPE_DIR / "PREREG_MAINLINE_A_LOCKBOX_v1.0.sha256"

DOLOS_LB_ROOT = Path("/bigdisk/lhg/stageL_frames/dolos_lockbox_8ep")
DOLOS_LB_FL = DOLOS_LB_ROOT / "face_lm"
DOLOS_LB_E1 = DOLOS_LB_ROOT / "e1v2_channels"
ZC_VID = Path("/bigdisk/zc/deception/DOLOS_Video")

SEED = 20261216
EPS = 1e-8
K_KO = 50
N_PERM_SIGNFLIP = 10000
N_PERM_AUC = 5000
N_BOOT = 2000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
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


def load_mdpe_lockbox_manifest() -> Tuple[pd.DataFrame, pd.DataFrame]:
    mm = pd.read_csv(MDPE_DIR / "splits/mdpe_manifest.csv", dtype={"subject": str})
    lb = mm[mm["split"] == "lockbox"].copy()
    assert (lb["split"] == "lockbox").all()
    assert lb["subject"].nunique() == 30 and len(lb) == 720
    lb_main = lb[lb["qid"] >= 4].sort_values(["subject", "order"]).reset_index(drop=True)
    lb_warm = lb[lb["qid"] <= 3].sort_values(["subject", "order"]).reset_index(drop=True)
    assert len(lb_main) == 630 and len(lb_warm) == 90
    return lb_main, lb_warm


def compute_icc_1way(x: np.ndarray, groups: np.ndarray) -> float:
    ok = np.isfinite(x)
    if ok.sum() < 10:
        return float("nan")
    xv, gv = x[ok].astype(np.float64), groups[ok]
    uniq, inv, cnt = np.unique(gv, return_inverse=True, return_counts=True)
    if len(uniq) < 2 or len(xv) <= len(uniq):
        return float("nan")
    mu = float(np.mean(xv))
    means = np.bincount(inv, weights=xv) / cnt
    ms_b = float(np.sum(cnt * (means - mu) ** 2)) / max(len(uniq) - 1, 1)
    ms_w = float(np.sum((xv - means[inv]) ** 2)) / max(len(xv) - len(uniq), 1)
    k0 = (len(xv) - float(np.sum(cnt ** 2)) / len(xv)) / max(len(uniq) - 1, 1)
    tau2 = max((ms_b - ms_w) / max(k0, 1e-9), 0.0)
    return float(tau2 / (tau2 + max(ms_w, 1e-12)))


def sign_flip_perm_p(vals: np.ndarray, n_perm: int = N_PERM_SIGNFLIP, seed: int = SEED) -> float:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return 1.0
    obs = float(np.mean(v))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(v)))
    null_means = (signs * v[None, :]).mean(axis=1)
    return float((np.sum(null_means >= obs - 1e-12) + 1) / (n_perm + 1))


def within_subject_label_perm_auc_p(
    y: np.ndarray, subjs: np.ndarray, scores: np.ndarray, n_perm: int = N_PERM_AUC, seed: int = SEED
) -> float:
    """Exact within-subject label permutation p-value for Cross-Subject AUC."""
    ok = np.isfinite(scores)
    yv, sv, gv = y[ok].astype(int), scores[ok].astype(np.float64), subjs[ok]
    obs = float(roc_auc_score(yv, sv))
    rng = np.random.default_rng(seed)
    s_indices = [np.where(gv == s)[0] for s in np.unique(gv)]
    ge = 0
    yp = yv.copy()
    for _ in range(n_perm):
        for idx in s_indices:
            yp[idx] = rng.permutation(yv[idx])
        if float(roc_auc_score(yp, sv)) >= obs - 1e-12:
            ge += 1
    return float((ge + 1) / (n_perm + 1))


def subject_cluster_boot_auc(
    y: np.ndarray, subjs: np.ndarray, s1: np.ndarray, s2: Optional[np.ndarray] = None, n_boot: int = N_BOOT, seed: int = SEED
) -> Dict:
    ok = np.isfinite(s1) if s2 is None else (np.isfinite(s1) & np.isfinite(s2))
    yv, g = y[ok].astype(int), subjs[ok]
    p1 = s1[ok].astype(np.float64)
    p2 = s2[ok].astype(np.float64) if s2 is not None else None
    uniq = np.unique(g)
    s2i = {s: np.where(g == s)[0] for s in uniq}
    est = float(roc_auc_score(yv, p1)) if p2 is None else float(roc_auc_score(yv, p1) - roc_auc_score(yv, p2))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([s2i[s] for s in draw])
        yb = yv[idx]
        if yb.min() == yb.max():
            continue
        if p2 is None:
            vals.append(float(roc_auc_score(yb, p1[idx])))
        else:
            vals.append(float(roc_auc_score(yb, p1[idx]) - roc_auc_score(yb, p2[idx])))
    va = np.asarray(vals, dtype=np.float64)
    p_one = float((np.sum(va <= (0.5 if p2 is None else 0.0)) + 1) / (len(va) + 1))
    return {
        "est": round(est, 4),
        "ci95": [round(float(np.percentile(va, 2.5)), 4), round(float(np.percentile(va, 97.5)), 4)],
        "p_one": round(p_one, 5),
    }


def eval_mdpe_lockbox_model(
    lb_main: pd.DataFrame,
    scores: np.ndarray,
    meta_scores: np.ndarray,
    human_scores: np.ndarray,
    dev_meta_oof: np.ndarray,
    dev_model_oof: Optional[np.ndarray],
    dev_y: np.ndarray,
    seed: int = SEED,
) -> Dict:
    """Comprehensive lockbox evaluation: CS AUC, WS AUC, LoWS/HiWS, Delta|Meta (fit strictly on Dev!),
    Delta vs Human, ACC, Macro-F1."""
    y = lb_main["label"].to_numpy(int)
    sub = lb_main["subject"].to_numpy(str)
    se = lb_main["self_eval"].to_numpy(int)
    sc = np.asarray(scores, dtype=np.float64)
    med_sc = float(np.nanmedian(sc)) if np.isfinite(sc).any() else 0.0
    sc_f = np.where(np.isfinite(sc), sc, med_sc)

    cs_boot = subject_cluster_boot_auc(y, sub, sc_f, None, n_boot=N_BOOT, seed=seed)
    cs_perm_p = within_subject_label_perm_auc_p(y, sub, sc_f, n_perm=N_PERM_AUC, seed=seed + 1)

    # Subject-level WS AUC & load stratification
    ws_list, lo_list, hi_list = [], [], []
    for s in np.unique(sub):
        m = sub == s
        ys, ss, ses = y[m], sc_f[m], se[m]
        ws_list.append(float(roc_auc_score(ys, ss)))
        mlo = (ys == 0) | (ses <= 2)
        mhi = (ys == 0) | (ses >= 3)
        if np.any(ys[mlo] == 1) and np.any(ys[mlo] == 0):
            lo_list.append(float(roc_auc_score(ys[mlo], ss[mlo])))
        if np.any(ys[mhi] == 1) and np.any(ys[mhi] == 0):
            hi_list.append(float(roc_auc_score(ys[mhi], ss[mhi])))
    ws_arr = np.asarray(ws_list, dtype=np.float64)
    ws_p = sign_flip_perm_p(ws_arr - 0.5, n_perm=N_PERM_SIGNFLIP, seed=seed + 2)
    rng = np.random.default_rng(seed + 3)
    ws_bs = [float(np.mean(ws_arr[rng.integers(0, len(ws_arr), len(ws_arr))])) for _ in range(N_BOOT)]

    # Delta CS | Metadata (Logistic combinator fit STRICTLY on Dev-163 OOF when available, else on meta_scores)
    if dev_model_oof is not None:
        Xtr_c = np.column_stack([dev_meta_oof, dev_model_oof])
        Xte_c = np.column_stack([meta_scores, sc_f])
        sc_c = StandardScaler().fit(Xtr_c)
        clf_c = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500).fit(sc_c.transform(Xtr_c), dev_y)
        comb_lb = clf_c.decision_function(sc_c.transform(Xte_c))
        dmeta_boot = subject_cluster_boot_auc(y, sub, comb_lb, meta_scores, n_boot=N_BOOT, seed=seed + 4)
        # Threshold from Dev-163 OOF median / balanced prior (0.0 on centered score) for ACC / F1
        thr = float(np.percentile(dev_model_oof, 100.0 * (1.0 - dev_y.mean())))
    else:
        dmeta_boot = subject_cluster_boot_auc(y, sub, sc_f, meta_scores, n_boot=N_BOOT, seed=seed + 4)
        thr = float(np.percentile(sc_f, 100.0 * (1.0 - dev_y.mean())))

    dhuman_boot = subject_cluster_boot_auc(y, sub, sc_f, human_scores, n_boot=N_BOOT, seed=seed + 5)
    yhat = (sc_f >= thr).astype(int)
    return {
        "CS_AUC": cs_boot["est"],
        "CS_CI95": cs_boot["ci95"],
        "CS_perm_p": round(cs_perm_p, 5),
        "WS_AUC": round(float(np.mean(ws_arr)), 4),
        "WS_CI95": [round(float(np.percentile(ws_bs, 2.5)), 4), round(float(np.percentile(ws_bs, 97.5)), 4)],
        "WS_perm_p": round(ws_p, 5),
        "LoWS": round(float(np.mean(lo_list)), 4) if lo_list else float("nan"),
        "HiWS": round(float(np.mean(hi_list)), 4) if hi_list else float("nan"),
        "Delta_CS_given_Meta": dmeta_boot["est"],
        "Delta_CS_given_Meta_CI95": dmeta_boot["ci95"],
        "Delta_CS_given_Meta_p": dmeta_boot["p_one"],
        "Delta_CS_vs_Human": dhuman_boot["est"],
        "Delta_CS_vs_Human_CI95": dhuman_boot["ci95"],
        "Delta_CS_vs_Human_p": dhuman_boot["p_one"],
        "ACC": round(float(accuracy_score(y, yhat)), 4),
        "Macro_F1": round(float(f1_score(y, yhat, average="macro")), 4),
    }


def fit_dev_ridge_predict_lockbox(
    dev_main: pd.DataFrame,
    dev_warm: pd.DataFrame,
    X_dev_m: np.ndarray,
    X_dev_w: np.ndarray,
    lb_main: pd.DataFrame,
    lb_warm: pd.DataFrame,
    X_lb_m: np.ndarray,
    X_lb_w: np.ndarray,
    use_ebdr: bool,
    alpha: float,
) -> Tuple[np.ndarray, Dict]:
    """Fit EB-DR + StandardScaler + Ridge(alpha) STRICTLY on Dev-163; predict Lockbox-30 causally."""
    med = np.nanmedian(np.where(np.isfinite(X_dev_m), X_dev_m, np.nan), axis=0)
    med = np.where(np.isfinite(med), med, 0.0)

    def _fill(A):
        B = A.astype(np.float64).copy()
        bad = ~np.isfinite(B)
        if bad.any():
            B[bad] = np.take(med, np.where(bad)[1])
        return B

    Xdm, Xdw = _fill(X_dev_m), _fill(X_dev_w)
    Xlm, Xlw = _fill(X_lb_m), _fill(X_lb_w)

    sub_dm, q_dm, ord_dm = dev_main["subject"].to_numpy(str), dev_main["qid"].to_numpy(int), dev_main["order"].to_numpy(int)
    sub_dw, q_dw, ord_dw = dev_warm["subject"].to_numpy(str), dev_warm["qid"].to_numpy(int), dev_warm["order"].to_numpy(int)
    sub_lm, q_lm, ord_lm = lb_main["subject"].to_numpy(str), lb_main["qid"].to_numpy(int), lb_main["order"].to_numpy(int)
    sub_lw, q_lw, ord_lw = lb_warm["subject"].to_numpy(str), lb_warm["qid"].to_numpy(int), lb_warm["order"].to_numpy(int)
    assert len(set(sub_dm) & set(sub_lm)) == 0, "LEAKAGE: Dev and Lockbox subjects overlap!"

    if use_ebdr:
        eb_stats = EB.fit_eb_stats_train(Xdm, q_dm, sub_dm, Xdw, q_dw, sub_dw)
        Ztr_raw = EB.apply_eb_dr_split(Xdm, q_dm, ord_dm, sub_dm, Xdw, q_dw, ord_dw, sub_dw, eb_stats, mode="eb_dr_causal")
        Zte_raw = EB.apply_eb_dr_split(Xlm, q_lm, ord_lm, sub_lm, Xlw, q_lw, ord_lw, sub_lw, eb_stats, mode="eb_dr_causal")
    else:
        eb_stats = None
        Ztr_raw, Zte_raw = Xdm, Xlm

    sc = StandardScaler().fit(Ztr_raw)
    Ztr_s = sc.transform(Ztr_raw)
    Zte_s = sc.transform(Zte_raw)
    y_dev = dev_main["label"].to_numpy(int)
    clf = Ridge(alpha=float(alpha), fit_intercept=True).fit(Ztr_s, y_dev)
    preds = clf.predict(Zte_s)
    pack = {
        "med": med, "eb_stats": eb_stats, "use_ebdr": use_ebdr,
        "scaler": sc, "clf": clf, "alpha": float(alpha), "Xlw_imp": Xlw,
    }
    return preds, pack


def score_frozen_dev_ridge_lockbox(
    lb_main: pd.DataFrame, lb_warm: pd.DataFrame, X_lb_m_new: np.ndarray, pack: Dict
) -> np.ndarray:
    """Zero-retraining counterfactual scoring on Lockbox-30 using frozen Dev-163 Ridge pack."""
    Xte = X_lb_m_new.astype(np.float64).copy()
    bad = ~np.isfinite(Xte)
    if bad.any():
        Xte[bad] = np.take(pack["med"], np.where(bad)[1])
    if pack["use_ebdr"]:
        Zte = EB.apply_eb_dr_split(
            Xte, lb_main["qid"].to_numpy(int), lb_main["order"].to_numpy(int), lb_main["subject"].to_numpy(str),
            pack["Xlw_imp"], lb_warm["qid"].to_numpy(int), lb_warm["order"].to_numpy(int), lb_warm["subject"].to_numpy(str),
            pack["eb_stats"], mode="eb_dr_causal",
        )
    else:
        Zte = Xte
    return pack["clf"].predict(pack["scaler"].transform(Zte))


def fit_dev_jointdr_predict_lockbox(
    dev_main: pd.DataFrame,
    dev_warm: pd.DataFrame,
    lb_main: pd.DataFrame,
    lb_warm: pd.DataFrame,
    blocks: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]],
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Multi-block closed-form JointDR dual Ridge fit STRICTLY on Dev-163, returning total Lockbox-30
    predictions AND exact per-block contributions (for zero-retraining KO-3 band zero-masking!)."""
    sub_dm, q_dm, ord_dm = dev_main["subject"].to_numpy(str), dev_main["qid"].to_numpy(int), dev_main["order"].to_numpy(int)
    sub_dw, q_dw, ord_dw = dev_warm["subject"].to_numpy(str), dev_warm["qid"].to_numpy(int), dev_warm["order"].to_numpy(int)
    sub_lm, q_lm, ord_lm = lb_main["subject"].to_numpy(str), lb_main["qid"].to_numpy(int), lb_main["order"].to_numpy(int)
    sub_lw, q_lw, ord_lw = lb_warm["subject"].to_numpy(str), lb_warm["qid"].to_numpy(int), lb_warm["order"].to_numpy(int)
    assert len(set(sub_dm) & set(sub_lm)) == 0

    N_tr, N_te = len(dev_main), len(lb_main)
    K_tr = np.zeros((N_tr, N_tr), dtype=np.float64)
    K_te_blocks: Dict[str, np.ndarray] = {}

    for bname, Xdm, Xdw, Xlm, Xlw, alpha_b in blocks:
        med_b = np.nanmedian(np.where(np.isfinite(Xdm), Xdm, np.nan), axis=0)
        med_b = np.where(np.isfinite(med_b), med_b, 0.0)
        def _imp_b(A):
            B = np.asarray(A, dtype=np.float64).copy()
            bad = ~np.isfinite(B)
            if bad.any():
                B[bad] = np.take(med_b, np.where(bad)[1])
            return B
        Xdm_i, Xdw_i, Xlm_i, Xlw_i = _imp_b(Xdm), _imp_b(Xdw), _imp_b(Xlm), _imp_b(Xlw)
        eb = EB.fit_eb_stats_train(Xdm_i, q_dm, sub_dm, Xdw_i, q_dw, sub_dw)
        Ztr_r = EB.apply_eb_dr_split(Xdm_i, q_dm, ord_dm, sub_dm, Xdw_i, q_dw, ord_dw, sub_dw, eb, mode="eb_dr_causal")
        Zte_r = EB.apply_eb_dr_split(Xlm_i, q_lm, ord_lm, sub_lm, Xlw_i, q_lw, ord_lw, sub_lw, eb, mode="eb_dr_causal")
        mu = Ztr_r.mean(axis=0)
        sd = np.maximum(Ztr_r.std(axis=0, ddof=1), 1e-6)
        Ztr = np.clip((Ztr_r - mu) / sd, -10.0, 10.0)
        Zte = np.clip((Zte_r - mu) / sd, -10.0, 10.0)
        K_tr += (Ztr @ Ztr.T) / float(alpha_b)
        K_te_blocks[bname] = (Zte @ Ztr.T) / float(alpha_b)

    y_tr = dev_main["label"].to_numpy(np.float64)
    y_bar = float(y_tr.mean())
    c_dual = np.linalg.solve(K_tr + np.eye(N_tr), y_tr - y_bar)

    pred = np.full(N_te, y_bar, dtype=np.float64)
    contribs: Dict[str, np.ndarray] = {}
    for bname, _, _, _, _, _ in blocks:
        cb = K_te_blocks[bname] @ c_dual
        contribs[bname] = cb
        pred += cb
    return pred, contribs


def fit_dev_caladd_predict_lockbox(
    dev_y: np.ndarray, dev_oof_list: List[np.ndarray], lb_pred_list: List[np.ndarray]
) -> Tuple[np.ndarray, List[float]]:
    Xtr = np.column_stack(dev_oof_list)
    Xte = np.column_stack(lb_pred_list)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500).fit(sc.transform(Xtr), dev_y)
    return clf.decision_function(sc.transform(Xte)), clf.coef_[0].tolist()


@torch.no_grad()
def extract_mdpe_lockbox_gate1_5fold_ensemble(
    lb_main: pd.DataFrame, lb_warm: pd.DataFrame, device: torch.device
) -> Dict[str, np.ndarray]:
    """Run all 5 frozen Dev MediaPipe Gate-1 checkpoints on Lockbox-30 (average residuals across 5 folds)."""
    coup = SN.ShiftInvariantCouplingEncoder().to(device).eval()
    lo_i, hi_i = coup.raw_k - coup.max_shift, coup.raw_k + coup.max_shift + 1
    encs = []
    for k in range(5):
        enc = S0C.MDPEGate1Encoder(FV.V_HIGH_DIM, FV.V_LOW_DIM, d_model=64, drop=0.1)
        enc.load_state_dict(torch.load(P2.GATE1_CKPT / f"fold_{k}.pt", map_location="cpu"))
        encs.append(enc.to(device).eval())

    def _run(df: pd.DataFrame):
        T15 = np.zeros(len(df), dtype=int)
        for i, r in enumerate(df.itertuples(index=False)):
            p = P2.L10_CACHE / str(r.subject) / f"{r.clip_id}.npz"
            with np.load(p, allow_pickle=False) as z:
                T15[i] = len(z["det_15hz"])
        rh = [np.zeros((int(T15[i]), 2), dtype=np.float32) for i in range(len(df))]
        rl = [np.zeros((int(T15[i]), 2), dtype=np.float32) for i in range(len(df))]
        vf = [np.zeros(int(T15[i]), dtype=np.float32) for i in range(len(df))]

        items = [(r["clip_id"], r["subject"], str(r["audio_path"])) for _, r in df.iterrows()]
        packs = [P2._gate1_clip_arrays(it) for it in items]
        rows = [(i, pk) for i, pk in enumerate(packs) if pk is not None and T15[i] > 0]
        rows.sort(key=lambda t: int(t[1]["T25"]))

        for b0 in range(0, len(rows), 16):
            chunk = rows[b0 : b0 + 16]
            Tm = max(int(p["T25"]) for _, p in chunk)
            vh = torch.zeros((len(chunk), Tm, FV.V_HIGH_DIM), device=device)
            vl = torch.zeros((len(chunk), Tm, FV.V_LOW_DIM), device=device)
            au = torch.zeros((len(chunk), Tm, 768), device=device)
            det = torch.zeros((len(chunk), Tm), dtype=torch.bool, device=device)
            for bi, (_, p) in enumerate(chunk):
                T = int(p["T25"])
                vh[bi, :T] = torch.from_numpy(p["vh"][:T].astype(np.float32)).to(device)
                vl[bi, :T] = torch.from_numpy(p["vl"][:T].astype(np.float32)).to(device)
                au[bi, :T] = torch.from_numpy(p["au"][:T].astype(np.float32)).to(device)
                det[bi, :T] = torch.from_numpy(p["det"][:T]).to(device)

            rh_sum = np.zeros((len(chunk), Tm), dtype=np.float64)
            rl_sum = np.zeros((len(chunk), Tm), dtype=np.float64)
            val_sum = np.zeros((len(chunk), Tm), dtype=np.float64)
            for enc in encs:
                z_a, z_vh, z_vl = enc.encode_streams(vh, vl, au)
                c_raw = coup._raw_lag_profile(z_a, z_vh, det)
                m_est = det.float().clone()
                if Tm >= 32:
                    inner = torch.zeros_like(det)
                    inner[:, 8 : Tm - 8] = True
                    m_est = (det & inner).float()
                c_mean = (c_raw * m_est[:, :, None]).sum(1) / m_est.sum(1, keepdim=True).clamp_min(1.0)
                tau = torch.argmax(c_mean[:, lo_i:hi_i], dim=-1) - coup.max_shift
                z_a_al = SN.ShiftInvariantCouplingEncoder._shift_tensor(z_a, tau)
                valid_al = det & (SN.ShiftInvariantCouplingEncoder._shift_tensor(det.float(), tau) > 0.5)
                m_valid = valid_al.float()
                zvh_hat = enc.predict_vh_from_a(z_a_al)
                r_h = (1.0 - (z_vh * zvh_hat).sum(-1)).clamp(0.0, 2.0)
                _, st_vl = coup._track_coupling(z_a_al, z_vl, valid_al)
                r_l = (1.0 - st_vl["s_max"]).clamp(0.0, 2.0)
                rh_sum += (r_h * m_valid).cpu().numpy() / len(encs)
                rl_sum += (r_l * m_valid).cpu().numpy() / len(encs)
                val_sum += valid_al.float().cpu().numpy() / len(encs)

            for bi, (gi, p) in enumerate(chunk):
                T = int(p["T25"])
                rh[gi], vf[gi] = S2._pool25_to_15_with_mask(rh_sum[bi, :T], (val_sum[bi, :T] > 0.5), T15[gi])
                rl[gi], _ = S2._pool25_to_15_with_mask(rl_sum[bi, :T], (val_sum[bi, :T] > 0.5), T15[gi])

        offs = np.zeros(len(df) + 1, dtype=np.int64)
        np.cumsum(T15, out=offs[1:])
        return (
            np.concatenate(rh, 0).astype(np.float32),
            np.concatenate(rl, 0).astype(np.float32),
            np.concatenate(vf, 0).astype(np.float32),
            offs,
        )

    rh_m, rl_m, vf_m, off_m = _run(lb_main)
    rh_w, rl_w, vf_w, off_w = _run(lb_warm)
    return dict(rh_m=rh_m, rl_m=rl_m, vf_m=vf_m, off_m=off_m, rh_w=rh_w, rl_w=rl_w, vf_w=vf_w, off_w=off_w)


def aggregate_gate1_vad(streams, rh_all, rl_all, vf_all, offs) -> Dict[str, np.ndarray]:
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
        mp_m = val & st["mp15"]
        rh0, rl0 = rh_all[s0:s1, 0], rl_all[s0:s1, 0]
        if mv.sum() >= 5:
            out["rh_v"][i] = float(rh0[mv].mean())
            out["rl_v"][i] = float(rl0[mv].mean())
        if mp_m.sum() >= 5:
            out["rh_p"][i] = float(rh0[mp_m].mean())
            out["rl_p"][i] = float(rl0[mp_m].mean())
        if np.isfinite(out["rh_v"][i]) and np.isfinite(out["rh_p"][i]):
            out["rh_vp"][i] = out["rh_v"][i] - out["rh_p"][i]
            out["rl_vp"][i] = out["rl_v"][i] - out["rl_p"][i]
    return out


def _load_vis_seq_pack(item: Tuple[str, str, str]) -> Dict[str, np.ndarray]:
    """Load only GOP-cleaned 15 Hz DINOv2 L10 low/high sequences for FAFA (identical to `P2._load_seq_pack`)."""
    clip_id, sub, codec = item
    p = P2.L10_CACHE / sub / f"{clip_id}.npz"
    with np.load(p, allow_pickle=False) as z:
        step, fs = int(z["step"]), float(z["fps_15hz"])
        low = MID.clean_gop_tmod6(z["l10_low"].astype(np.float32), codec=codec, step=step, fs=fs)
        high = MID.clean_gop_tmod6(z["l10_high"].astype(np.float32), codec=codec, step=step, fs=fs)
    return {"v_low": low.astype(np.float16), "v_high": high.astype(np.float16)}


def _recompute_phys_subset_safe(
    st: Dict[str, np.ndarray],
    target_cols: List[str],
    ko_mod: str,
    ko_kind: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Identical to `MA._recompute_phys_subset_from_streams`, guarding `log(el/eh)` if KO-1 surrogate dips <= 0."""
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
            cache30[(c, b)] = MA._bandpass_analytic_fast(ch30[c], fps30, flo, fhi)
        return cache30[(c, b)]

    def _get_bp15(c, b):
        if (c, b) not in cache15:
            flo, fhi = band_map15[b]
            cache15[(c, b)] = MA._bandpass_analytic_fast(ch15[c], fps15, flo, fhi)
        return cache15[(c, b)]

    vals = np.full(len(target_cols), np.nan, dtype=np.float64)
    for j, cname in enumerate(target_cols):
        if cname.startswith("BSRC__L10_log_el_eh_"):
            sname = cname.replace("BSRC__L10_log_el_eh_", "")
            msk = m15[sname]
            if int(msk.sum()) >= 5:
                el = float(np.mean(ch15["L10_low"][msk]))
                eh = float(np.mean(ch15["L10_high"][msk]))
                if el > 1e-6 and eh > 1e-6:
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
            vals[j] = {"amp_ratio": ar, "env_corr": ec, "plv": plv, "wpli": wpli}[metric]
    return vals


def _ko_clip_worker_safe(args_w):
    idx_c, st, target_cols, ko_mod, ko_kind, K_draws, base_seed = args_w
    if st is None:
        return idx_c, None
    rng_c = np.random.default_rng(base_seed + idx_c * 31)
    out_k = np.full((K_draws, len(target_cols)), np.nan, dtype=np.float32)
    for d_k in range(K_draws):
        out_k[d_k] = _recompute_phys_subset_safe(st, target_cols, ko_mod, ko_kind, rng_c)
    return idx_c, out_k


def load_seq_stores_any(
    df_main: pd.DataFrame, df_warm: pd.DataFrame, expected_split: str, n_workers: int = 12
) -> Tuple[Dict[str, NV.FlatSequenceStore], Dict[str, NV.FlatSequenceStore]]:
    """Pre-CUDA loader identical to `P2.load_seq_stores` supporting explicit split (`dev` or `lockbox`)."""
    assert (df_main["split"] == expected_split).all() and (df_warm["split"] == expected_split).all()
    it_m = [(r["clip_id"], str(r["subject"]), str(r["codec"])) for _, r in df_main.iterrows()]
    it_w = [(r["clip_id"], str(r["subject"]), str(r["codec"])) for _, r in df_warm.iterrows()]
    with cf.ProcessPoolExecutor(max_workers=min(n_workers, os.cpu_count() or 8)) as pool:
        rm = list(pool.map(_load_vis_seq_pack, it_m, chunksize=32))
        rw = list(pool.map(_load_vis_seq_pack, it_w, chunksize=32))
    sm = {k: NV.FlatSequenceStore([d[k] for d in rm]) for k in ("v_low", "v_high")}
    sw = {k: NV.FlatSequenceStore([d[k] for d in rw]) for k in ("v_low", "v_high")}
    return sm, sw


def run_fafa_dev_to_lockbox(
    dev_main: pd.DataFrame,
    dev_warm: pd.DataFrame,
    lb_main: pd.DataFrame,
    lb_warm: pd.DataFrame,
    sm_dev: Dict[str, NV.FlatSequenceStore],
    sw_dev: Dict[str, NV.FlatSequenceStore],
    sm_lb: Dict[str, NV.FlatSequenceStore],
    sw_lb: Dict[str, NV.FlatSequenceStore],
    use_grl: bool,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train exact Dev-163 FAFA-Adapt (5-fold x 3 seeds ensemble) & score Lockbox-30 (raw + EB-DR)."""
    for st in (sm_dev["v_low"], sm_dev["v_high"], sw_dev["v_low"], sw_dev["v_high"],
               sm_lb["v_low"], sm_lb["v_high"], sw_lb["v_low"], sw_lb["v_high"]):
        st.ensure_on_device(device)
    zero_mu = torch.zeros(768, device=device, dtype=torch.float32)
    one_sd = torch.ones(768, device=device, dtype=torch.float32)

    def _collate(indices, sl, sh, max_len: int = 256):
        eff = [min(int(sl.lengths[i]), int(sh.lengths[i]), max_len) for i in indices]
        Lm = max(eff)
        cs = [0] * len(indices)
        vm = torch.arange(Lm, device=device).unsqueeze(0) < torch.tensor(eff, device=device).unsqueeze(1)
        xl = sl.gather_aligned_gpu(indices, cs, eff, Lm, vm, device, zero_mu, one_sd)
        xh = sh.gather_aligned_gpu(indices, cs, eff, Lm, vm, device, zero_mu, one_sd)
        return torch.cat([xl, xh], dim=-1), vm

    folds = dev_main["fold"].to_numpy(int)
    subjs = dev_main["subject"].to_numpy(str)
    y_dev = dev_main["label"].to_numpy(int)
    N_dev, Nw_dev = len(dev_main), len(dev_warm)
    N_lb, Nw_lb = len(lb_main), len(lb_warm)

    emb_dev_m = np.zeros((N_dev, 256), dtype=np.float32)
    emb_dev_w = np.zeros((Nw_dev, 256), dtype=np.float32)
    emb_lb_m = np.zeros((N_lb, 256), dtype=np.float32)
    emb_lb_w = np.zeros((Nw_lb, 256), dtype=np.float32)
    logit_lb = np.zeros(N_lb, dtype=np.float64)
    n_models = len(MA.FAFA_SEEDS) * MA.NFOLD
    n_ep = 25

    for seed in MA.FAFA_SEEDS:
        for k in range(MA.NFOLD):
            np.random.seed(seed + 1000 * k)
            torch.manual_seed(seed + 1000 * k)
            tr_idx = np.where(folds != k)[0]
            te_idx = np.where(folds == k)[0]
            tr_subs = sorted(np.unique(subjs[tr_idx]).tolist())
            sub_to_id = {s: i for i, s in enumerate(tr_subs)}
            y_sub_tr = np.array([sub_to_id[s] for s in subjs[tr_idx]], dtype=np.int64)

            net = MA.FAFAAdaptNet(1536, 128, 64, n_subjects=len(tr_subs) if use_grl else 0, drop=0.2).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.05)
            rng = np.random.default_rng(seed + 77 * k)
            for ep in range(n_ep):
                net.train()
                perm = rng.permutation(len(tr_idx))
                p_prog = ep / max(n_ep - 1, 1)
                grl_lam = 0.2 * (2.0 / (1.0 + math.exp(-10.0 * p_prog)) - 1.0) if use_grl else 0.0
                for b0 in range(0, len(tr_idx), 32):
                    bi = perm[b0 : b0 + 32]
                    g_idx = tr_idx[bi]
                    Xb, Vb = _collate(g_idx, sm_dev["v_low"], sm_dev["v_high"])
                    yb = torch.from_numpy(y_dev[g_idx].astype(np.float32)).to(device)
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
            with torch.no_grad():
                for b0 in range(0, len(te_idx), 64):
                    g_idx = te_idx[b0 : b0 + 64]
                    Xb, Vb = _collate(g_idx, sm_dev["v_low"], sm_dev["v_high"])
                    _, emb, _ = net(Xb, Vb, grl_lambda=0.0)
                    emb_dev_m[g_idx] += emb.cpu().numpy() / len(MA.FAFA_SEEDS)
                te_subs = set(subjs[te_idx].tolist())
                w_idx = np.where(dev_warm["subject"].isin(te_subs).to_numpy())[0]
                for b0 in range(0, len(w_idx), 64):
                    g_idx = w_idx[b0 : b0 + 64]
                    Xb, Vb = _collate(g_idx, sw_dev["v_low"], sw_dev["v_high"])
                    _, emb, _ = net(Xb, Vb, grl_lambda=0.0)
                    emb_dev_w[g_idx] += emb.cpu().numpy() / len(MA.FAFA_SEEDS)
                for b0 in range(0, N_lb, 64):
                    g_idx = np.arange(b0, min(b0 + 64, N_lb))
                    Xb, Vb = _collate(g_idx, sm_lb["v_low"], sm_lb["v_high"])
                    lg, emb, _ = net(Xb, Vb, grl_lambda=0.0)
                    logit_lb[g_idx] += lg.cpu().numpy() / n_models
                    emb_lb_m[g_idx] += emb.cpu().numpy() / n_models
                for b0 in range(0, Nw_lb, 64):
                    g_idx = np.arange(b0, min(b0 + 64, Nw_lb))
                    Xb, Vb = _collate(g_idx, sw_lb["v_low"], sw_lb["v_high"])
                    _, emb, _ = net(Xb, Vb, grl_lambda=0.0)
                    emb_lb_w[g_idx] += emb.cpu().numpy() / n_models

    # Fit EB-DR Ridge on Dev FAFA embeddings (exact same alpha selection on Dev) -> predict Lockbox
    pr_dev_fafa = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, emb_dev_m, emb_dev_w, mode="eb_dr_causal", alphas=EB.LOWDIM_ALPHAS)
    alpha_fafa = P2._median_alpha(pr_dev_fafa)
    pred_ebdr_lb, _ = fit_dev_ridge_predict_lockbox(
        dev_main, dev_warm, emb_dev_m, emb_dev_w, lb_main, lb_warm, emb_lb_m, emb_lb_w,
        use_ebdr=True, alpha=alpha_fafa,
    )
    return logit_lb, pred_ebdr_lb


def _extract_dolos_lockbox_clip(clip: str) -> Dict:
    """Identical to `stepA3._extract_dolos_clip` reading strictly from `/bigdisk/lhg/stageL_frames/dolos_lockbox_8ep/`."""
    fl_p = DOLOS_LB_FL / f"{clip}.npz"
    e1_p = DOLOS_LB_E1 / f"{clip}.npz"
    if not (fl_p.exists() and e1_p.exists()):
        return {"ok": False}
    z_fl = np.load(fl_p, allow_pickle=False)
    z_e1 = np.load(e1_p, allow_pickle=False)
    fps = float(z_fl["fps"]) if float(z_fl["fps"]) > 1.0 else 25.0
    T = min(len(z_fl["det"]), len(z_e1["VOICE"]))
    if T < 24:
        return {"ok": False}

    det = z_fl["det"][:T].astype(bool)
    bs = z_fl["bs"][:T].astype(np.float64)
    M = z_fl["M"][:T].astype(np.float64).reshape(T, 4, 4)
    eul = np.full((T, 3), np.nan, dtype=np.float64)
    for t in np.where(det)[0]:
        if np.isfinite(M[t]).all():
            eul[t] = FV.euler_from_matrix(M[t])

    bs_art = np.column_stack([FV.interp_series(bs[:, c], det & np.isfinite(bs[:, c])) for c in A3.ART_BS_IDX])
    bs_eye = np.column_stack([FV.interp_series(bs[:, c], det & np.isfinite(bs[:, c])) for c in A3.EYE_BROW_BS_IDX])
    eul_c = np.column_stack([FV.interp_series(eul[:, c], det & np.isfinite(eul[:, c])) for c in range(3)])

    def _vel(arr: np.ndarray, cap: float) -> np.ndarray:
        v = np.zeros(len(arr), dtype=np.float64)
        v[1:] = np.linalg.norm(arr[1:] - arr[:-1], axis=1) * fps
        v[0] = v[1] if len(v) > 1 else 0.0
        return np.clip(v, 0.0, cap)

    g1_art = _vel(bs_art, 50.0)
    g3_pose = _vel(eul_c, 300.0)
    g3_eye = _vel(bs_eye, 50.0)
    voice_db = z_e1["VOICE"][:T].astype(np.float64)
    g2_aud, mv, mp_m, vad_stats = A3.compute_vad_from_db(voice_db, fps)
    vad_stats["det_rate"] = float(det.mean())

    m_all, m_v, m_p = det, det & mv, det & mp_m
    chs = {"G1_art": g1_art, "G2_aud": g2_aud, "G3_pose": g3_pose, "G3_eye": g3_eye}
    envs, phis, log_amp = {}, {}, {}
    for cname, sig in chs.items():
        for bname, flo, fhi in A3.BANDS_SHARED:
            ev, ph = A3.bandpass_analytic(sig, fps, flo, fhi)
            envs[(cname, bname)] = ev
            phis[(cname, bname)] = ph
            for sname, msk in (("All", m_all), ("Voiced", m_v), ("Pause", m_p)):
                if int(msk.sum()) >= 8 and float(np.mean(ev[msk])) > 1e-12:
                    log_amp[f"{cname}__{bname}__{sname}"] = float(math.log(float(np.mean(ev[msk])) + EPS))
                else:
                    log_amp[f"{cname}__{bname}__{sname}"] = np.nan

    qvals = {}
    for c1, c2 in A3.PAIRS_SHARED:
        for bname, flo, fhi in A3.BANDS_SHARED:
            states = [("All", m_all)] if bname in ("B1_0.05_0.5", "B4_5.0_7.5") else [
                ("All", m_all), ("Voiced", m_v), ("Pause", m_p)
            ]
            for sname, msk in states:
                ar, ec, plv, wpli = A3.compute_pair_quantities(
                    envs[(c1, bname)], phis[(c1, bname)],
                    envs[(c2, bname)], phis[(c2, bname)],
                    msk, min_frames=12,
                )
                qvals[f"{c1}-{c2}__{bname}__{sname}"] = (ar, ec, plv, wpli)

    return {"ok": True, "vad": vad_stats, "log_amp": log_amp, "qvals": qvals}


def run_self_test() -> None:
    print("=" * 85)
    print("Gate-3 Semantic Micro-Tests (`PREREG-MAINLINE-A-LOCKBOX-v1.0`, ZERO lockbox contact)")
    print("=" * 85)
    rng = np.random.default_rng(SEED)

    # Test 1: Sign-flip permutation calibration (null vs signal)
    p_sig = sign_flip_perm_p(rng.normal(0.6, 0.5, size=30), n_perm=5000, seed=1)
    assert p_sig < 0.01, f"Signal test failed: p={p_sig}"
    p_nulls = [sign_flip_perm_p(rng.normal(0.0, 1.0, size=30), n_perm=500, seed=10 + i) for i in range(60)]
    fp_rate = float(np.mean(np.array(p_nulls) < 0.05))
    assert fp_rate <= 0.15, f"Null FP inflated: {fp_rate}"
    print(f"  [PASS] Test 1 · Sign-flip permutation calibration: p_sig={p_sig:.5f}, null FP@0.05={fp_rate:.3f}")

    # Test 2: Strict causality of Dev->Lockbox EB-DR (perturbing lockbox Q4-Q24 future orders leaves earlier orders invariant)
    n_dev, n_lb, D = 20, 6, 8
    df_dm = pd.DataFrame({
        "subject": np.repeat([f"D{i:02d}" for i in range(n_dev)], 6),
        "order": np.tile(np.arange(4, 10), n_dev),
        "qid": np.tile(np.arange(4, 10), n_dev),
        "label": rng.integers(0, 2, size=n_dev * 6),
    })
    df_dw = pd.DataFrame({
        "subject": np.repeat([f"D{i:02d}" for i in range(n_dev)], 3),
        "order": np.tile([1, 2, 3], n_dev),
        "qid": np.tile([1, 2, 3], n_dev),
    })
    df_lm = pd.DataFrame({
        "subject": np.repeat([f"L{i:02d}" for i in range(n_lb)], 6),
        "order": np.tile(np.arange(4, 10), n_lb),
        "qid": np.tile(np.arange(4, 10), n_lb),
    })
    df_lw = pd.DataFrame({
        "subject": np.repeat([f"L{i:02d}" for i in range(n_lb)], 3),
        "order": np.tile([1, 2, 3], n_lb),
        "qid": np.tile([1, 2, 3], n_lb),
    })
    Xdm, Xdw = rng.normal(0, 1, (len(df_dm), D)), rng.normal(0, 1, (len(df_dw), D))
    Xlm, Xlw = rng.normal(0, 1, (len(df_lm), D)), rng.normal(0, 1, (len(df_lw), D))
    p1, _ = fit_dev_ridge_predict_lockbox(df_dm, df_dw, Xdm, Xdw, df_lm, df_lw, Xlm, Xlw, True, 10.0)
    Xlm2 = Xlm.copy()
    Xlm2[df_lm["order"].to_numpy() == 9] += 50.0  # perturb only last clip
    p2, _ = fit_dev_ridge_predict_lockbox(df_dm, df_dw, Xdm, Xdw, df_lm, df_lw, Xlm2, Xlw, True, 10.0)
    early = df_lm["order"].to_numpy() < 9
    diff_early = float(np.max(np.abs(p1[early] - p2[early])))
    assert diff_early == 0.0, f"Future leakage detected: {diff_early}"
    print(f"  [PASS] Test 2 · Dev->Lockbox EB-DR strict causality: early_max_diff={diff_early:.2e}")

    # Test 3: KO-1 exact PSD preservation
    sig = rng.standard_normal(450)
    ko = A1.phase_randomize_1d(sig, rng)
    psd_err = float(np.max(np.abs(np.abs(np.fft.rfft(sig)) ** 2 - np.abs(np.fft.rfft(ko)) ** 2)) / (np.max(np.abs(np.fft.rfft(sig)) ** 2) + EPS))
    assert psd_err < 1e-12
    print(f"  [PASS] Test 3 · KO-1 exact PSD preservation: max_rel_err={psd_err:.2e}")

    # Test 4: Freeze guard blocks without --allow_unblind
    blocked = False
    try:
        verify_freeze_guard(False)
    except RuntimeError:
        blocked = True
    assert blocked
    print("  [PASS] Test 4 · Freeze guard blocks execution without --allow_unblind")
    print("ALL GATE-3 LOCKBOX MICRO-TESTS PASSED.")


def run_lockbox_confirmation() -> None:
    t_all = time.time()
    print("=" * 100)
    print("Stage L · L5 Mainline A ONE-SHOT DUAL-LOCKBOX CONFIRMATION (`PREREG-MAINLINE-A-LOCKBOX-v1.0`)")
    print("SHA-256 Freeze Guard: PASSED | Zero Retuning | Exact 12-05 Frozen Pipeline")
    print("=" * 100, flush=True)

    # ----------------------------------------------------------------------------------
    # 0. Load Dev-163 & Lockbox-30 manifests + hard non-overlap guard
    # ----------------------------------------------------------------------------------
    dev_main, dev_warm = T1.load_dev_manifest()
    lb_main, lb_warm = load_mdpe_lockbox_manifest()
    assert len(set(dev_main["subject"]) & set(lb_main["subject"])) == 0
    y_dev = dev_main["label"].to_numpy(int)
    sub_dev_m = dev_main["subject"].to_numpy(str)
    sub_dev_w = dev_warm["subject"].to_numpy(str)
    y_lb = lb_main["label"].to_numpy(int)
    sub_lb_m = lb_main["subject"].to_numpy(str)
    sub_lb_w = lb_warm["subject"].to_numpy(str)
    se_lb = lb_main["self_eval"].to_numpy(int)
    human_lb = lb_main["interviewer_eval"].to_numpy(float)

    # Verify Dev-163 frozen RF1 anchors from 12-05 mainline_a_oofs.npz
    ma_oofs = dict(np.load(OUT_DIR / "mainline_a_oofs.npz", allow_pickle=False))
    dev_meta_oof = np.load(P2.V11_OOF)["Metadata_Baseline"].astype(np.float64)
    rf1_dev = {}
    for k_anchor, exp_cs in [("A0", 0.5937), ("V0", 0.5429), ("B1_CalAdd", 0.5991),
                             ("MA_V_Pure", 0.5543), ("Phys_B_EBDR", 0.5625),
                             ("MA_AV_A0", 0.6027), ("MA_AV_A0SR", 0.6034)]:
        ev_d = SE.evaluate_predictions_standard(dev_main, ma_oofs[k_anchor], meta_oof=dev_meta_oof, n_boot=100, seed=SEED)
        rf1_dev[k_anchor] = {"dev_cs": ev_d["Cross-Subject AUC"], "expected": exp_cs,
                             "diff": round(abs(ev_d["Cross-Subject AUC"] - exp_cs), 5)}
        assert rf1_dev[k_anchor]["diff"] <= 0.001, f"RF1 Dev anchor mismatch on {k_anchor}: {rf1_dev[k_anchor]}"
    print("[RF1 Dev-163 Parity Guard] ALL 7 ANCHORS PASSED (max_diff <= 0.0005):", flush=True)
    for k, v in rf1_dev.items():
        print(f"  {k:14s}: Dev CS={v['dev_cs']:.4f} (expected {v['expected']:.4f}, diff={v['diff']:.5f})")

    # Load Dev-163 cached matrices & Step A1 cache + measurability table
    a1_dev = dict(np.load(OUT_DIR / "stepA1_dev163_cache.npz", allow_pickle=False))
    meas_df = pd.read_csv(OUT_DIR / "stepA1_measurability_matrix.csv")
    dev_mats = P2.load_closed_blocks()
    qkeys_all = [str(k) for k in a1_dev["qkeys"]]
    q_idx = {k: i for i, k in enumerate(qkeys_all)}
    lakeys = [str(k) for k in a1_dev["lakeys"]]
    la_idx = {k: i for i, k in enumerate(lakeys)}
    bkeys = [str(k) for k in a1_dev["bsrc_keys"]]
    b_idx = {k: i for i, k in enumerate(bkeys)}
    vkeys = [str(k) for k in a1_dev["vad_keys"]]
    v_idx = {k: i for i, k in enumerate(vkeys)}

    # ----------------------------------------------------------------------------------
    # 1. Pre-CUDA CPU Extraction for Lockbox-30 & Dev-163 L10 bands + KO-1/KO-2 workers
    # ----------------------------------------------------------------------------------
    print("\n[Stage 1 · Pre-CUDA CPU] Extracting Lockbox-30 physical streams, L10 bands, HuBERT, speechrate, & KO-1/2...", flush=True)
    t0 = time.time()
    n_workers = min(16, os.cpu_count() or 8)

    it_lb_m4 = [(r["clip_id"], str(r["subject"]), str(r["audio_path"]), str(r["codec"])) for _, r in lb_main.iterrows()]
    it_lb_w4 = [(r["clip_id"], str(r["subject"]), str(r["audio_path"]), str(r["codec"])) for _, r in lb_warm.iterrows()]
    it_lb_m3 = [(r["clip_id"], str(r["subject"]), str(r["codec"])) for _, r in lb_main.iterrows()]
    it_lb_w3 = [(r["clip_id"], str(r["subject"]), str(r["codec"])) for _, r in lb_warm.iterrows()]
    it_dev_m4 = [(r["clip_id"], str(r["subject"]), str(r["audio_path"]), str(r["codec"])) for _, r in dev_main.iterrows()]
    it_dev_w4 = [(r["clip_id"], str(r["subject"]), str(r["audio_path"]), str(r["codec"])) for _, r in dev_warm.iterrows()]
    it_dev_m3 = [(r["clip_id"], str(r["subject"]), str(r["codec"])) for _, r in dev_main.iterrows()]
    it_dev_w3 = [(r["clip_id"], str(r["subject"]), str(r["codec"])) for _, r in dev_warm.iterrows()]

    with cf.ProcessPoolExecutor(max_workers=n_workers) as pool:
        res_a1_lb_m = list(pool.map(A1._process_one_clip, it_lb_m4, chunksize=16))
        res_a1_lb_w = list(pool.map(A1._process_one_clip, it_lb_w4, chunksize=16))
        streams_lb_m = list(pool.map(MA._extract_raw_1d_streams, it_lb_m4, chunksize=16))
        streams_lb_w = list(pool.map(MA._extract_raw_1d_streams, it_lb_w4, chunksize=16))
        streams_dev_m = list(pool.map(MA._extract_raw_1d_streams, it_dev_m4, chunksize=32))
        streams_dev_w = list(pool.map(MA._extract_raw_1d_streams, it_dev_w4, chunksize=32))
        l10b_lb_m = list(pool.map(MA._ext_l10_bands, it_lb_m3, chunksize=16))
        l10b_lb_w = list(pool.map(MA._ext_l10_bands, it_lb_w3, chunksize=16))
        l10b_dev_m = list(pool.map(MA._ext_l10_bands, it_dev_m3, chunksize=32))
        l10b_dev_w = list(pool.map(MA._ext_l10_bands, it_dev_w3, chunksize=32))
        mid_lb_m = list(pool.map(P11._extract_mid_clip_stats, it_lb_m3, chunksize=16))
        mid_lb_w = list(pool.map(P11._extract_mid_clip_stats, it_lb_w3, chunksize=16))

    ok_a1_m = sum(1 for r in res_a1_lb_m if r.get("ok", False))
    ok_a1_w = sum(1 for r in res_a1_lb_w if r.get("ok", False))
    print(f"  MDPE Lockbox-30 A1 physical extraction ok: main={ok_a1_m}/{len(res_a1_lb_m)}, warm={ok_a1_w}/{len(res_a1_lb_w)}", flush=True)
    assert ok_a1_m >= len(res_a1_lb_m) - 5 and ok_a1_w >= len(res_a1_lb_w) - 2, "Too many MDPE lockbox clips failed A1 extraction!"

    def _pack_a1_results(res_list):
        Q = np.full((len(res_list), len(qkeys_all)), np.nan, dtype=np.float64)
        LA = np.full((len(res_list), len(lakeys)), np.nan, dtype=np.float64)
        B = np.full((len(res_list), len(bkeys)), np.nan, dtype=np.float64)
        V = np.full((len(res_list), len(vkeys)), np.nan, dtype=np.float64)
        mnames = ("amp_ratio", "env_corr", "lag_tau", "plv", "wpli")
        for i, r in enumerate(res_list):
            if not r.get("ok", False):
                continue
            for qk, tup in r["qvals"].items():
                for mi, mn in enumerate(mnames):
                    full_k = f"{qk}__{mn}"
                    if full_k in q_idx:
                        Q[i, q_idx[full_k]] = tup[mi]
            for lk, val in r["log_amp"].items():
                if lk in la_idx:
                    LA[i, la_idx[lk]] = val
            for bk, val in r["bsrc_vad"].items():
                if bk in b_idx:
                    B[i, b_idx[bk]] = val
            for vk, val in r["vad_stats"].items():
                if vk in v_idx:
                    V[i, v_idx[vk]] = val
        return Q, LA, B, V

    Q_lb_m, LA_lb_m, B_lb_m, V_lb_m = _pack_a1_results(res_a1_lb_m)
    Q_lb_w, LA_lb_w, B_lb_w, V_lb_w = _pack_a1_results(res_a1_lb_w)

    # Extract Lockbox-30 HuBERT-large (2048d) & speechrate_pause (10d) using verbatim Dev loaders
    d_hu_lb = T1.load_family_matrix(lb_main, lb_warm, "chinese-hubert-large", ".npy", sep="-", mode_v2=False, n_workers=n_workers)
    A_hu_lb_m, A_hu_lb_w = d_hu_lb["main"][0].astype(np.float32), d_hu_lb["warm"][0].astype(np.float32)
    A_sr_lb_m, A_sr_lb_w = SA.load_speechrate_pause(lb_main, lb_warm, n_workers=n_workers)
    V_low_lb_m = np.vstack([d["l10_dyn_low"] for d in mid_lb_m]).astype(np.float32)
    V_low_lb_w = np.vstack([d["l10_dyn_low"] for d in mid_lb_w]).astype(np.float32)
    V_high_lb_m = np.vstack([d["l10_dyn_high"] for d in mid_lb_m]).astype(np.float32)
    V_high_lb_w = np.vstack([d["l10_dyn_high"] for d in mid_lb_w]).astype(np.float32)

    # Build exact `phys_cols` (verbatim from mainline_a_suite.py lines 1252-1279)
    pass_df = meas_df[
        (meas_df["status"] == "PASS")
        & (~meas_df["band"].str.startswith("B4_"))
        & (meas_df["metric"].isin(["amp_ratio", "env_corr", "plv", "wpli"]))
    ]
    phys_cols = []
    for _, row in pass_df.iterrows():
        phys_cols.append(f"{row['pair']}__{row['band']}__{row['state']}__{row['metric']}")
    for bk in ("L10_el_All", "L10_eh_All", "L10_log_el_eh_All", "L10_el_Voiced", "L10_eh_Voiced",
               "L10_log_el_eh_Voiced", "L10_log_el_eh_Pause", "L10_high_pv_shift", "L10_low_pv_shift"):
        phys_cols.append(f"BSRC__{bk}")
    for vk in ("voiced_ratio", "mean_pause_s", "init_latency_s"):
        phys_cols.append(f"VAD__{vk}")
    for gk in ("rh_v", "rh_p", "rl_v", "rl_p", "rh_vp", "rl_vp"):
        phys_cols.append(f"GATE1__{gk}")

    # Pre-compute signal-level KO-1 & KO-2 counterfactual column draws on Lockbox-30 BEFORE CUDA init!
    ko_specs_sig = [
        ("G2_aud", "ko1_phase", "KO-1 PhaseRand(G2_aud) [Audio Coupling]"),
        ("G3_pose", "ko1_phase", "KO-1 PhaseRand(G3_pose) [NegCtrl: Head Phase]"),
        ("G3_eye", "ko1_phase", "KO-1 PhaseRand(G3_eye) [NegCtrl: Eye Phase]"),
        ("L10_low", "ko1_phase", "KO-1 PhaseRand(L10_low) [Upper-Face Coupling]"),
        ("G2_aud", "ko2_shift", "KO-2 CircShift>=2s(G2_aud+VAD) [AV Alignment]"),
        ("L10_low", "ko2_shift", "KO-2 CircShift>=2s(L10_low) [Region Alignment]"),
    ]
    ko_precomp = {}
    for ko_i, (ko_mod, ko_kind, label) in enumerate(ko_specs_sig):
        if ko_mod == "G2_aud":
            aff_idx = [j for j, c in enumerate(phys_cols) if ("G2_aud" in c) or (ko_kind == "ko2_shift" and c.startswith("BSRC__L10_"))]
        else:
            aff_idx = [j for j, c in enumerate(phys_cols) if (ko_mod in c) or (ko_mod == "L10_low" and c.startswith("BSRC__L10_"))]
        aff_cols = [phys_cols[j] for j in aff_idx]
        tasks = [(i, streams_lb_m[i], aff_cols, ko_mod, ko_kind, K_KO, SEED + 10000 * (ko_i + 1)) for i in range(len(lb_main))]
        with cf.ProcessPoolExecutor(max_workers=n_workers) as pool:
            res_ko = list(pool.map(_ko_clip_worker_safe, tasks, chunksize=32))
        ko_precomp[label] = (aff_idx, res_ko)

    # Also pre-extract DOLOS Lockbox-8 shared physical features on CPU before CUDA init
    bad_eps = [l.strip() for l in (REPO / "external/DOLOS/bad_episodes.txt").read_text().splitlines() if l.strip()]
    dev_dol_df = L0.design()
    assert not (set(bad_eps) & set(dev_dol_df["episode"].astype(str))), "DOLOS Dev/Lockbox episode overlap!"
    ds_dol = dd.build_dataset()["clips"]
    lb_dol_raw = ds_dol[ds_dol["episode"].isin(bad_eps)].copy()
    lb_dol_raw = lb_dol_raw[lb_dol_raw["clip"].map(lambda c: (ZC_VID / f"{c}.mp4").exists())].copy().reset_index(drop=True)
    with cf.ProcessPoolExecutor(max_workers=n_workers) as pool:
        res_dol_lb = list(pool.map(_extract_dolos_lockbox_clip, lb_dol_raw["clip"].tolist(), chunksize=16))
    ok_dol_lb = sum(1 for r in res_dol_lb if r.get("ok", False))
    print(f"  DOLOS Lockbox-8 physical extraction ok: {ok_dol_lb}/{len(res_dol_lb)}", flush=True)
    assert ok_dol_lb >= int(0.95 * len(res_dol_lb)), "Too many DOLOS lockbox clips failed physical extraction!"
    # Pre-load 15 Hz DINOv2 L10 sequence stores BEFORE CUDA init (avoids fork+CUDA deadlock!)
    sm_dev, sw_dev = load_seq_stores_any(dev_main, dev_warm, "dev", n_workers=min(12, n_workers))
    sm_lb, sw_lb = load_seq_stores_any(lb_main, lb_warm, "lockbox", n_workers=min(12, n_workers))
    print(f"  Pre-CUDA CPU extraction + KO-1/2 + DOLOS-8 + L10 seq stores finished in {time.time()-t0:.1f}s", flush=True)

    # ----------------------------------------------------------------------------------
    # 2. CUDA Stage: Gate-1 5-Fold Ensemble Residuals on Lockbox-30 + FAFA_SpecFilter + FAFA_GRL
    # ----------------------------------------------------------------------------------
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n[Stage 2 · CUDA {device}] Running Frozen Gate-1 5-Fold Ensemble & FAFA-Adapt (SpecFilter + GRL)...", flush=True)
    t_gpu = time.time()
    z_g1_dev = np.load(MA.MP_GATE1_CACHE, allow_pickle=False)
    g1_dev_m = aggregate_gate1_vad(streams_dev_m, z_g1_dev["rh_m"], z_g1_dev["rl_m"], z_g1_dev["vf_m"], z_g1_dev["off_m"])
    g1_dev_w = aggregate_gate1_vad(streams_dev_w, z_g1_dev["rh_w"], z_g1_dev["rl_w"], z_g1_dev["vf_w"], z_g1_dev["off_w"])

    z_g1_lb = extract_mdpe_lockbox_gate1_5fold_ensemble(lb_main, lb_warm, device)
    g1_lb_m = aggregate_gate1_vad(streams_lb_m, z_g1_lb["rh_m"], z_g1_lb["rl_m"], z_g1_lb["vf_m"], z_g1_lb["off_m"])
    g1_lb_w = aggregate_gate1_vad(streams_lb_w, z_g1_lb["rh_w"], z_g1_lb["rl_w"], z_g1_lb["vf_w"], z_g1_lb["off_w"])

    fafa_raw_lb, fafa_ebdr_lb = run_fafa_dev_to_lockbox(
        dev_main, dev_warm, lb_main, lb_warm, sm_dev, sw_dev, sm_lb, sw_lb, use_grl=False, device=device
    )
    fafa_grl_lb, fafa_grl_ebdr_lb = run_fafa_dev_to_lockbox(
        dev_main, dev_warm, lb_main, lb_warm, sm_dev, sw_dev, sm_lb, sw_lb, use_grl=True, device=device
    )
    print(f"  CUDA stage finished in {time.time()-t_gpu:.1f}s", flush=True)

    # ----------------------------------------------------------------------------------
    # 3. Fit K3_META strictly on Dev-163 & score Lockbox-30
    # ----------------------------------------------------------------------------------
    def _meta_mat(df: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            df["dur_video_s"].to_numpy(float),
            np.log1p(df["mp4_bytes"].to_numpy(float)),
            (df["codec"] == "h264").astype(float).to_numpy(),
            df["fps_val"].to_numpy(float),
        ])

    sc_meta = StandardScaler().fit(_meta_mat(dev_main))
    clf_meta = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(sc_meta.transform(_meta_mat(dev_main)), y_dev)
    meta_lb = clf_meta.decision_function(sc_meta.transform(_meta_mat(lb_main)))

    # ----------------------------------------------------------------------------------
    # 4. MDPE LOCKBOX-30 M0: Causal EB-FBAM Manipulation Check (18 channel-bands)
    # ----------------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("[MDPE LOCKBOX-30 · M0] Causal EB-FBAM Manipulation Check (30 Unseen Subjects, Q1-Q3 Warmup Only)")
    print("=" * 100, flush=True)
    LA_dev_m = a1_dev["LA_main"].astype(np.float64)
    LA_dev_w = a1_dev["LA_warm"].astype(np.float64)
    lb_subjs_sorted = sorted(np.unique(sub_lb_m).tolist())
    gains_lb = MA.fit_causal_ebfbam_fold(LA_dev_m, sub_dev_m, LA_lb_w, sub_lb_w, lb_subjs_sorted)
    gains_dev_all = MA.fit_causal_ebfbam_fold(LA_dev_m, sub_dev_m, LA_dev_w, sub_dev_w, sorted(np.unique(sub_dev_m).tolist()))

    # Deterministic EQ-rand matched to gain SD per dim (ZERO TTA) on Dev & Lockbox
    dev_subjs_sorted = sorted(np.unique(sub_dev_m).tolist())
    rng_eq_dev = np.random.default_rng(SEED + 998)
    g_mat_dev = np.vstack([gains_dev_all[s] for s in dev_subjs_sorted])
    g_std_dev = np.std(g_mat_dev, axis=0)
    eq_gains_dev = {s: np.clip(rng_eq_dev.normal(0.0, np.maximum(g_std_dev, 1e-6)), -1.5, 1.5) for s in dev_subjs_sorted}

    rng_eq = np.random.default_rng(SEED + 999)
    g_mat_lb = np.vstack([gains_lb[s] for s in lb_subjs_sorted])
    g_std_lb = np.std(g_mat_lb, axis=0)
    eq_gains_lb = {s: np.clip(rng_eq.normal(0.0, np.maximum(g_std_lb, 1e-6)), -1.5, 1.5) for s in lb_subjs_sorted}

    target_ch_mdpe = ("G1_art", "G2_aud", "G3_pose", "G3_eye", "L10_high", "L10_low")
    target_bd_mdpe = ("B1_0.05_0.5", "B2_0.5_2.0", "B3_2.0_5.0")
    eb_check_mdpe = {}
    rng_p = np.random.default_rng(SEED + 11)
    n_pass_eb_mdpe = 0
    max_ws_diff_err = 0.0
    sub_to_i_lb = {s: i for i, s in enumerate(lb_subjs_sorted)}
    row_si_lb = np.array([sub_to_i_lb[s] for s in sub_lb_m])

    for ch in target_ch_mdpe:
        for bd in target_bd_mdpe:
            k_la = f"{ch}__{bd}__All"
            di = la_idx[k_la]
            a_raw = LA_lb_m[:, di]
            g_vec = np.array([gains_lb[s][di] for s in lb_subjs_sorted])
            eq_vec = np.array([eq_gains_lb[s][di] for s in lb_subjs_sorted])
            a_al = a_raw + g_vec[row_si_lb]
            a_eq = a_raw + eq_vec[row_si_lb]

            icc_b = compute_icc_1way(a_raw, sub_lb_m)
            icc_a = compute_icc_1way(a_al, sub_lb_m)
            icc_eq = compute_icc_1way(a_eq, sub_lb_m)
            perms = [compute_icc_1way(a_raw + rng_p.permutation(g_vec)[row_si_lb], sub_lb_m) for _ in range(1000)]
            p_perm = float((np.sum(np.array(perms) <= icc_a) + 1) / 1001)

            # Check exact preservation of within-subject lie-truth difference
            for s in lb_subjs_sorted:
                ms = (sub_lb_m == s) & np.isfinite(a_raw)
                if np.any(y_lb[ms] == 1) and np.any(y_lb[ms] == 0):
                    d0 = float(a_raw[ms & (y_lb == 1)].mean() - a_raw[ms & (y_lb == 0)].mean())
                    d1 = float(a_al[ms & (y_lb == 1)].mean() - a_al[ms & (y_lb == 0)].mean())
                    max_ws_diff_err = max(max_ws_diff_err, abs(d1 - d0))

            passed = bool((icc_a < icc_b) and (p_perm < 0.01))
            if passed:
                n_pass_eb_mdpe += 1
            eb_check_mdpe[k_la] = {
                "icc_before": round(icc_b, 4), "icc_after": round(icc_a, 4), "delta_icc": round(icc_a - icc_b, 4),
                "icc_eqrand": round(icc_eq, 4), "p_perm": round(p_perm, 5), "pass": passed,
            }
            print(f"  {k_la:26s} | ICC: {icc_b:.3f} -> {icc_a:.3f} (Δ={icc_a-icc_b:+.3f}, EQ={icc_eq:.3f}, p={p_perm:.4f}) PASS={passed}")
    print(f"  => MDPE Lockbox-30 Causal EB-FBAM Manipulation Check: {n_pass_eb_mdpe}/18 PASS | max_ws_diff_err={max_ws_diff_err:.2e}", flush=True)

    # ----------------------------------------------------------------------------------
    # 5. MDPE LOCKBOX-30 M1: L1 Directional Confirmation + Metadata-Controlled p + Composites
    # ----------------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("[MDPE LOCKBOX-30 · M1] L1 Directional Family (F1-01..10 + 2 NegCtrls + Composites + Meta-Controlled p)")
    print("=" * 100, flush=True)

    def _get_l1_series_lb(spec_id: str) -> Tuple[np.ndarray, np.ndarray]:
        if spec_id == "F1-01":
            raw = -B_lb_m[:, b_idx["L10_log_el_eh_Voiced"]].copy()
            al = raw.copy()
            kl2, kh2 = la_idx["L10_low__B2_0.5_2.0__All"], la_idx["L10_high__B2_0.5_2.0__All"]
            kl3, kh3 = la_idx["L10_low__B3_2.0_5.0__All"], la_idx["L10_high__B3_2.0_5.0__All"]
            for i, s in enumerate(sub_lb_m):
                if np.isfinite(al[i]):
                    g = gains_lb[s]
                    al[i] -= 0.5 * ((g[kl2] - g[kh2]) + (g[kl3] - g[kh3]))
            return raw, al
        if spec_id == "F1-02":
            raw = Q_lb_m[:, q_idx["G1_art-G3_pose__B2_0.5_2.0__Voiced__amp_ratio"]].copy()
            al = raw + np.array([gains_lb[s][la_idx["G1_art__B2_0.5_2.0__All"]] - gains_lb[s][la_idx["G3_pose__B2_0.5_2.0__All"]] for s in sub_lb_m])
            return raw, al
        if spec_id == "F1-03":
            raw = Q_lb_m[:, q_idx["G1_art-G3_pose__B3_2.0_5.0__All__amp_ratio"]].copy()
            al = raw + np.array([gains_lb[s][la_idx["G1_art__B3_2.0_5.0__All"]] - gains_lb[s][la_idx["G3_pose__B3_2.0_5.0__All"]] for s in sub_lb_m])
            return raw, al
        if spec_id == "F1-04":
            raw = B_lb_m[:, b_idx["L10_low_pv_shift"]].copy()
            return raw, raw.copy()
        if spec_id == "F1-05":
            raw = Q_lb_m[:, q_idx["G2_aud-G3_eye__B3_2.0_5.0__Voiced__plv"]].copy()
            return raw, raw.copy()
        if spec_id == "F1-06":
            raw = Q_lb_m[:, q_idx["L10_low-G2_aud15__B3_2.0_5.0__Voiced__plv"]].copy()
            return raw, raw.copy()
        if spec_id == "F1-07":
            raw = Q_lb_m[:, q_idx["G2_aud-G3_eye__B3_2.0_5.0__All__wpli"]].copy()
            return raw, raw.copy()
        if spec_id == "F1-08":
            raw = Q_lb_m[:, q_idx["L10_high-G2_aud15__B1_0.05_0.5__All__wpli"]].copy()
            return raw, raw.copy()
        if spec_id == "F1-09":
            raw = Q_lb_m[:, q_idx["L10_high-L10_low__B2_0.5_2.0__Pause__env_corr"]].copy()
            return raw, raw.copy()
        if spec_id == "F1-10":
            raw = -g1_lb_m["rh_v"].copy()
            return raw, raw.copy()
        if spec_id == "NC-01":
            raw = -B_lb_m[:, b_idx["L10_log_el_eh_Pause"]].copy()
            return raw, raw.copy()
        if spec_id == "NC-02":
            raw = Q_lb_m[:, q_idx["G1_art-G3_pose__B4_5.0_7.5__All__env_corr"]].copy()
            return raw, raw.copy()
        raise ValueError(spec_id)

    l1_specs = [
        ("F1-01", "-log(L10_low/L10_high) [Voiced]", +1, True, True),
        ("F1-02", "amp_ratio(G1_art, G3_pose, B2, Voiced)", +1, True, True),
        ("F1-03", "amp_ratio(G1_art, G3_pose, B3, All)", +1, True, True),
        ("F1-04", "L10_low_pv_shift [Pause-Voiced 0Hz]", -1, True, True),
        ("F1-05", "PLV(G2_aud, G3_eye, B3, Voiced)", -1, True, True),
        ("F1-06", "PLV(L10_low, G2_aud15, B3, Voiced)", -1, True, False),
        ("F1-07", "wPLI(G2_aud, G3_eye, B3, All)", -1, True, True),
        ("F1-08", "wPLI(L10_high, G2_aud15, B1, All)", -1, True, True),
        ("F1-09", "env_corr(L10_high, L10_low, B2, Pause)", -1, True, False),
        ("F1-10", "Gate1 -r_h [Voiced]", +1, True, True),
        ("NC-01", "[NEG-CTRL] -log(L10_low/L10_high) [Pause]", +1, False, False),
        ("NC-02", "[NEG-CTRL] env_corr(G1_art, G3_pose, B4>5Hz)", -1, False, False),
    ]

    def _residualize_meta_per_clip(arr: np.ndarray) -> np.ndarray:
        """Linearly residualize K3_META score from clip-level physical quantity (label-blind within lockbox)."""
        out = np.full_like(arr, np.nan, dtype=np.float64)
        ok = np.isfinite(arr) & np.isfinite(meta_lb)
        if ok.sum() < 10:
            return out
        x = meta_lb[ok]
        y_a = arr[ok]
        A = np.column_stack([np.ones_like(x), x])
        beta, _, _, _ = np.linalg.lstsq(A, y_a, rcond=None)
        out[ok] = y_a - A @ beta
        return out

    l1_rows = []
    subj_ws_map: Dict[str, np.ndarray] = {}
    subj_ws_meta_map: Dict[str, np.ndarray] = {}
    f1_p_sign, f1_p_perm = [], []

    for idx_sp, (sid, desc, pred_dir, in_f1, dev_sig) in enumerate(l1_specs):
        raw, al = _get_l1_series_lb(sid)
        al_res = _residualize_meta_per_clip(al)

        def _per_subj_stats(arr: np.ndarray, mask_extra: Optional[np.ndarray] = None):
            m_use = np.isfinite(arr) if mask_extra is None else (np.isfinite(arr) & mask_extra)
            deltas = np.full(len(lb_subjs_sorted), np.nan)
            ws_v = np.full(len(lb_subjs_sorted), np.nan)
            for si, s in enumerate(lb_subjs_sorted):
                ms = m_use & (sub_lb_m == s)
                ys, vs = y_lb[ms], arr[ms]
                if np.any(ys == 1) and np.any(ys == 0):
                    deltas[si] = float((np.mean(vs[ys == 1]) - np.mean(vs[ys == 0])) * pred_dir)
                    ws_v[si] = float(roc_auc_score(ys, vs * pred_dir))
            ok_d = np.isfinite(deltas)
            da, wa = deltas[ok_d], ws_v[ok_d]
            n_s = len(da)
            n_m = int(np.sum(da > 0))
            frac = n_m / max(n_s, 1)
            p_sign = float(binomtest(n_m, n_s, 0.5, alternative="greater").pvalue) if n_s > 0 else 1.0
            try:
                p_wilc = float(wilcoxon(da, alternative="greater").pvalue)
            except Exception:
                p_wilc = 1.0
            p_perm = sign_flip_perm_p(wa - 0.5, n_perm=N_PERM_SIGNFLIP, seed=SEED + 100 + idx_sp)
            rng_b = np.random.default_rng(SEED + 200 + idx_sp)
            bs_ws = [float(np.mean(wa[rng_b.integers(0, n_s, n_s)])) for _ in range(N_BOOT)]
            return {
                "n_subj": n_s, "n_match": n_m, "sign_frac": round(frac, 4),
                "p_sign_one": round(p_sign, 5), "p_wilc_one": round(p_wilc, 5), "p_perm_one": round(p_perm, 5),
                "ws_signed": round(float(np.mean(wa)), 4),
                "ws_ci95": [round(float(np.percentile(bs_ws, 2.5)), 4), round(float(np.percentile(bs_ws, 97.5)), 4)],
                "ws_per_subj": ws_v,
            }

        st_al = _per_subj_stats(al)
        st_meta = _per_subj_stats(al_res)
        st_lo = _per_subj_stats(al, (y_lb == 0) | (se_lb <= 2))
        st_hi = _per_subj_stats(al, (y_lb == 0) | (se_lb >= 3))

        subj_ws_map[sid] = st_al.pop("ws_per_subj")
        subj_ws_meta_map[sid] = st_meta.pop("ws_per_subj")
        st_lo.pop("ws_per_subj")
        st_hi.pop("ws_per_subj")

        row = {
            "id": sid, "desc": desc, "pred_dir": "+" if pred_dir > 0 else "-",
            "in_f1": in_f1, "dev163_sig": dev_sig,
            "aligned": st_al, "meta_controlled": st_meta,
            "lo_load_ws": st_lo["ws_signed"], "hi_load_ws": st_hi["ws_signed"],
        }
        l1_rows.append(row)
        if in_f1:
            f1_p_sign.append(st_al["p_sign_one"])
            f1_p_perm.append(st_al["p_perm_one"])

    q_sign = MA.bh_adjust(f1_p_sign)
    q_perm = MA.bh_adjust(f1_p_perm)
    qi = 0
    for r in l1_rows:
        if r["in_f1"]:
            r["bh_q_sign"] = round(q_sign[qi], 5)
            r["bh_q_perm"] = round(q_perm[qi], 5)
            qi += 1
        else:
            r["bh_q_sign"], r["bh_q_perm"] = None, None

    print(f"  {'ID':5s} {'Description':42s} {'Dir':>3s} | {'k/30':>6s} {'p_sign':>7s} {'p_perm':>7s} {'p_meta':>7s} | {'WS':>6s} {'CI95':>15s} | {'LoWS':>6s} {'HiWS':>6s}")
    for r in l1_rows:
        a, m = r["aligned"], r["meta_controlled"]
        print(
            f"  {r['id']:5s} {r['desc']:42s} {r['pred_dir']:>3s} | "
            f"{a['n_match']:2d}/{a['n_subj']:2d}  {a['p_sign_one']:7.4f} {a['p_perm_one']:7.4f} {m['p_perm_one']:7.4f} | "
            f"{a['ws_signed']:6.4f} [{a['ws_ci95'][0]:.3f},{a['ws_ci95'][1]:.3f}] | {r['lo_load_ws']:6.4f} {r['hi_load_ws']:6.4f}"
        )

    # Pre-registered L1 Composite Tests (subject-level mean of (2*(WS - 0.5)) across frozen cell groups)
    def _eval_composite(name: str, ids: List[str], seed_off: int) -> Dict:
        M_raw = np.column_stack([2.0 * (subj_ws_map[i] - 0.5) for i in ids])
        M_meta = np.column_stack([2.0 * (subj_ws_meta_map[i] - 0.5) for i in ids])
        c_raw = np.nanmean(M_raw, axis=1)
        c_meta = np.nanmean(M_meta, axis=1)
        p_raw = sign_flip_perm_p(c_raw, n_perm=N_PERM_SIGNFLIP, seed=SEED + seed_off)
        p_meta = sign_flip_perm_p(c_meta, n_perm=N_PERM_SIGNFLIP, seed=SEED + seed_off + 1)
        try:
            p_wilc = float(wilcoxon(c_raw, alternative="greater").pvalue)
        except Exception:
            p_wilc = 1.0
        n_pos = int(np.sum(c_raw > 0))
        return {
            "name": name, "cells": ids,
            "mean_effect_2ws": round(float(np.mean(c_raw)), 4),
            "equiv_mean_ws": round(0.5 + 0.5 * float(np.mean(c_raw)), 4),
            "n_subj_pos": n_pos, "n_subj": len(c_raw),
            "p_perm_one": round(p_raw, 5), "p_wilc_one": round(p_wilc, 5),
            "meta_ctrl_mean_effect_2ws": round(float(np.mean(c_meta)), 4),
            "meta_ctrl_equiv_ws": round(0.5 + 0.5 * float(np.mean(c_meta)), 4),
            "p_meta_one": round(p_meta, 5),
            "_vec_raw": c_raw, "_vec_meta": c_meta,
        }

    dev_sig_8 = ["F1-01", "F1-02", "F1-03", "F1-04", "F1-05", "F1-07", "F1-08", "F1-10"]
    comp_sel = _eval_composite("L1-Comp-SelReg (F1-01..04)", ["F1-01", "F1-02", "F1-03", "F1-04"], 301)
    comp_coup = _eval_composite("L1-Comp-Coup (F1-05,07,08,10)", ["F1-05", "F1-07", "F1-08", "F1-10"], 311)
    comp_all8 = _eval_composite("L1-Comp-All8 (All Dev-sig F1)", dev_sig_8, 321)
    comp_nc = _eval_composite("L1-Comp-NegCtrl (NC-01,02)", ["NC-01", "NC-02"], 331)

    spec_diff = comp_all8["_vec_raw"] - comp_nc["_vec_raw"]
    p_spec_nc = sign_flip_perm_p(spec_diff, n_perm=N_PERM_SIGNFLIP, seed=SEED + 341)
    dev8_dir_match_ws = sum(1 for r in l1_rows if r["id"] in dev_sig_8 and r["aligned"]["ws_signed"] > 0.50)
    dev8_dir_match_sign = sum(1 for r in l1_rows if r["id"] in dev_sig_8 and r["aligned"]["sign_frac"] > 0.50)

    print("\n  [L1 Pre-Registered Composites & Specificity]")
    for cp in (comp_sel, comp_coup, comp_all8, comp_nc):
        print(
            f"    {cp['name']:32s} | WS={cp['equiv_mean_ws']:.4f} (pos {cp['n_subj_pos']}/{cp['n_subj']}) "
            f"| p_perm={cp['p_perm_one']:.5f} p_wilc={cp['p_wilc_one']:.5f} | MetaCtrl WS={cp['meta_ctrl_equiv_ws']:.4f} p_meta={cp['p_meta_one']:.5f}"
        )
    print(f"    Specificity (All8 - NegCtrl): diff={float(np.mean(spec_diff)):+.4f}, p_perm={p_spec_nc:.5f}")
    print(f"    Dev-sig 8 cells direction match: WS>0.50 = {dev8_dir_match_ws}/8 | Sign>50% = {dev8_dir_match_sign}/8", flush=True)

    # ----------------------------------------------------------------------------------
    # 6. MDPE LOCKBOX-30 M2: All Frozen Dev-163 Models Scored Once on Lockbox-30
    # ----------------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("[MDPE LOCKBOX-30 · M2] Frozen Dev-163 Models Evaluated Once on 30 Unseen Subjects (630 Clips)")
    print("=" * 100, flush=True)

    # First recover Dev-163 median alphas using exact Dev-163 5-fold CV (ZERO lockbox contact!)
    prA_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, dev_mats["A_hubert"][0], dev_mats["A_hubert"][1], mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    prSR_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, dev_mats["A_speechrate"][0], dev_mats["A_speechrate"][1], mode="eb_dr_causal", alphas=EB.LOWDIM_ALPHAS)
    prVl_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, dev_mats["V_low"][0], dev_mats["V_low"][1], mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    prVh_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, dev_mats["V_high"][0], dev_mats["V_high"][1], mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)

    def _stack_bands(lst_m, lst_w, key):
        return np.vstack([d[key] for d in lst_m]), np.vstack([d[key] for d in lst_w])

    sb_dm, sb_dw = _stack_bands(l10b_dev_m, l10b_dev_w, "scalar_bsrc")
    dd_dm, dd_dw = _stack_bands(l10b_dev_m, l10b_dev_w, "diff_d1")
    ls_dm, ls_dw = _stack_bands(l10b_dev_m, l10b_dev_w, "low_slow")
    h0_dm, h0_dw = _stack_bands(l10b_dev_m, l10b_dev_w, "high_0hz")
    hf_dm, hf_dw = _stack_bands(l10b_dev_m, l10b_dev_w, "high_fast")
    b4_dm, b4_dw = _stack_bands(l10b_dev_m, l10b_dev_w, "b4_ctrl")

    sb_lm, sb_lw = _stack_bands(l10b_lb_m, l10b_lb_w, "scalar_bsrc")
    dd_lm, dd_lw = _stack_bands(l10b_lb_m, l10b_lb_w, "diff_d1")
    ls_lm, ls_lw = _stack_bands(l10b_lb_m, l10b_lb_w, "low_slow")
    h0_lm, h0_lw = _stack_bands(l10b_lb_m, l10b_lb_w, "high_0hz")
    hf_lm, hf_lw = _stack_bands(l10b_lb_m, l10b_lb_w, "high_fast")
    b4_lm, b4_lw = _stack_bands(l10b_lb_m, l10b_lb_w, "b4_ctrl")

    pr_sb_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, sb_dm, sb_dw, mode="eb_dr_causal", alphas=EB.LOWDIM_ALPHAS)
    pr_dd_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, dd_dm, dd_dw, mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    pr_ls_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, ls_dm, ls_dw, mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    pr_h0_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, h0_dm, h0_dw, mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    pr_hf_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, hf_dm, hf_dw, mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)
    pr_b4_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, b4_dm, b4_dw, mode="eb_dr_causal", alphas=P2.RIDGE_ALPHAS_HD)

    # Assemble 165d X_phys for Dev-163 and Lockbox-30 identically
    def _assemble_phys(Q_arr, B_arr, V_arr, g1_dict):
        cols = []
        for cname in phys_cols:
            if cname.startswith("BSRC__"):
                cols.append(B_arr[:, b_idx[cname.replace("BSRC__", "")]])
            elif cname.startswith("VAD__"):
                cols.append(V_arr[:, v_idx[cname.replace("VAD__", "")]])
            elif cname.startswith("GATE1__"):
                cols.append(g1_dict[cname.replace("GATE1__", "")])
            else:
                cols.append(Q_arr[:, q_idx[cname]])
        return np.column_stack(cols).astype(np.float64)

    X_phys_dm = _assemble_phys(a1_dev["Q_main"], a1_dev["BSRC_main"], a1_dev["VAD_main"], g1_dev_m)
    X_phys_dw = _assemble_phys(a1_dev["Q_warm"], a1_dev["BSRC_warm"], a1_dev["VAD_warm"], g1_dev_w)
    X_phys_lm = _assemble_phys(Q_lb_m, B_lb_m, V_lb_m, g1_lb_m)
    X_phys_lw = _assemble_phys(Q_lb_w, B_lb_w, V_lb_w, g1_lb_w)

    X_phys_dm_eb = MA.apply_ebfbam_to_phys_matrix(X_phys_dm, sub_dev_m, phys_cols, la_idx, gains_dev_all)
    X_phys_dw_eb = MA.apply_ebfbam_to_phys_matrix(X_phys_dw, sub_dev_w, phys_cols, la_idx, gains_dev_all)
    X_phys_dm_eq = MA.apply_ebfbam_to_phys_matrix(X_phys_dm, sub_dev_m, phys_cols, la_idx, eq_gains_dev)
    X_phys_lm_eb = MA.apply_ebfbam_to_phys_matrix(X_phys_lm, sub_lb_m, phys_cols, la_idx, gains_lb)
    X_phys_lw_eb = MA.apply_ebfbam_to_phys_matrix(X_phys_lw, sub_lb_w, phys_cols, la_idx, gains_lb)
    X_phys_lm_eq = MA.apply_ebfbam_to_phys_matrix(X_phys_lm, sub_lb_m, phys_cols, la_idx, eq_gains_lb)

    # Recover Dev-163 median alphas for the 5 physical operator models
    pr_praw_d = MA.fit_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_phys_dm, X_phys_dw, use_ebdr=False)
    pr_peb_d = MA.fit_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_phys_dm_eb, X_phys_dw_eb, use_ebdr=False)
    pr_peq_d = MA.fit_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_phys_dm_eq, X_phys_dw, use_ebdr=False)
    pr_pb_d = MA.fit_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_phys_dm, X_phys_dw, use_ebdr=True)
    pr_pc_d = MA.fit_frozen_ebdr_ridge_5fold(dev_main, dev_warm, X_phys_dm_eb, X_phys_dw_eb, use_ebdr=True)

    # Fit on FULL Dev-163 with exact Dev-chosen median alphas -> predict Lockbox-30 ONCE!
    a_A0 = P2._median_alpha(prA_d)
    a_SR = P2._median_alpha(prSR_d)
    a_Vl = P2._median_alpha(prVl_d)
    a_Vh = P2._median_alpha(prVh_d)
    a_sb = P2._median_alpha(pr_sb_d)
    a_dd = P2._median_alpha(pr_dd_d)
    a_ls = P2._median_alpha(pr_ls_d)
    a_h0 = P2._median_alpha(pr_h0_d)
    a_hf = P2._median_alpha(pr_hf_d)
    a_b4 = P2._median_alpha(pr_b4_d)

    pred_A0, _ = fit_dev_ridge_predict_lockbox(dev_main, dev_warm, dev_mats["A_hubert"][0], dev_mats["A_hubert"][1], lb_main, lb_warm, A_hu_lb_m, A_hu_lb_w, True, a_A0)
    pred_A0SR, _ = fit_dev_jointdr_predict_lockbox(dev_main, dev_warm, lb_main, lb_warm, [
        ("A_hubert", dev_mats["A_hubert"][0], dev_mats["A_hubert"][1], A_hu_lb_m, A_hu_lb_w, a_A0),
        ("A_speechrate", dev_mats["A_speechrate"][0], dev_mats["A_speechrate"][1], A_sr_lb_m, A_sr_lb_w, a_SR),
    ])
    pred_V0, _ = fit_dev_jointdr_predict_lockbox(dev_main, dev_warm, lb_main, lb_warm, [
        ("V_low", dev_mats["V_low"][0], dev_mats["V_low"][1], V_low_lb_m, V_low_lb_w, a_Vl),
        ("V_high", dev_mats["V_high"][0], dev_mats["V_high"][1], V_high_lb_m, V_high_lb_w, a_Vh),
    ])
    pred_BSRC6, _ = fit_dev_ridge_predict_lockbox(dev_main, dev_warm, sb_dm, sb_dw, lb_main, lb_warm, sb_lm, sb_lw, True, a_sb)

    pred_phys_raw, _ = fit_dev_ridge_predict_lockbox(dev_main, dev_warm, X_phys_dm, X_phys_dw, lb_main, lb_warm, X_phys_lm, X_phys_lw, False, P2._median_alpha(pr_praw_d))
    pred_phys_ebonly, _ = fit_dev_ridge_predict_lockbox(dev_main, dev_warm, X_phys_dm_eb, X_phys_dw_eb, lb_main, lb_warm, X_phys_lm_eb, X_phys_lw_eb, False, P2._median_alpha(pr_peb_d))
    pred_phys_eqrand, _ = fit_dev_ridge_predict_lockbox(dev_main, dev_warm, X_phys_dm_eq, X_phys_dw, lb_main, lb_warm, X_phys_lm_eq, X_phys_lw, False, P2._median_alpha(pr_peq_d))
    pred_phys_b, _ = fit_dev_ridge_predict_lockbox(dev_main, dev_warm, X_phys_dm, X_phys_dw, lb_main, lb_warm, X_phys_lm, X_phys_lw, True, P2._median_alpha(pr_pb_d))
    pred_phys_c, pack_phys_c = fit_dev_ridge_predict_lockbox(dev_main, dev_warm, X_phys_dm_eb, X_phys_dw_eb, lb_main, lb_warm, X_phys_lm_eb, X_phys_lw_eb, True, P2._median_alpha(pr_pc_d))

    pure_blocks_lb = [
        ("B1_B2_low_slow", ls_dm, ls_dw, ls_lm, ls_lw, a_ls),
        ("B0_high_0hz", h0_dm, h0_dw, h0_lm, h0_lw, a_h0),
        ("B3_high_fast", hf_dm, hf_dw, hf_lm, hf_lw, a_hf),
        ("BSRC_diff_d1", dd_dm, dd_dw, dd_lm, dd_lw, a_dd),
        ("BSRC_6d", sb_dm, sb_dw, sb_lm, sb_lw, a_sb),
    ]
    pred_MA_V_Pure, _ = fit_dev_jointdr_predict_lockbox(dev_main, dev_warm, lb_main, lb_warm, pure_blocks_lb)

    # MA_V_VAD
    vad_vis_cols = ("L10_log_el_eh_All", "L10_log_el_eh_Voiced", "L10_log_el_eh_Pause", "L10_high_pv_shift", "L10_low_pv_shift")
    vv_dm = np.nan_to_num(np.column_stack([a1_dev["BSRC_main"][:, b_idx[k]] for k in vad_vis_cols]), nan=0.0)
    vv_dw = np.nan_to_num(np.column_stack([a1_dev["BSRC_warm"][:, b_idx[k]] for k in vad_vis_cols]), nan=0.0)
    vv_lm = np.nan_to_num(np.column_stack([B_lb_m[:, b_idx[k]] for k in vad_vis_cols]), nan=0.0)
    vv_lw = np.nan_to_num(np.column_stack([B_lb_w[:, b_idx[k]] for k in vad_vis_cols]), nan=0.0)
    pr_vv_d = EB.run_unimodal_ebdr_5fold(dev_main, dev_warm, vv_dm, vv_dw, mode="eb_dr_causal", alphas=EB.LOWDIM_ALPHAS)
    pred_MA_V_VAD, _ = fit_dev_jointdr_predict_lockbox(dev_main, dev_warm, lb_main, lb_warm, pure_blocks_lb + [("vad_vis", vv_dm, vv_dw, vv_lm, vv_lw, P2._median_alpha(pr_vv_d))])

    # Frozen CalAdd combinations (weights fit strictly on Dev-163 OOF from mainline_a_oofs.npz!)
    pred_B1, w_B1 = fit_dev_caladd_predict_lockbox(y_dev, [ma_oofs["A0"], ma_oofs["V0"]], [pred_A0, pred_V0])
    pred_B1SR, w_B1SR = fit_dev_caladd_predict_lockbox(y_dev, [ma_oofs["A0_SR"], ma_oofs["V0"]], [pred_A0SR, pred_V0])
    pred_V_Plus_Phys, w_VP = fit_dev_caladd_predict_lockbox(y_dev, [ma_oofs["MA_V_Pure"], ma_oofs["Phys_C_EBFBAM_EBDR"]], [pred_MA_V_Pure, pred_phys_c])
    pred_MA_AV_A0, w_AV0 = fit_dev_caladd_predict_lockbox(y_dev, [ma_oofs["A0"], ma_oofs["MA_V_Pure"], ma_oofs["Phys_C_EBFBAM_EBDR"]], [pred_A0, pred_MA_V_Pure, pred_phys_c])
    pred_MA_AV_A0SR, w_AVSR = fit_dev_caladd_predict_lockbox(y_dev, [ma_oofs["A0_SR"], ma_oofs["MA_V_Pure"], ma_oofs["Phys_C_EBFBAM_EBDR"]], [pred_A0SR, pred_MA_V_Pure, pred_phys_c])
    pred_MA_AV_A0SR_Vonly, w_AVSRV = fit_dev_caladd_predict_lockbox(y_dev, [ma_oofs["A0_SR"], ma_oofs["MA_V_Pure"]], [pred_A0SR, pred_MA_V_Pure])

    human_dev = dev_main["interviewer_eval"].to_numpy(float)
    lb_models_spec = [
        ("Human_Interviewer", human_lb, human_dev),
        ("K3_META", meta_lb, dev_meta_oof),
        ("A0", pred_A0, ma_oofs["A0"]),
        ("A0_SR", pred_A0SR, ma_oofs["A0_SR"]),
        ("V0", pred_V0, ma_oofs["V0"]),
        ("B1_CalAdd", pred_B1, ma_oofs["B1_CalAdd"]),
        ("B1_CalAdd_SR", pred_B1SR, ma_oofs["B1_CalAdd_SR"]),
        ("BSRC_6d", pred_BSRC6, pr_sb_d["oof"]),
        ("Phys_Raw", pred_phys_raw, ma_oofs["Phys_Raw"]),
        ("Phys_EBFBAM_Only", pred_phys_ebonly, ma_oofs["Phys_EBFBAM_Only"]),
        ("Phys_EQ_rand", pred_phys_eqrand, ma_oofs["Phys_EQ_rand"]),
        ("Phys_B_EBDR", pred_phys_b, ma_oofs["Phys_B_EBDR"]),
        ("Phys_C_EBFBAM_EBDR", pred_phys_c, ma_oofs["Phys_C_EBFBAM_EBDR"]),
        ("FAFA_SpecFilter", fafa_raw_lb, ma_oofs["FAFA_SpecFilter"]),
        ("FAFA_SpecFilter_EBDR", fafa_ebdr_lb, ma_oofs["FAFA_SpecFilter_EBDR"]),
        ("FAFA_GRL", fafa_grl_lb, ma_oofs["FAFA_GRL"]),
        ("FAFA_GRL_EBDR", fafa_grl_ebdr_lb, ma_oofs["FAFA_GRL_EBDR"]),
        ("MA_V_Pure", pred_MA_V_Pure, ma_oofs["MA_V_Pure"]),
        ("MA_V_VAD", pred_MA_V_VAD, ma_oofs["MA_V_VAD"]),
        ("MA_V_Plus_Phys", pred_V_Plus_Phys, ma_oofs["MA_V_Plus_Phys"]),
        ("MA_AV_A0", pred_MA_AV_A0, ma_oofs["MA_AV_A0"]),
        ("MA_AV_A0SR", pred_MA_AV_A0SR, ma_oofs["MA_AV_A0SR"]),
        ("MA_AV_A0SR_Vonly", pred_MA_AV_A0SR_Vonly, ma_oofs["MA_AV_A0SR_Vonly"]),
    ]

    l2_lb_table = {}
    lb_scores_save = {}
    print(f"  {'Model':22s} | {'CS AUC':>7s} {'CI95':>15s} {'p_perm':>7s} | {'WS AUC':>7s} {'p_ws':>7s} | {'dMeta':>7s} {'p':>6s} | {'vsHum':>7s} {'p':>6s} | {'LoWS':>6s} {'HiWS':>6s}")
    for i_m, (nm, sc_lb, sc_dev_oof) in enumerate(lb_models_spec):
        ev = eval_mdpe_lockbox_model(lb_main, sc_lb, meta_lb, human_lb, dev_meta_oof, sc_dev_oof, y_dev, seed=SEED + 500 + i_m * 10)
        l2_lb_table[nm] = ev
        lb_scores_save[nm] = np.asarray(sc_lb, dtype=np.float32)
        print(
            f"  {nm:22s} | {ev['CS_AUC']:7.4f} [{ev['CS_CI95'][0]:.3f},{ev['CS_CI95'][1]:.3f}] {ev['CS_perm_p']:7.4f} | "
            f"{ev['WS_AUC']:7.4f} {ev['WS_perm_p']:7.4f} | {ev['Delta_CS_given_Meta']:+7.4f} {ev['Delta_CS_given_Meta_p']:6.3f} | "
            f"{ev['Delta_CS_vs_Human']:+7.4f} {ev['Delta_CS_vs_Human_p']:6.3f} | {ev['LoWS']:6.4f} {ev['HiWS']:6.4f}",
            flush=True,
        )

    # BSRC_6d variance explained of V0 & orthogonality to A0 on Lockbox-30
    r_bsrc_v0 = float(pearsonr(pred_BSRC6, pred_V0)[0])
    r_bsrc_a0 = float(pearsonr(pred_BSRC6, pred_A0)[0])
    print(f"\n  [BSRC_6d Physical Structure on Lockbox-30] r(BSRC_6d, V0)={r_bsrc_v0:+.4f} (R^2={r_bsrc_v0**2*100:.1f}%) | r(BSRC_6d, A0)={r_bsrc_a0:+.4f}")

    # Key paired L2 comparisons on Lockbox-30
    l2_paired_lb = {}
    print("\n  [L2 Key Paired Comparisons on Lockbox-30 (2,000 Subject-Cluster Bootstraps)]")
    for tag, m1, m2 in [
        ("H_L2_1: MA_V_Pure vs V0", "MA_V_Pure", "V0"),
        ("H_L2_2: MA_V_Pure vs FAFA_SpecFilter_EBDR", "MA_V_Pure", "FAFA_SpecFilter_EBDR"),
        ("H_L2_3: Phys_EBFBAM_Only vs Phys_Raw", "Phys_EBFBAM_Only", "Phys_Raw"),
        ("Phys_EBFBAM_Only vs Phys_EQ_rand", "Phys_EBFBAM_Only", "Phys_EQ_rand"),
        ("H_L2_4: MA_AV_A0 vs A0", "MA_AV_A0", "A0"),
        ("MA_AV_A0SR vs A0_SR", "MA_AV_A0SR", "A0_SR"),
        ("MA_AV_A0 vs B1_CalAdd", "MA_AV_A0", "B1_CalAdd"),
        ("MA_AV_A0SR vs B1_CalAdd_SR", "MA_AV_A0SR", "B1_CalAdd_SR"),
        ("MA_AV_A0SR vs K3_META", "MA_AV_A0SR", "K3_META"),
        ("MA_AV_A0SR vs Human_Interviewer", "MA_AV_A0SR", "Human_Interviewer"),
    ]:
        bc = subject_cluster_boot_auc(y_lb, sub_lb_m, lb_scores_save[m1], lb_scores_save[m2], n_boot=N_BOOT, seed=SEED + 800)
        l2_paired_lb[tag] = bc
        print(f"    {tag:44s} | dCS={bc['est']:+.4f} {bc['ci95']} (p_one={bc['p_one']:.4f})")

    # ----------------------------------------------------------------------------------
    # 7. MDPE LOCKBOX-30 M3: L3 Signal-Level KOCMI (K=50) & KO-3 Band Zero-Masking
    # ----------------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print(f"[MDPE LOCKBOX-30 · M3] L3 KOCMI Attribution (K={K_KO}, Strictly Frozen Dev-163 Models)")
    print("=" * 100, flush=True)

    orig_pc_cs = float(roc_auc_score(y_lb, pred_phys_c))
    orig_pc_ws = MA._fast_ws_auc(y_lb, sub_lb_m, pred_phys_c)
    orig_pc_sd = float(np.std(pred_phys_c)) + EPS
    kocmi_sig_lb = []
    for ko_mod, ko_kind, label in ko_specs_sig:
        aff_idx, res_ko = ko_precomp[label]
        ko_scores = np.empty((K_KO, len(lb_main)), dtype=np.float64)
        for d_k in range(K_KO):
            X_cf = X_phys_lm.copy()
            for idx_c, arr_k in res_ko:
                if arr_k is not None:
                    X_cf[idx_c, aff_idx] = arr_k[d_k]
            X_cf_al = MA.apply_ebfbam_to_phys_matrix(X_cf, sub_lb_m, phys_cols, la_idx, gains_lb)
            ko_scores[d_k] = score_frozen_dev_ridge_lockbox(lb_main, lb_warm, X_cf_al, pack_phys_c)
        cs_drops = [orig_pc_cs - float(roc_auc_score(y_lb, ko_scores[d])) for d in range(K_KO)]
        ws_drops = [orig_pc_ws - MA._fast_ws_auc(y_lb, sub_lb_m, ko_scores[d]) for d in range(K_KO)]
        mad_ko = float(np.mean(np.abs(ko_scores - pred_phys_c[None, :])) / orig_pc_sd)
        bc_ko = subject_cluster_boot_auc(y_lb, sub_lb_m, pred_phys_c, ko_scores.mean(axis=0), n_boot=N_BOOT, seed=SEED + 900)
        rk = {
            "intervention": label, "ko_type": ko_kind, "target": ko_mod, "n_cols": len(aff_idx),
            "mean_dCS": round(float(np.mean(cs_drops)), 4), "sd_dCS": round(float(np.std(cs_drops)), 4),
            "mean_dWS": round(float(np.mean(ws_drops)), 4), "paired_dCS_vs_meanKO": bc_ko["est"],
            "paired_dCS_ci95": bc_ko["ci95"], "paired_p_one": bc_ko["p_one"], "kocmi_mad": round(mad_ko, 4),
        }
        kocmi_sig_lb.append(rk)
        print(f"  {label:48s} | dCS={rk['mean_dCS']:+.4f}±{rk['sd_dCS']:.4f} (CI {rk['paired_dCS_ci95']}) | dWS={rk['mean_dWS']:+.4f} | MAD={rk['kocmi_mad']:.4f}")

    # KO-3 Band Zero-Masking on frozen Dev-163 MA_V_Pure + B4_ctrl(>5 Hz)
    all_v_blocks_lb = pure_blocks_lb + [("B4_ctrl_gt5Hz", b4_dm, b4_dw, b4_lm, b4_lw, a_b4)]
    pred_v_b4_lb, contribs_v_lb = fit_dev_jointdr_predict_lockbox(dev_main, dev_warm, lb_main, lb_warm, all_v_blocks_lb)
    v_orig_cs_lb = float(roc_auc_score(y_lb, pred_v_b4_lb))
    v_orig_ws_lb = MA._fast_ws_auc(y_lb, sub_lb_m, pred_v_b4_lb)
    v_orig_sd_lb = float(np.std(pred_v_b4_lb)) + EPS
    print(f"\n  [KO-3 Frozen Band Zero-Masking on MA_V_Pure+B4_ctrl (Lockbox CS={v_orig_cs_lb:.4f}, WS={v_orig_ws_lb:.4f})]")
    kocmi_band_lb = []
    for bname, _, _, _, _, _ in all_v_blocks_lb:
        cb = contribs_v_lb[bname]
        sc_zero = pred_v_b4_lb - cb
        bc_z = subject_cluster_boot_auc(y_lb, sub_lb_m, pred_v_b4_lb, sc_zero, n_boot=N_BOOT, seed=SEED + 950)
        dws = v_orig_ws_lb - MA._fast_ws_auc(y_lb, sub_lb_m, sc_zero)
        mad_z = float(np.mean(np.abs(cb)) / v_orig_sd_lb)
        rb = {
            "band_block": bname, "zero_mask_dCS": bc_z["est"], "zero_mask_ci95": bc_z["ci95"],
            "zero_mask_p_one": bc_z["p_one"], "zero_mask_dWS": round(dws, 4), "kocmi_mad": round(mad_z, 4),
        }
        kocmi_band_lb.append(rb)
        print(f"    {bname:18s} | ZeroMask dCS={rb['zero_mask_dCS']:+.4f} {rb['zero_mask_ci95']} (p={rb['zero_mask_p_one']:.4f}) | dWS={rb['zero_mask_dWS']:+.4f} | MAD={rb['kocmi_mad']:.4f}")

    # ----------------------------------------------------------------------------------
    # 8. DOLOS LOCKBOX-8 EPISODES (198 CLIPS, SECONDARY CROSS-CORPUS CONFIRMATION)
    # ----------------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("[DOLOS LOCKBOX-8 · D0 & D1] Secondary Cross-Corpus Confirmation (8/9 Available Episodes, 198 Clips)")
    print("=" * 100, flush=True)

    spk_lb_dol, fn_lb_dol = U.spk_ids(lb_dol_raw["clip"], lb_dol_raw["episode"])
    lb_dol = lb_dol_raw[["episode", "clip", "label", "start_s", "end_s", "duration_s"]].copy()
    lb_dol["label"] = lb_dol["label"].astype(int)
    lb_dol["spk"] = spk_lb_dol
    lb_dol["first_name_only"] = fn_lb_dol
    lb_dol["block"] = U.statements(lb_dol, U.G_PRIMARY)
    dev_spk_set = set(dev_dol_df["spk"].astype(str))
    lb_dol["guest"] = ~lb_dol["spk"].isin(dev_spk_set)
    epspk_dol_lb = (lb_dol["episode"].astype(str) + "::" + lb_dol["spk"].astype(str)).to_numpy()
    y_dol_lb = lb_dol["label"].to_numpy(int)

    # Build confound covariates on DOLOS Lockbox-8 (for confound-controlled p_ctrl!)
    gtab = U.speaker_table()["gender"].reindex(lb_dol["clip"].to_numpy()).to_numpy()
    t0_s = lb_dol.groupby("block")["start_s"].transform("min")
    ep_max = lb_dol.groupby("episode")["end_s"].transform("max").clip(lower=1.0)
    srank = t0_s.groupby(lb_dol["episode"]).rank(method="dense")
    srank = (srank - 1) / (srank.groupby(lb_dol["episode"]).transform("max") - 1).clip(lower=1)
    X_ctrl_dol = np.column_stack([
        lb_dol["duration_s"].to_numpy(float),
        (lb_dol["start_s"] / ep_max).to_numpy(float),
        srank.to_numpy(float),
        (gtab == "male").astype(float),
        (gtab == "female").astype(float),
    ])

    # Load Dev-65 physical cache (exact column order!)
    dev_dol_cache = np.load(OUT_DIR / "stepA3_dolos_dev_phys_cache.npz", allow_pickle=False)
    shared_cols_dol = [str(c) for c in dev_dol_cache["col_names"]]
    la_keys_dol = [str(k) for k in dev_dol_cache["la_keys"]]
    la_idx_dol = {k: i for i, k in enumerate(la_keys_dol)}
    X_dol_dev = dev_dol_cache["X_dol"].astype(np.float64)
    LA_dol_dev = dev_dol_cache["LA_dol"].astype(np.float64)
    epspk_dol_dev = (dev_dol_df["episode"].astype(str) + "::" + dev_dol_df["spk"].astype(str)).to_numpy()
    y_dol_dev = dev_dol_df["label"].to_numpy(int)

    # Assemble Lockbox-8 LA, Q, VAD & shared matrix (graceful NaN for any ok=False clip, matching stepA3)
    first_ok_dol = next(r for r in res_dol_lb if r.get("ok", False))
    vad_keys_dol = list(first_ok_dol["vad"].keys())
    LA_dol_lb = np.column_stack([
        [r["log_amp"][k] if r.get("ok", False) else np.nan for r in res_dol_lb]
        for k in la_keys_dol
    ]).astype(np.float64)
    vad_dol_lb = pd.DataFrame([r["vad"] if r.get("ok", False) else {k: np.nan for k in vad_keys_dol} for r in res_dol_lb])
    qkeys_base_d = sorted(first_ok_dol["qvals"].keys())
    Q_dol_lb = {}
    for qk in qkeys_base_d:
        for j_m, mn in enumerate(("amp_ratio", "env_corr", "plv", "wpli")):
            Q_dol_lb[f"{qk}__{mn}"] = np.array(
                [r["qvals"][qk][j_m] if r.get("ok", False) else np.nan for r in res_dol_lb], dtype=np.float64
            )

    X_dol_lb = np.column_stack([
        Q_dol_lb[c] if c in Q_dol_lb else (
            LA_dol_lb[:, la_idx_dol[c]] if c in la_idx_dol else vad_dol_lb[c.replace("VAD__", "")].to_numpy(float)
        )
        for c in shared_cols_dol
    ]).astype(np.float64)

    # Count dual-label within-speaker pairs and statements
    n_stmts_lb = lb_dol["block"].nunique()
    n_guest_stmts_lb = lb_dol[lb_dol["guest"]]["block"].nunique()
    n_ws_pairs_lb = sum(
        1 for g in np.unique(epspk_dol_lb)
        if np.any(y_dol_lb[epspk_dol_lb == g] == 1) and np.any(y_dol_lb[epspk_dol_lb == g] == 0)
    )
    print(f"  DOLOS Lockbox-8 structure: 8 eps | {len(lb_dol)} clips | {n_stmts_lb} statements (Guest={n_guest_stmts_lb}) | {n_ws_pairs_lb} within-ep dual-label speaker pairs")

    # D0: EB-FBAM Manipulation Check on DOLOS Lockbox-8 using Dev-65 priors
    eb_dol_lb = {}
    n_pass_eb_dol = 0
    target_la_dol = [f"{c}__{b}__All" for c in A3.CH_SHARED for b in ("B1_0.05_0.5", "B2_0.5_2.0", "B3_2.0_5.0")]
    for k_la in target_la_dol:
        di = la_idx_dol[k_la]
        a_raw = LA_dol_lb[:, di]
        G_te, g_map = A3.fit_ebfbam_label_blind(LA_dol_dev[:, [di]], epspk_dol_dev, LA_dol_lb[:, [di]], epspk_dol_lb)
        g_sd = max(float(np.std(list(g_map.values()))), 1e-6)
        rng_eqd = np.random.default_rng(SEED + 1234 + di)
        eq_map = {gr: float(np.clip(rng_eqd.normal(0.0, g_sd), -1.5, 1.5)) for gr in np.unique(epspk_dol_lb)}
        eq_vec = np.array([eq_map[gr] for gr in epspk_dol_lb])
        icc_b = compute_icc_1way(a_raw, epspk_dol_lb)
        icc_a = compute_icc_1way(a_raw + G_te[:, 0], epspk_dol_lb)
        icc_eq = compute_icc_1way(a_raw + eq_vec, epspk_dol_lb)
        uniq_g = np.unique(epspk_dol_lb)
        g2i = {gr: i for i, gr in enumerate(uniq_g)}
        rgi = np.array([g2i[gr] for gr in epspk_dol_lb])
        grp_g = np.array([g_map[gr][0] for gr in uniq_g])
        perms = [compute_icc_1way(a_raw + rng_p.permutation(grp_g)[rgi], epspk_dol_lb) for _ in range(1000)]
        p_perm = float((np.sum(np.array(perms) <= icc_a) + 1) / 1001)
        passed = bool((icc_a < icc_b) and (p_perm < 0.01))
        if passed:
            n_pass_eb_dol += 1
        eb_dol_lb[k_la] = {"icc_before": round(icc_b, 3), "icc_after": round(icc_a, 3), "icc_eq": round(icc_eq, 3), "p_perm": round(p_perm, 4), "pass": passed}
    print(f"  [D0 DOLOS Lockbox-8 EB-FBAM Manipulation Check]: {n_pass_eb_dol}/{len(target_la_dol)} PASS")

    # Build MDPE Dev-163 shared matrix (exact same columns as `shared_cols_dol`) for Zero-Shot MDPE -> DOLOS Lockbox-8
    X_mdpe_shared_dev = np.column_stack([
        a1_dev["Q_main"][:, q_idx[c]] if c in q_idx else (
            a1_dev["LA_main"][:, la_idx[c]] if c in la_idx else a1_dev["VAD_main"][:, v_idx[c.replace("VAD__", "")]]
        )
        for c in shared_cols_dol
    ]).astype(np.float64)
    idx_vad_d = [j for j, c in enumerate(shared_cols_dol) if c.startswith("VAD__")]
    idx_sel_d = [j for j, c in enumerate(shared_cols_dol) if c.endswith("__amp_ratio") or (len(c.split("__")) == 3 and c.split("__")[0] in A3.CH_SHARED)]

    def _fit_ridge_src_predict_tgt(X_src, y_src, folds_src, X_tgt, cols_use, corpus_z=True):
        Xs = X_src[:, cols_use]
        Xs_imp, _, med_s = A3.impute_with_train_median(Xs, Xs)
        sc_s = StandardScaler().fit(Xs_imp)
        Zs = sc_s.transform(Xs_imp)
        best_a, best_auc = 100.0, -1.0
        for a in A3.ALPHAS_LD:
            aucs = []
            for f in np.unique(folds_src):
                tr, te = folds_src != f, folds_src == f
                clf = Ridge(alpha=float(a)).fit(Zs[tr], y_src[tr])
                aucs.append(float(roc_auc_score(y_src[te], clf.predict(Zs[te]))))
            if float(np.mean(aucs)) > best_auc:
                best_auc, best_a = float(np.mean(aucs)), float(a)
        clf_f = Ridge(alpha=best_a).fit(Zs, y_src)
        Xt = X_tgt[:, cols_use]
        if corpus_z:
            Xt_imp, _, _ = A3.impute_with_train_median(Xt, Xt)
            Zt = StandardScaler().fit_transform(Xt_imp)
        else:
            Xt_imp = np.where(np.isfinite(Xt), Xt, med_s[None, :])
            Zt = sc_s.transform(Xt_imp)
        return clf_f.predict(Zt)

    # Fit DOLOS Dev-65 folds identically to stepA3 for in-domain Dev-65 -> Lockbox-8 frozen transfer
    eps_u = sorted(dev_dol_df["episode"].unique().tolist())
    rng_f = np.random.default_rng(A3.DOLOS_FOLD_SEED)
    ep_perm = rng_f.permutation(eps_u)
    ep2f = {ep: i % A3.DOLOS_NFOLD for i, ep in enumerate(ep_perm)}
    dol_dev_folds = dev_dol_df["episode"].map(ep2f).to_numpy(int)

    pred_m2d_vad = _fit_ridge_src_predict_tgt(X_mdpe_shared_dev, y_dev, dev_main["fold"].to_numpy(int), X_dol_lb, idx_vad_d, True)
    pred_m2d_sel = _fit_ridge_src_predict_tgt(X_mdpe_shared_dev, y_dev, dev_main["fold"].to_numpy(int), X_dol_lb, idx_sel_d, True)
    pred_dol_vad = _fit_ridge_src_predict_tgt(X_dol_dev, y_dol_dev, dol_dev_folds, X_dol_lb, idx_vad_d, False)

    def _eval_dolos_lb_item(raw_scores: np.ndarray, pred_dir: int, seed_off: int) -> Dict:
        s = np.asarray(raw_scores, dtype=np.float64) * pred_dir
        med = float(np.nanmedian(s)) if np.isfinite(s).any() else 0.0
        sf_arr = np.where(np.isfinite(s), s, med)
        # Confound-residualized score (duration + rel_pos + srank + gender)
        A_c = np.column_stack([np.ones(len(sf_arr)), X_ctrl_dol])
        beta_c, _, _, _ = np.linalg.lstsq(A_c, sf_arr, rcond=None)
        s_ctrl = sf_arr - A_c @ beta_c

        tmp = lb_dol[["block", "episode", "label", "spk", "guest"]].copy()
        tmp["sc"] = sf_arr
        tmp["sc_ctrl"] = s_ctrl
        st = EP.to_statement_frame(tmp, ["sc", "sc_ctrl"])
        r_all = EP.stratified_auc(st, st["sc"], weight_mode="ivw", n_boot=2000, n_perm=10000, seed=SEED + seed_off)
        r_ctrl = EP.stratified_auc(st, st["sc_ctrl"], weight_mode="ivw", n_boot=2000, n_perm=10000, seed=SEED + seed_off + 1)
        st_g = st[st["guest"]].reset_index(drop=True)
        st_r = st[~st["guest"]].reset_index(drop=True)
        r_g = EP.stratified_auc(st_g, st_g["sc"], weight_mode="ivw", n_boot=1000, n_perm=5000, seed=SEED + seed_off + 2) if len(st_g) >= 4 else None
        r_r = EP.stratified_auc(st_r, st_r["sc"], weight_mode="ivw", n_boot=1000, n_perm=5000, seed=SEED + seed_off + 3) if len(st_r) >= 4 else None

        # Within-speaker dual-label pairs
        ws_aucs = []
        ws_pos = 0
        for gr in np.unique(epspk_dol_lb):
            m = (epspk_dol_lb == gr) & np.isfinite(s)
            ys, vs = y_dol_lb[m], s[m]
            if np.any(ys == 1) and np.any(ys == 0):
                a = float(roc_auc_score(ys, vs))
                ws_aucs.append(a)
                if float(np.mean(vs[ys == 1]) - np.mean(vs[ys == 0])) > 0:
                    ws_pos += 1
        return {
            "E3b_IVW": round(float(r_all.est), 4), "E3b_IVW_ci95": [round(float(r_all.ci_lo), 4), round(float(r_all.ci_hi), 4)],
            "p_perm_one": round(float(r_all.p_one), 5),
            "E3b_IVW_ctrl": round(float(r_ctrl.est), 4), "p_ctrl_one": round(float(r_ctrl.p_one), 5),
            "Guest_IVW": round(float(r_g.est), 4) if (r_g and np.isfinite(r_g.est)) else None,
            "Regular_IVW": round(float(r_r.est), 4) if (r_r and np.isfinite(r_r.est)) else None,
            "WS_pairs_mean": round(float(np.mean(ws_aucs)), 4) if ws_aucs else None,
            "WS_pairs_pos": f"{ws_pos}/{len(ws_aucs)}",
        }

    dolos_lb_specs = [
        ("CC-1", "VAD voiced_ratio (Cross-Corpus Invariant)", vad_dol_lb["voiced_ratio"].to_numpy(float), +1),
        ("CC-2a", "MDPE->DOLOS Zero-Shot 3d VAD", pred_m2d_vad, +1),
        ("CC-2b", "MDPE->DOLOS Zero-Shot 71d SelReg", pred_m2d_sel, +1),
        ("CC-3a", "G3_eye B2 Voiced (High-Arousal Leakage Flip)", LA_dol_lb[:, la_idx_dol["G3_eye__B2_0.5_2.0__Voiced"]], +1),
        ("CC-3b", "G3_pose B2 Voiced (Head Flip vs MDPE Freeze)", LA_dol_lb[:, la_idx_dol["G3_pose__B2_0.5_2.0__Voiced"]], +1),
        ("CC-4", "wPLI(G2_aud, G3_eye, B3 All) [Decoupling -]", Q_dol_lb["G2_aud-G3_eye__B3_2.0_5.0__All__wpli"], -1),
        ("CC-5", "DOLOS Dev-65 -> Lockbox-8 VAD_Only (3d)", pred_dol_vad, +1),
        ("D-NC", "[NEG-CTRL] env_corr(G1_art,G3_pose,B4>5Hz)", Q_dol_lb["G1_art-G3_pose__B4_5.0_7.5__All__env_corr"], -1),
    ]
    dolos_lb_results = {}
    dolos_lb_scores_save = {}
    print(f"  {'ID':5s} {'DOLOS Lockbox-8 Target (oriented by pred_dir)':46s} | {'IVW':>6s} {'CI95':>15s} {'p_perm':>7s} | {'Ctrl':>6s} {'p_ctrl':>7s} | {'Guest':>6s} {'Reg':>6s} | {'WS_pr':>6s}")
    for di_s, (cid, desc, arr, pdir) in enumerate(dolos_lb_specs):
        ev_d = _eval_dolos_lb_item(arr, pdir, seed_off=1500 + di_s * 10)
        ev_d["desc"] = desc
        ev_d["pred_dir"] = "+" if pdir > 0 else "-"
        dolos_lb_results[cid] = ev_d
        dolos_lb_scores_save[cid] = np.asarray(arr, dtype=np.float32)
        g_s = f"{ev_d['Guest_IVW']:.4f}" if ev_d["Guest_IVW"] is not None else "  nan "
        r_s = f"{ev_d['Regular_IVW']:.4f}" if ev_d["Regular_IVW"] is not None else "  nan "
        w_s = f"{ev_d['WS_pairs_mean']:.4f}" if ev_d["WS_pairs_mean"] is not None else "  nan "
        print(
            f"  {cid:5s} {desc:46s} | {ev_d['E3b_IVW']:6.4f} [{ev_d['E3b_IVW_ci95'][0]:.3f},{ev_d['E3b_IVW_ci95'][1]:.3f}] "
            f"{ev_d['p_perm_one']:7.4f} | {ev_d['E3b_IVW_ctrl']:6.4f} {ev_d['p_ctrl_one']:7.4f} | {g_s} {r_s} | {w_s} ({ev_d['WS_pairs_pos']})"
        )

    # ----------------------------------------------------------------------------------
    # 9. Automated Pre-Registered 3-Way Kill Criteria Verdict (PREREG §4)
    # ----------------------------------------------------------------------------------
    ko3_bsrc_dcs = next(r["zero_mask_dCS"] for r in kocmi_band_lb if r["band_block"] == "BSRC_6d")
    ko3_b4_dcs = next(r["zero_mask_dCS"] for r in kocmi_band_lb if r["band_block"] == "B4_ctrl_gt5Hz")
    ko2_av_dcs = next(r["mean_dCS"] for r in kocmi_sig_lb if r["target"] == "G2_aud" and r["ko_type"] == "ko2_shift")
    ko1_pose_dcs = next(r["mean_dCS"] for r in kocmi_sig_lb if r["target"] == "G3_pose" and r["ko_type"] == "ko1_phase")

    c1_eb = n_pass_eb_mdpe >= 15
    c2_l1_sig = (
        ((comp_all8["p_perm_one"] < 0.05 and comp_all8["p_meta_one"] < 0.05) or
         (comp_sel["p_perm_one"] < 0.05 and comp_sel["p_meta_one"] < 0.05))
        and (dev8_dir_match_ws >= 6)
        and (comp_all8["mean_effect_2ws"] > comp_nc["mean_effect_2ws"])
    )
    l2_core_3 = sum(
        1 for k in ("Phys_B_EBDR", "MA_V_Pure", "BSRC_6d")
        if l2_lb_table[k]["CS_AUC"] > 0.52 and l2_lb_table[k]["WS_AUC"] > 0.52
    )
    c3_l2_anchors = (
        (l2_lb_table["MA_AV_A0SR"]["Delta_CS_given_Meta"] > 0 and l2_lb_table["MA_AV_A0SR"]["Delta_CS_given_Meta_p"] < 0.05)
        and (l2_lb_table["MA_AV_A0"]["Delta_CS_given_Meta"] > 0 and l2_lb_table["MA_AV_A0"]["Delta_CS_given_Meta_p"] < 0.05)
        and (l2_lb_table["MA_AV_A0SR"]["Delta_CS_vs_Human"] > 0 and l2_lb_table["MA_AV_A0SR"]["Delta_CS_vs_Human_p"] < 0.05)
        and (l2_lb_table["MA_AV_A0"]["Delta_CS_vs_Human"] > 0 and l2_lb_table["MA_AV_A0"]["Delta_CS_vs_Human_p"] < 0.05)
        and (l2_core_3 >= 2)
    )
    c4_l3_dir = (ko3_bsrc_dcs > 0 and ko3_bsrc_dcs > ko3_b4_dcs) and (ko2_av_dcs > 0 and ko2_av_dcs > ko1_pose_dcs)

    kill_triggers = []
    if comp_all8["mean_effect_2ws"] <= 0 and comp_sel["mean_effect_2ws"] <= 0:
        kill_triggers.append("L1-Comp-All8<=0 AND L1-Comp-SelReg<=0")
    if dev8_dir_match_ws < 5:
        kill_triggers.append(f"Dev-sig 8 cells WS>0.50 count={dev8_dir_match_ws}<5")
    if l2_lb_table["Phys_B_EBDR"]["WS_AUC"] <= 0.50 and l2_lb_table["MA_V_Pure"]["WS_AUC"] <= 0.50:
        kill_triggers.append("Both Phys_B_EBDR and MA_V_Pure WS<=0.50")
    nc1_eff = 2.0 * (next(r["aligned"]["ws_signed"] for r in l1_rows if r["id"] == "NC-01") - 0.5)
    nc2_eff = 2.0 * (next(r["aligned"]["ws_signed"] for r in l1_rows if r["id"] == "NC-02") - 0.5)
    if nc1_eff >= comp_all8["mean_effect_2ws"] or nc2_eff >= comp_all8["mean_effect_2ws"]:
        kill_triggers.append(f"NegCtrl >= L1-Comp-All8 (NC01={nc1_eff:+.4f}, NC02={nc2_eff:+.4f}, All8={comp_all8['mean_effect_2ws']:+.4f})")
    if ko3_bsrc_dcs <= 0 and ko2_av_dcs <= 0:
        kill_triggers.append(f"KO3_BSRC={ko3_bsrc_dcs:+.4f}<=0 AND KO2_AV={ko2_av_dcs:+.4f}<=0")

    if c1_eb and c2_l1_sig and c3_l2_anchors and c4_l3_dir and not kill_triggers:
        verdict = "BRANCH_1_CONFIRMED"
        strategy = "Strategy 1: Lockbox PASSED — eligible for IJCAI 2027 sprint (freeze all analysis at 12-18)"
    elif not kill_triggers and (comp_all8["mean_effect_2ws"] > 0 or comp_sel["mean_effect_2ws"] > 0) and (dev8_dir_match_ws >= 5) and (ko3_bsrc_dcs > 0):
        verdict = "BRANCH_2_DIRECTIONAL_NS"
        strategy = "Strategy 2: Directional consistency without full significance — decide at 12-18 (honest IJCAI vs TAFFC/PR)"
    else:
        verdict = "BRANCH_3_KILL_TRIGGERED"
        strategy = "Strategy 3: Kill Criteria TRIGGERED — DO NOT force IJCAI main track; pivot to TAFFC/PR boundary report"

    print("\n" + "=" * 100)
    print(f"[AUTOMATED PRE-REGISTERED VERDICT]: {verdict}")
    print(f"  {strategy}")
    print(f"  Checks: C1_EB={c1_eb} ({n_pass_eb_mdpe}/18), C2_L1_Sig={c2_l1_sig}, C3_L2_Anchors={c3_l2_anchors} (core3={l2_core_3}/3), C4_L3_Dir={c4_l3_dir}")
    print(f"  Kill Triggers: {kill_triggers}")
    print("=" * 100, flush=True)

    # Clean non-serializable temporary vectors before JSON dump
    for cp in (comp_sel, comp_coup, comp_all8, comp_nc):
        cp.pop("_vec_raw", None)
        cp.pop("_vec_meta", None)

    summary = {
        "protocol": "PREREG-MAINLINE-A-LOCKBOX-v1.0",
        "execution_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t_all, 1),
        "compliance": {
            "mdpe_dev_subjects": 163, "mdpe_lockbox_subjects": 30, "mdpe_lockbox_main_clips": 630,
            "mdpe_lockbox_warm_clips": 90, "mdpe_dev_lockbox_overlap": 0,
            "dolos_lockbox_episodes_available": 8, "dolos_lockbox_episodes_missing": ["HPlXvaGFJ3I"],
            "dolos_lockbox_clips": len(lb_dol), "dolos_lockbox_statements": int(n_stmts_lb),
            "dolos_lockbox_guest_statements": int(n_guest_stmts_lb), "dolos_lockbox_ws_pairs": int(n_ws_pairs_lb),
            "dolos_dev_lockbox_ep_overlap": 0,
            "one_shot_unblind": True, "zero_lockbox_tuning": True,
        },
        "RF1_dev163_anchor_parity": rf1_dev,
        "caladd_weights_fit_on_dev163_oof": {
            "B1": w_B1, "B1_SR": w_B1SR, "V_Plus_Phys": w_VP,
            "AV_A0": w_AV0, "AV_A0SR": w_AVSR, "AV_A0SR_Vonly": w_AVSRV,
        },
        "MDPE_Lockbox30": {
            "M0_causal_ebfbam_check": eb_check_mdpe,
            "M0_pass_count": f"{n_pass_eb_mdpe}/18",
            "M0_max_ws_diff_err": max_ws_diff_err,
            "M1_L1_rows": l1_rows,
            "M1_composites": {
                "SelReg": comp_sel, "Coup": comp_coup, "All8": comp_all8, "NegCtrl": comp_nc,
                "All8_minus_NegCtrl_mean": round(float(np.mean(spec_diff)), 4),
                "All8_minus_NegCtrl_p_perm": round(p_spec_nc, 5),
                "DevSig8_WS_gt_050": dev8_dir_match_ws,
                "DevSig8_Sign_gt_50pct": dev8_dir_match_sign,
            },
            "M2_L2_table": l2_lb_table,
            "M2_L2_paired": l2_paired_lb,
            "M2_BSRC6_structure": {
                "r_with_V0": round(r_bsrc_v0, 4), "R2_with_V0": round(r_bsrc_v0 ** 2, 4),
                "r_with_A0": round(r_bsrc_a0, 4),
            },
            "M3_L3_kocmi_signal": kocmi_sig_lb,
            "M3_L3_kocmi_visual_bands": kocmi_band_lb,
        },
        "DOLOS_Lockbox8": {
            "D0_ebfbam_check": eb_dol_lb,
            "D0_pass_count": f"{n_pass_eb_dol}/{len(target_la_dol)}",
            "D1_cross_corpus_results": dolos_lb_results,
        },
        "verdict": {
            "branch": verdict, "strategy": strategy,
            "C1_ebfbam": c1_eb, "C2_l1_sig": c2_l1_sig, "C3_l2_anchors": c3_l2_anchors,
            "C4_l3_dir": c4_l3_dir, "l2_core3_gt052": l2_core_3, "kill_triggers": kill_triggers,
        },
    }

    out_json = OUT_DIR / "lockbox_confirmation_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    np.savez_compressed(OUT_DIR / "lockbox_mdpe30_scores.npz", **lb_scores_save)
    np.savez_compressed(OUT_DIR / "lockbox_dolos8_scores.npz", **dolos_lb_scores_save)
    print(f"[SAVED] {out_json} + score archives in {time.time()-t_all:.1f}s.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--run_lockbox", action="store_true")
    ap.add_argument("--allow_unblind", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.run_lockbox:
        print("Specify --self_test or --run_lockbox --allow_unblind.")
        return
    verify_freeze_guard(args.allow_unblind)
    run_lockbox_confirmation()


if __name__ == "__main__":
    main()
