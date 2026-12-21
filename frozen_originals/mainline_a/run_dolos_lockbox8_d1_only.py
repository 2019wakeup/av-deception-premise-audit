#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One-Shot DOLOS Lockbox-8 (D0 + D1) Completion Script (`PREREG-MAINLINE-A-LOCKBOX-v1.0`).

MDPE Lockbox-30 (M0/M1/M2/M3) already completed one-shot in `lockbox_confirmation_run.log`
and is NEVER re-run. This script runs ONLY the DOLOS Lockbox-8 D0+D1 section verbatim from
`code/mainline_a_lockbox_confirm.py` lines 1463-1661, with column-median imputation of any
NaN in `X_ctrl_dol` (which caused `np.linalg.lstsq` DLASCL error before printing D1).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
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
import l0_probe as L0  # noqa: E402
import mainline_a_lockbox_confirm as LB  # noqa: E402
import stepA3_cross_corpus_dolos_dev as A3  # noqa: E402
import tier1_unimodal_ladder as T1  # noqa: E402

OUT_DIR = REPO / "04_实验/阶段L/l5_mdpe/mainline_a"
ZC_VID = Path("/bigdisk/zc/deception/DOLOS_Video")
SEED = LB.SEED


def main() -> None:
    t0 = time.time()
    dev_main, _ = T1.load_dev_manifest()
    y_dev = dev_main["label"].to_numpy(int)
    a1_dev = dict(np.load(OUT_DIR / "stepA1_dev163_cache.npz", allow_pickle=False))
    q_idx = {str(k): i for i, k in enumerate(a1_dev["qkeys"])}
    la_idx = {str(k): i for i, k in enumerate(a1_dev["lakeys"])}
    v_idx = {str(k): i for i, k in enumerate(a1_dev["vad_keys"])}

    bad_eps = [l.strip() for l in (REPO / "external/DOLOS/bad_episodes.txt").read_text().splitlines() if l.strip()]
    dev_dol_df = L0.design()
    assert not (set(bad_eps) & set(dev_dol_df["episode"].astype(str)))
    ds_dol = dd.build_dataset()["clips"]
    lb_dol_raw = ds_dol[ds_dol["episode"].isin(bad_eps)].copy()
    lb_dol_raw = lb_dol_raw[lb_dol_raw["clip"].map(lambda c: (ZC_VID / f"{c}.mp4").exists())].copy().reset_index(drop=True)

    n_workers = min(16, os.cpu_count() or 8)
    with cf.ProcessPoolExecutor(max_workers=n_workers) as pool:
        res_dol_lb = list(pool.map(LB._extract_dolos_lockbox_clip, lb_dol_raw["clip"].tolist(), chunksize=16))
    ok_dol = sum(1 for r in res_dol_lb if r.get("ok", False))
    print(f"[DOLOS-8] Physical extraction ok: {ok_dol}/{len(res_dol_lb)} in {time.time()-t0:.1f}s", flush=True)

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

    gtab = U.speaker_table()["gender"].reindex(lb_dol["clip"].to_numpy()).to_numpy()
    t0_s = lb_dol.groupby("block")["start_s"].transform("min")
    ep_max = lb_dol.groupby("episode")["end_s"].transform("max").clip(lower=1.0)
    srank = t0_s.groupby(lb_dol["episode"]).rank(method="dense")
    srank = (srank - 1) / (srank.groupby(lb_dol["episode"]).transform("max") - 1).clip(lower=1)
    X_ctrl_raw = np.column_stack([
        lb_dol["duration_s"].to_numpy(float),
        (lb_dol["start_s"] / ep_max).to_numpy(float),
        srank.to_numpy(float),
        (gtab == "male").astype(float),
        (gtab == "female").astype(float),
    ])
    ctrl_names = ["duration_s", "rel_pos", "srank", "male", "female"]
    nan_counts = {ctrl_names[j]: int((~np.isfinite(X_ctrl_raw[:, j])).sum()) for j in range(X_ctrl_raw.shape[1])}
    print(f"[DOLOS-8] X_ctrl non-finite counts before median impute: {nan_counts}", flush=True)
    X_ctrl_dol = X_ctrl_raw.copy()
    for j in range(X_ctrl_dol.shape[1]):
        col = X_ctrl_dol[:, j]
        bad = ~np.isfinite(col)
        if bad.any():
            med_j = float(np.nanmedian(col[~bad])) if (~bad).any() else 0.0
            X_ctrl_dol[bad, j] = med_j

    dev_dol_cache = np.load(OUT_DIR / "stepA3_dolos_dev_phys_cache.npz", allow_pickle=False)
    shared_cols_dol = [str(c) for c in dev_dol_cache["col_names"]]
    la_keys_dol = [str(k) for k in dev_dol_cache["la_keys"]]
    la_idx_dol = {k: i for i, k in enumerate(la_keys_dol)}
    X_dol_dev = dev_dol_cache["X_dol"].astype(np.float64)
    LA_dol_dev = dev_dol_cache["LA_dol"].astype(np.float64)
    epspk_dol_dev = (dev_dol_df["episode"].astype(str) + "::" + dev_dol_df["spk"].astype(str)).to_numpy()
    y_dol_dev = dev_dol_df["label"].to_numpy(int)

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

    n_stmts_lb = int(lb_dol["block"].nunique())
    n_guest_stmts_lb = int(lb_dol[lb_dol["guest"]]["block"].nunique())
    n_ws_pairs_lb = int(sum(
        1 for g in np.unique(epspk_dol_lb)
        if np.any(y_dol_lb[epspk_dol_lb == g] == 1) and np.any(y_dol_lb[epspk_dol_lb == g] == 0)
    ))
    print(f"  DOLOS Lockbox-8: 8 eps | {len(lb_dol)} clips | {n_stmts_lb} statements (Guest={n_guest_stmts_lb}) | {n_ws_pairs_lb} WS dual-label pairs", flush=True)

    # D0: EB-FBAM Manipulation Check
    rng_p = np.random.default_rng(SEED + 11)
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
        icc_b = LB.compute_icc_1way(a_raw, epspk_dol_lb)
        icc_a = LB.compute_icc_1way(a_raw + G_te[:, 0], epspk_dol_lb)
        icc_eq = LB.compute_icc_1way(a_raw + eq_vec, epspk_dol_lb)
        uniq_g = np.unique(epspk_dol_lb)
        g2i = {gr: i for i, gr in enumerate(uniq_g)}
        rgi = np.array([g2i[gr] for gr in epspk_dol_lb])
        grp_g = np.array([g_map[gr][0] for gr in uniq_g])
        perms = [LB.compute_icc_1way(a_raw + rng_p.permutation(grp_g)[rgi], epspk_dol_lb) for _ in range(1000)]
        p_perm = float((np.sum(np.array(perms) <= icc_a) + 1) / 1001)
        passed = bool((icc_a < icc_b) and (p_perm < 0.01))
        if passed:
            n_pass_eb_dol += 1
        eb_dol_lb[k_la] = {
            "icc_before": round(icc_b, 4), "icc_after": round(icc_a, 4),
            "icc_eq": round(icc_eq, 4), "p_perm": round(p_perm, 5), "pass": passed,
        }
    print(f"  [D0 DOLOS Lockbox-8 EB-FBAM Manipulation Check]: {n_pass_eb_dol}/{len(target_la_dol)} PASS", flush=True)

    # D1: Cross-Corpus Invariants & Polarity Flip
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

        ws_aucs = []
        ws_pos = 0
        for gr in np.unique(epspk_dol_lb):
            m = (epspk_dol_lb == gr) & np.isfinite(s)
            ys, vs = y_dol_lb[m], s[m]
            if np.any(ys == 1) and np.any(ys == 0):
                ws_aucs.append(float(roc_auc_score(ys, vs)))
                if float(np.mean(vs[ys == 1]) - np.mean(vs[ys == 0])) > 0:
                    ws_pos += 1
        return {
            "E3b_IVW": round(float(r_all.est), 4),
            "E3b_IVW_ci95": [round(float(r_all.ci_lo), 4), round(float(r_all.ci_hi), 4)],
            "p_perm_one": round(float(r_all.p_one), 5),
            "E3b_IVW_ctrl": round(float(r_ctrl.est), 4),
            "p_ctrl_one": round(float(r_ctrl.p_one), 5),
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
            f"{ev_d['p_perm_one']:7.4f} | {ev_d['E3b_IVW_ctrl']:6.4f} {ev_d['p_ctrl_one']:7.4f} | {g_s} {r_s} | {w_s} ({ev_d['WS_pairs_pos']})",
            flush=True,
        )

    out_obj = {
        "protocol": "PREREG-MAINLINE-A-LOCKBOX-v1.0 (DOLOS-8 D0+D1 completion)",
        "execution_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "episodes_available": 8,
        "episodes_missing": ["HPlXvaGFJ3I"],
        "n_clips": len(lb_dol),
        "n_statements": n_stmts_lb,
        "n_guest_statements": n_guest_stmts_lb,
        "n_ws_dual_label_pairs": n_ws_pairs_lb,
        "X_ctrl_nonfinite_imputed": nan_counts,
        "D0_ebfbam_check": eb_dol_lb,
        "D0_pass_count": f"{n_pass_eb_dol}/{len(target_la_dol)}",
        "D1_cross_corpus_results": dolos_lb_results,
    }
    out_p = OUT_DIR / "dolos_lockbox8_d0_d1_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2, ensure_ascii=False)
    np.savez_compressed(OUT_DIR / "lockbox_dolos8_scores.npz", **dolos_lb_scores_save)
    print(f"[SAVED] {out_p} in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
