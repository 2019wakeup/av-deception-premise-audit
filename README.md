# Public Archive: Prospectively Frozen Analysis Plan & One-Shot Lockbox Audit in MDPE and DOLOS

> **Mandatory Provenance & Timestamp Transparency Statement**  
> **The analysis plan was locally time-stamped and hashed on 2026-12-04/12-16 before lockbox unblinding, but the public archive was created on 2026-12-21 after unblinding; therefore we do not claim a publicly verifiable pre-registration.**  
>
> **本地冻结与外部归档时间差透明声明**：分析方案与执行脚本在锁箱启封前已于 **2026-12-04/05**（Dev 协议 `PREREG_MAINLINE_A_v1.0`）与 **2026-12-16 11:17**（锁箱协议 `PREREG_MAINLINE_A_LOCKBOX_v1.0`）完成本地时间戳与双 SHA-256 冻结，一次性锁箱运行日志落盘于 **2026-12-16 11:58**；本外部公开存档页创建于揭盲后的 **2026-12-21**，因此**不宣称可外部独立核验的揭盲前公开预注册**（记为 `prospectively frozen analysis plan (local hash; externally deposited after unblinding)`）。所有原始冻结文件未经任何重写或倒填时间戳。

---

## 1. Archive Structure

- **`frozen_originals/`** — Verbatim, unmodified copies of the locally frozen protocols, dual SHA-256 checksums, execution scripts, one-shot lockbox logs, and summary JSONs:
  - `PREREG_MAINLINE_A_v1.0.md` & `PREREG_MAINLINE_A_v1.0.sha256` (local mtime: `2026-12-05 00:06 / 04:09`)
  - `code/mainline_a_suite.py` (local mtime: `2026-12-05 04:08`)
  - `PREREG_MAINLINE_A_LOCKBOX_v1.0.md` & `PREREG_MAINLINE_A_LOCKBOX_v1.0.sha256` (local mtime: `2026-12-16 11:00 / 11:17`)
  - `code/mainline_a_lockbox_confirm.py` (local mtime: `2026-12-16 11:17`)
  - `mainline_a/lockbox_confirmation_run.log` (one-shot MDPE-30 + DOLOS-8 D0 run, local mtime: `2026-12-16 11:58`)
  - `mainline_a/run_dolos_lockbox8_d1_only.py` & `mainline_a/dolos_lockbox8_d1_run.log` (DOLOS-8 D1-only completion after `duration_s` all-NaN error, without rerunning MDPE, local mtime: `2026-12-16 12:00–12:01`)
  - `mainline_a/lockbox_confirmation_summary.json`, `mainline_a/dolos_lockbox8_d0_d1_results.json`, `mainline_a/stepA1_audit_summary.json`, `mainline_a/lockbox_power_and_dolos_blind_audit.json`, `mainline_a/mainline_a_summary.json`, `std_eval_anchors.json`
- **`p0_reconciliation_20261221/`** — Post-unblinding reconciliation, exact BH FDR tables, `lag_tau` exit note, and change/deviation log (`2026-12-20/21`, zero lockbox reruns):
  - `01_UNIFIED_TRUTH_TABLE_AND_AUDIT_STATS.md` (plus machine-readable CSVs `truth_table_mdpe_l2_23models.csv`, `truth_table_mdpe_m1_l1_bh.csv`, `truth_table_dolos8_d1_bh.csv`)
  - `02_LAG_TAU_EXIT_NOTE.md` (label-blind `0/32 FAIL` exit of `lag_tau`)
  - `03_FREEZE_HISTORY_CHANGE_AND_DEVIATION_LOG.md` (`12-04/05 -> 12-16` changes, execution deviations DEV-01..05, full SHA-256 ledger)
  - `build_p0_truth_tables.py` (deterministic read-only script regenerating the truth tables from frozen JSONs)
- **`MANIFEST_SHA256.txt`** — Complete SHA-256 manifest of all files in this archive.

---

## 2. Cryptographic Integrity Verification

```bash
# Verify original locally frozen dual SHA-256 files
cd frozen_originals
sha256sum -c PREREG_MAINLINE_A_v1.0.sha256
sha256sum -c PREREG_MAINLINE_A_LOCKBOX_v1.0.sha256

# Verify every file in this public archive
cd ..
sha256sum -c MANIFEST_SHA256.txt
```

---

## 3. Summary Verdict (MDPE Lockbox-30 & DOLOS Lockbox-8)

- **Automated Frozen Verdict**: `BRANCH_3_KILL_TRIGGERED` (two pre-specified hard stop criteria triggered on MDPE Lockbox-30: only `4/8 < 5/8` Dev-significant L1 cells preserved `WS > 0.50`, and negative control `NC-01` `WS = 0.5361` exceeded the 8-cell composite `L1-Comp-All8` `WS = 0.5079`).
- **Measurement-Level Check (`Causal EB-FBAM`)**: Passed manipulation check (`16/18` MDPE, `12/12` DOLOS), but did not translate into downstream detection gain (`Phys_EBFBAM_Only vs Phys_Raw: ΔCS = −0.0039, 95% CI [−0.0185, +0.0122], p = 0.697`).
- **Unimodal Anchor vs. Multimodal Fusion**: Unimodal speech `A0` achieved `CS = 0.6124 [0.570, 0.654], WS = 0.6160 (p = 0.0002)` (vs. single-rater `Human_Interviewer 0.5756`: `+0.0368, p = 0.093`, n.s.). Multimodal `MA_AV_A0` (`0.5901`) yielded a lower point estimate (`ΔCS = −0.0223, 95% CI [−0.0708, +0.0178], p = 0.829`, `SIS` point estimate `−3.64%`); because the CI crosses zero, **superiority over `A0` is not established** (neither inferiority nor equivalence is claimed).
- **Secondary Cross-Corpus Record (DOLOS-8)**: `0/7` primary tests reached significance (`E3b_IVW` CI half-widths `±0.18–0.25`; 8 available episodes, 198 clips, 61 statements, 7 dual-label speaker pairs).
- **Key Limitations**: $N = 30$ single-cell binomial power ≈ 48% ($N \approx 78$ for 80% power); `env_corr` synthetic positive control achieved `70.0–85.8% < 90%`; single-rater human scores without inter-rater Kappa; `B4 > 5 Hz` identity unresolved; external public archive deposited after unblinding (`2026-12-21`).

---

## 4. Data Licensing & Redistribution Notice

Raw MDPE and DOLOS video/audio media files are **not redistributed** in this archive due to dataset license and YouTube copyright restrictions. Researchers wishing to re-run feature extraction must obtain MDPE and DOLOS directly from their respective original authors under their EULAs.
