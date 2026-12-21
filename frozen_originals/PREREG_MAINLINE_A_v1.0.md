# Stage L · L5 MDPE 主线 A 预注册协议（`PREREG-MAINLINE-A-v1.0`）

> **版本**：`PREREG-MAINLINE-A-v1.0`　**日期**：2026-12-04　**状态**：冻结前定稿（SHA-256 封存于 `PREREG_MAINLINE_A_v1.0.sha256`）
> **上位文档**：[`MAINLINE_A_LITERATURE_AND_SPEC_DRAFT.md`](MAINLINE_A_LITERATURE_AND_SPEC_DRAFT.md)、[`PLAN_NONLLM_MICRODYN_COUPLING_v1.1_L10.md`](PLAN_NONLLM_MICRODYN_COUPLING_v1.1_L10.md)、[`v7_研究方案1105.md`](../../../00_研究方案/研究思路-4/v7_研究方案1105.md)、[`反馈原文_1120_提取.txt`](../../../08_汇报_20261120/源反馈/反馈原文_1120_提取.txt)
> **对应执行脚本**：[`code/mainline_a_suite.py`](code/mainline_a_suite.py)（运行前强制校验 `PREREG_MAINLINE_A_v1.0.md` 与 `code/mainline_a_suite.py` 双 SHA-256，且须显式 `--allow_unblind`）
> **证据级别诚实声明**：Step A1（[`stepA1_audit_summary.json`](mainline_a/stepA1_audit_summary.json)）已在 Dev-163 上完成标签盲可测性审计与探索性方向排查。因此本协议在 Dev-163 上的结果定位为**“冻结协议下的内部标准对决 + 机制归因验证（Internal Frozen-Protocol Benchmark & Attribution）”**；**严格零样本外部确证**仍完整保留给未触碰的 **MDPE 30 人锁箱（`split == "lockbox"`）** 与 **DOLOS 9 集锁箱**（本轮 Step A2 **绝对零接触锁箱**）。

---

## 一、合规边界与不变量（Hard Compliance）

1. **数据集**：严格限定 `MDPE-STD-EVAL-v2.0` Dev 集 **`163` 名被试 × `Q4–Q24` = `3,423` 主段**（5 折被试独立 CV），**`Q1–Q3` = `489` 热身段**仅作零标签因果个人基线（`Causal EB-FBAM` 与 `EB-DR-Causal`）。脚本内硬断言 `(split == "dev").all()` 与 `n_subj == 163`。
2. **零接触锁箱 & 零修改冻结产物**：不读取任何 `lockbox` 行；不修改 `PREREG_NONLLM_AV_v1.0.md`、`code/nonllm_phase2.py`、`phase2_av/` 或 Tier 1–3 产物。
3. **严格 Non-LLM**：不使用任何文本/ASR/LLM 语义特征。
4. **视觉骨干锁死**：冻结 `DINOv2-B/14 L10` @ 15 Hz（`clean_gop_tmod6` 去伪迹）+ 30 Hz 去刚性 MediaPipe 运动学 + 16 kHz 原始音频（RMS/VAD）+ 50 Hz `chinese-hubert-large` 语音锚。
5. **消除 Tier 3 混杂**：所有随机对照（`EQ-rand`）使用**确定性固定种子**，测试期严禁重采样（零 TTA）。

---

## 二、物理通道、频带与可测性筛选（源自 Step A1 标签盲审计）

1. **物理通道（视角 I 30 Hz + 视角 II 15 Hz）**：
   - `G1_art`（高可控·纯口颌 27 维 Blendshape 速度，剔除眉与头动）
   - `G2_aud`（高可控·16 kHz 音频 25 ms 短时 RMS 包络，同步至 30 Hz / 15 Hz）
   - `G3_pose`（低可控·SVD 正交化 3D 欧拉角速度 deg/s）
   - `G3_eye`（低可控·眉 5 维 + 眼 10 维 Blendshape 速度）
   - `L10_high` / `L10_low`（15 Hz `DINOv2-B/14 L10` 下半脸 / 上脸+头速度轨与频带 RMS）
2. **生物力学频带（Filter-Before-Masking：3 阶 Butterworth 零相位带通 + Hilbert 后再按 VAD 掩码聚合）**：
   - `B0 (0 Hz)`：静态基准偏移与 `Pause ↔ Voiced` 跨态静态位移范数（`pv_shift`）；
   - `B1 (0.05–0.5 Hz)`：慢漂移/冻结（仅全段作用域）；
   - `B2 (0.5–2.0 Hz)`：微动与韵律重音（全段 / `Voiced` / `Pause`）；
   - `B3 (2.0–5.0 Hz)`：音节构音节律带（全段 / `Voiced` / `Pause`）；
   - `B4 (> 5.0 Hz)`：**显式负控噪声带**（不进主特征，仅用于 KOCMI 特异性负控与频带边界对照）。
3. **四物理量可测性门裁决（Step A1 冻结，[`stepA1_measurability_matrix.csv`](mainline_a/stepA1_measurability_matrix.csv)）**：
   - `amp_ratio`（64/64 PASS）、`plv`（60/64 PASS）、`env_corr`（33/64 PASS）、`wpli`（13/64 PASS）→ 仅 `PASS` 格进入主模型与 L1；
   - **`lag_tau`（0/32 PASS，max `r=0.256`，`ICC=0.032`）→ 正式登记“不可测”并退出 L1 主判据与主特征**（精确复现 MU3D ML2 0/9 结论）。
4. **`Causal EB-FBAM` 操纵检查已先期通过**：Step A1 证明 18/18 通道-频带在 5 折未见测试被试上均显著降低跨被试频谱 ICC（`-0.101 ~ -0.404`，`p_perm = 0.0010`，`|r_det| ≤ 0.34 < 0.90`，被试内真假差值误差 `< 1e-9`）。

---

## 三、三层冻结主判据（L1 方向性 → L2 配对性能 → L3 KOCMI 归因）

### 3.1 L1 · 方向性配对符号检验与负荷分层（主科学发现层）

- **检验单位**：被试级 $\Delta_s = \operatorname{mean}_{u \in \text{lie}}(q_u) - \operatorname{mean}_{u \in \text{truth}}(q_u)$（$n = 163$ 人，每人 9 谎 / 12 真）。
- **统计口径**：单侧精确二项符号检验（$H_0: p = 0.5$）+ 被试级 Bootstrap 95% CI（2,000 次）+ 单侧 Wilcoxon 符号秩敏感性检验 + **BH FDR（$q < 0.10$）**；每格同时报告 **`align-off` 与 `Causal EB-FBAM aligned`** 两版及 **`LoLoad (self_eval ≤ 2)` vs `HiLoad (self_eval ≥ 3)`** 分层。
- **冻结 F1 检验家族（$m = 10$ 格，全部为 Step A1 `PASS` 格）**：

| 编号 | 物理量与通道/频带/VAD 态 | 理论机理 | 唯一预测方向（$\Delta = \text{lie} - \text{truth}$） |
|---|---|---|---|
| `F1-01` | `-log(L10_low / L10_high)`（`Voiced`） | 发声期构音必需 + 上脸/头认知冻结 | `Δ > 0` |
| `F1-02` | `amp_ratio(G1_art, G3_pose, B2 0.5–2Hz, Voiced)` | 30 Hz 去刚性口颌 vs 头姿选择性冻结 | `Δ > 0` |
| `F1-03` | `amp_ratio(G1_art, G3_pose, B3 2–5Hz, All)` | 音节带口颌 vs 头姿选择性冻结 | `Δ > 0` |
| `F1-04` | `L10_low_pv_shift`（`||mean(Pause)−mean(Voiced)||`） | 跨发声/停顿静态僵直锁死 | `Δ < 0` |
| `F1-05` | `PLV(G2_aud, G3_eye, B3 2–5Hz, Voiced)` | 发声期语音-眼眉相位解耦 | `Δ < 0` |
| `F1-06` | `PLV(L10_low, G2_aud15, B3 2–5Hz, Voiced)` | 发声期上脸-语音相位解耦 | `Δ < 0` |
| `F1-07` | `wPLI(G2_aud, G3_eye, B3 2–5Hz, All)` | 抗零滞后共源：语音-眼眉真相位解耦 | `Δ < 0` |
| `F1-08` | `wPLI(L10_high, G2_aud15, B1 0.05–0.5Hz, All)` | 抗零滞后共源：慢频构音-语音解耦 | `Δ < 0` |
| `F1-09` | `env_corr(L10_high, L10_low, B2 0.5–2Hz, Pause)` | 停顿期上下脸微动解耦 | `Δ < 0` |
| `F1-10` | `Gate1 -r_h (Voiced)` | 发声期口-声预测同步偏移（附高/低负荷交互） | `Δ > 0` |

- **负控对照列（不进 F1）**：`L10_log_el_eh_Pause`（验证 VAD 静音稀释假说）与 `B4 (>5 Hz)` 噪声带对应量。

---

### 3.2 L2 · 配对性能对决（`MDPE-STD-EVAL-v2.0`，5 折被试独立）

全部指标按 `MDPE-STD-EVAL-v2.0` 统一报告：`Cross-Subject AUC`（5 折均值 ± SD）、`Within-Subject AUC`、`LoWS` / `HiWS`、`Question-Stratified AUC`、`ΔAUC | Metadata (p)`、`ACC`、`Macro-F1`。

#### 实验矩阵（18 行，含逐位锚点复现、物理对齐三条件、CVPRW 频域基线与主线 A 完整系统）
- **锚点组（须与 Phase 2 逐位一致，`diff ≤ 0.0002`）**：
  1. `A0`：`HuBERT-large EB-DR-Causal`（锚：`0.5937 / 0.6013`）
  2. `A0_SR`：`JointDR(HuBERT-large, speechrate)`（锚：`0.5956 / 0.6012`）
  3. `V0`：`DINOv2 L10 split dynamic JointDR`（锚：`0.5429 / 0.5497`）
  4. `B1_CalAdd`：`CalAdd(A0, V0)`（Phase 2 最强闭式 AV 锚：`0.5991 / 0.6050`）
  5. `B1_CalAdd_SR`：`CalAdd(A0_SR, V0)`
- **低维纯物理算子组（~55 维显式物理特征，零 768d 高维嵌入；直接对应老师 `C vs B vs EQDIM`）**：
  6. `Phys_Raw`（条件 A：原始物理特征，无个人基线、无频带对齐）
  7. `Phys_EBFBAM_Only`（**纯测量层 `Causal EB-FBAM`**，无下游 `EB-DR`：独立隔离 `Causal EB-FBAM` 跨被试增益）
  8. `Phys_EQ_rand`（**确定性无 TTA 等维随机**频带增益，无下游 `EB-DR`）
  9. `Phys_B_EBDR`（条件 B：传统 `EB-DR-Causal`，无 `Causal EB-FBAM`）
  10. `Phys_C_EBFBAM_EBDR`（条件 C：`Causal EB-FBAM` + `EB-DR-Causal` 完整低维物理算子）
- **CVPRW 频域测谎基线组（Duan et al. *paper-only adaptation*，共享 `DINOv2 L10` 15 Hz 骨干，5 折 × 3 种子）**：
  11. `FAFA_SpecFilter`：`rFFT → 可学习频域滤波器(全1初始化+L2) → irFFT → SE → EB-DR-Causal`
  12. `FAFA_GRL`：`FAFA_SpecFilter` + 130 被试分类头 + GRL（Ganin schedule $\lambda: 0 \to 0.2$）+ Subject-ID Probe 审计
- **主线 A 确定性完整视觉 & 视听融合组**：
  13. `MA_V_Pure`（**100% 纯视觉、零音频/零 VAD**）：`JointDR` 融合 `DINOv2 L10` 解剖-频带匹配（`V_low B1+B2`、`V_high B0+B3`、`BSRC_diff`）+ `BSRC_6d`
  14. `MA_V_VAD`（视觉 + 音频 VAD 门控）：在 `MA_V_Pure` 基础上加入 5 维 VAD 门控视觉标量（`L10_log_el_eh_{All,Voiced,Pause}` + `L10_{high,low}_pv_shift`）
  15. `MA_V_Plus_Phys`：`CalAdd(MA_V_Pure, Phys_C_EBFBAM_EBDR)`（纯视觉频带 + 30 Hz/VAD 4 物理量）
  16. `MA_AV_A0`：`CalAdd(A0, MA_V_Pure, Phys_C_EBFBAM_EBDR)`（严格嵌套 5 折）
  17. `MA_AV_A0SR`：`CalAdd(A0_SR, MA_V_Pure, Phys_C_EBFBAM_EBDR)`（严格嵌套 5 折）
  18. `MA_AV_A0SR_Vonly`：`CalAdd(A0_SR, MA_V_Pure)`（纯 `DINOv2` 频带视觉 + 语音锚消融）

#### 冻结 L2 主假设族 F2（`Holm m = 4`，单侧被试聚类配对 Bootstrap 2,000 次）
- **`H_L2_1`（纯视觉突破）**：`MA_V_Pure` vs `V0`（`ΔCS > 0`），并检验 `MA_V_Pure` 自身是否同时通过视觉入场门 C2（`CS > 0.55`）与 C3（`Δ|Meta p < 0.05`）；
- **`H_L2_2`（胜过 CVPRW 频域黑盒对照）**：`MA_V_Pure` vs `FAFA_SpecFilter`（并报 vs `FAFA_GRL`）；
- **`H_L2_3`（测量层 `Causal EB-FBAM` 增益）**：`Phys_EBFBAM_Only` vs `Phys_Raw`（且检验 `Phys_EBFBAM_Only > Phys_EQ_rand`）；
- **`H_L2_4`（视听融合净增益）**：`MA_AV_A0` vs `A0`（同时以次级对照报 `MA_AV_A0` vs `B1_CalAdd` 与 `MA_AV_A0SR` vs `A0_SR` / `B1_CalAdd_SR`）。

---

### 3.3 L3 · KOCMI 信号级三类正交 Knockoff 归因矩阵（冻结读出模型，零重训）

针对冻结的 `Phys_C_EBFBAM_EBDR` 与 `MA_V_Pure` / `MA_AV_A0SR` 模型，直接对原始输入信号/频带施加三类正交虚拟干预（每格 $K = 50$ 次抽样，被试聚类配对 Bootstrap 1,000 次得 95% CI）：
1. **KO-1 · 信号级相位随机化（FFT 共轭对称，精确保持功率谱）**：逐模态作用于 `G2_aud`、`G3_pose`、`G3_eye`、`L10_low` 的原始时序 → **完整重算 4 物理量** → 送入冻结模型；检验纯跨模态时间/相位耦合贡献；
2. **KO-2 · 同人同标签跨题音频/VAD 错配 + 条件内循环平移（≥2 s）**：保留说话人身份、单通道边际分布与真伪标签先验，精准切断帧级音视对齐与 VAD 双态门控；
3. **KO-3 · 同人同标签跨区置换（置换 `V_high` 重算 `BSRC`）+ 生物力学单频带屏蔽（`B0 / B1 / B2 / B3` vs 负控 `B4 >5 Hz`）**：精准验证 `BSRC` 同段跨区对比贡献，并将总收益逐带归因分解。
4. **可归因硬判据**：目标通道/频带的干预效应 $\Delta\text{AUC}$ 95% CI 不含 0，且目标与负控（`B4 > 5 Hz` 屏蔽）差值的 95% CI 不含 0；同时报 KOCMI 分布偏移量 $\text{MAD}_{\text{KO}} = \mathbb{E}[|S(X) - S(\tilde{X})|]/\operatorname{std}(S)$。

---

## 四、止损与诚实写法规约（Kill Criteria & `faithful-ml-repro` Gate 5）

1. **`RF1` 锚点核对**：`A0`、`V0`、`B1_CalAdd` 相对 Phase 2 冻结值偏差 `> 0.0005` 立即中止查 bug；
2. **`RF4` 融合止损**：若 `MA_AV_A0` 或 `MA_AV_A0SR` 低于自身最强单模态分支，立即撤回“视听融合净增益”主张；
3. **KOCMI 诚实分化**：若 KO-3（跨区/频带选择性调控）显著而 KO-1（跨模态相位耦合）不显著，则如实定论为“收益主要由解剖-频带选择性调控（`BSRC-Band` + `VAD` 跨态冻结）驱动，跨模态瞬时相位耦合为次要/弱机制”，不夸大耦合贡献；
4. **L1 止损**：若 BH 后不足 2 个通道对/子族显著，按“在该数据条件下未检出一致方向”报告。
5. **跨库外推边界**：本轮全部数字严格限定在 MDPE Dev-163，任何锁箱或跨库泛化结论留待独立锁箱确证。
