# Stage L · L5 主线 A 双锁箱一次性确证预注册协议（`PREREG-MAINLINE-A-LOCKBOX-v1.0`）

> **版本**：`PREREG-MAINLINE-A-LOCKBOX-v1.0` ｜ **冻结日期**：2026-12-16 ｜ **上位预注册**：[`PREREG_MAINLINE_A_v1.0.md`](PREREG_MAINLINE_A_v1.0.md)（2026-12-04 冻结）  
> **执行脚本**：[`code/mainline_a_lockbox_confirm.py`](code/mainline_a_lockbox_confirm.py)（运行 `--run_lockbox --allow_unblind` 前强制双 SHA-256 校验 `PREREG_MAINLINE_A_LOCKBOX_v1.0.sha256`）  
> **最高合规宣言**：
> 1. **此前零标签接触**：MDPE `30` 人锁箱（`split == "lockbox"`，`720` 段 = `630` 主段 `Q4–Q24` + `90` 热身段 `Q1–Q3`）与 DOLOS `8/9` 集锁箱（`bad_episodes.txt` 中本地实存 `8` 集 / `198` 段；第 6 集 `HPlXvaGFJ3I` `21` 段全盘缺失，提前登记）在签署本预注册前**零标签接触**（所有特征补提均严格 100% 标签盲）；
> 2. **严格忠实 12-05 主线 A 模型**：**100% 沿用 `PREREG-MAINLINE-A-v1.0` 冻结流程与超参**，严禁混入 12-13～12-15 在 Dev 上探索的新模型（如 SmythZ、Clean P0 Ridge、CS-CMSeqNet），严禁在锁箱上做任何超参/特征/权重选择；
> 3. **一次性启封、原样落盘**：本脚本仅执行一次，无论结果落入哪个分支，全部指标原样入档、严禁修改超参重跑。

---

## 一、两套锁箱的数据规格与前置功效注记（写于揭盲前）

1. **主确证场地 · MDPE 30 人独立锁箱**：
   - 样本量：`30` 名完全未见被试 × `24` 段 = `720` 段（`Q1–Q3` = `90` 段无标签因果热身；`Q4–Q24` = `630` 主段，每人恒定 `9` 谎 / `12` 真，题序与真伪逐人随机）；
   - 数据完整性：`720/720` 视频、`720/720` 音频、`720/720` 30 Hz MediaPipe、`720/720` 15 Hz DINOv2-B/14 L10、`720/720` `chinese-hubert-large`、`630/630` 人类面试官评分与主观负荷自评；
   - **前置功效边界**（源自 12-12 盲审 [`LOCKBOX_POWER_AND_DOLOS_BLIND_AUDIT_REPORT.md`](LOCKBOX_POWER_AND_DOLOS_BLIND_AUDIT_REPORT.md)）：在 $N=30$ 上，单格二项符号检验（单侧 $\alpha=0.05$ 临界 `20/30 = 66.7%`）对 `60%–64%` 效应的功效仅 `27%–48%`，L2 细微配对增量（`+0.008`）功效仅 `15%–26%`。因此本协议在**保留全部逐格二项检验与配对对照**的同时，预指定**连续被试级复合方向检验（`L1-Comp-SelReg`、`L1-Comp-Coup`、`L1-Comp-All8`）**与**被试内置换检验 + 控元数据检验**，以客观平衡检验效力与多重比较风险。

2. **次级跨库边界场地 · DOLOS 8 集锁箱（`bad_episodes.txt` 可得上限）**：
   - 样本量：`bad_episodes.txt` 原列 `9` 集 / `219` 段；其中 `HPlXvaGFJ3I`（`21` 段）本地无源视频，实际可得 **`8` 集 / `198` 段**（来自 `/bigdisk/zc/deception/DOLOS_Video/`，`198/198` `h264` 可解码含音轨，`det_rate` 中位 `0.9931`；`29` 名说话人，含 `18` 名未见嘉宾 `97` 段、`11` 名常驻 `101` 段）；
   - **口径偏差提前登记**：`zc/DOLOS_Video/` 切片因 GOP 关键帧对齐中位时长 `6.97 s`（较 manifest 标注 `5.00 s` 多约 `+2.0 s` 缓冲），且仅 `8` 集（`MDE80 ≈ 0.17–0.21`）。因此 DOLOS 8 集严格定位为**跨库方向性与零样本外推验证（次级）**，单凭 8 集上的 `n.s.` 不单独否决 MDPE 30 人主确证。

---

## 二、Dev-163 → Lockbox-30 冻结推理规则（零泄漏、零再调参）

所有参数与统计量严格在 **MDPE Dev-163**（`163` 人 / `3,423` 主段 + `489` 热身段）上拟合冻结，对 Lockbox-30 每名被试完全独立、严格因果推理：

1. **锚点逐位复现门（`RF1` 前置断言）**：在触碰锁箱前，脚本必须先在 Dev-163 上逐位核对 `PREREG-MAINLINE-A-v1.0` 锚点（`A0=0.5937`, `V0=0.5429`, `B1_CalAdd=0.5991`, `MA_V_Pure=0.5543`, `Phys_B_EBDR=0.5625`, `MA_AV_A0=0.6027`, `MA_AV_A0SR=0.6034`，允许误差 `≤ 0.001`）。
2. **`Causal EB-FBAM`**：群体先验 $(\mu^{\text{pop}}_{c,b}, \tau^2_{c,b}, \sigma^2_{c,b})$ 仅用 Dev-163 估计；每个锁箱被试的静态频谱增益 $\log\gamma_{s,c,b}$ 严格仅用该被试自己的 `Q1–Q3` 无标签热身段计算（零 `Q4–Q24` 接触、零标签接触）。`EQ-rand` 使用与锁箱增益标准差匹配的固定种子随机增益（零 TTA）。
3. **MediaPipe Gate 1 残差（`F1-10` 与 `GATE1__*`）**：直接加载已冻结的 5 折 Dev checkpoint（`/bigdisk/lhg/mdpe_cache/gate1_ckpts/fold_{0..4}.pt`），对每段锁箱视频前向推理后取 5 折逐帧平均 `(r_h, r_l, valid_al)`，零重训。
4. **单分支 / 多块 `EB-DR-Causal` & `JointDR` 读出模型**：
   - 在全部 `163` 名 Dev 被试上拟合 `EB.fit_eb_stats_train`、中位缺失填充与 `StandardScaler`，正则强度 $\alpha$ 严格取 **Dev-163 5 折 CV 已选出的中位 $\alpha$**（见 `mainline_a_suite.py` 冻结逻辑，零接触锁箱选参）；
   - 对每个锁箱被试施加严格因果 `EB.apply_eb_dr_split(..., mode="eb_dr_causal")`（仅用该被试 `order < t` 历史，零跨人/零未来泄漏）。
5. **融合头 `CalAdd`（`B1_CalAdd`, `B1_CalAdd_SR`, `MA_V_Plus_Phys`, `MA_AV_A0`, `MA_AV_A0SR`, `MA_AV_A0SR_Vonly`）**：严格在 **Dev-163 OOF 预测分数**（`mainline_a_oofs.npz`）上拟合 `StandardScaler + LogisticRegression(C=1.0)`，直接对锁箱各分支输出打分。
6. **元数据基线 `K3_META`**：严格在 Dev-163 上拟合 4 维元数据 `[dur_video_s, log1p(mp4_bytes), is_h264, fps_val]` 逻辑回归，用于计算锁箱上的 `K3_META` 基准及控元数据后的条件增量 `ΔCS|Meta` 与控元数据置换 $p$。
7. **CVPRW 对照 `FAFA_SpecFilter` / `FAFA_GRL`**：在 Dev-163 5 折 × 3 种子冻结训练（15 个模型集成）后推理锁箱。
8. **DOLOS 8 集零样本与跨库模型**：
   - `MDPE Dev-163 → DOLOS Lockbox-8`：冻结 Dev-163 拟合的 3d `VAD` 与 71d `SelReg` Ridge，在锁箱 8 集上仅用无标签 `StandardScaler` 对齐后打分；
   - `DOLOS Dev-65 → DOLOS Lockbox-8`：冻结 Dev-65 拟合的 `MA_DOLOS_VAD_Only (3d)` 打分；
   - `EB-FBAM` 操纵检查：用 Dev-65 群体先验估计锁箱 8 集各说话人-集组增益，检验 12 格跨人 `ICC` 下降与 1,000 次置换 $p$。

---

## 三、锁箱冻结主次检验与必报指标（对齐老师 12-12 要求）

### 3.1 MDPE 30 人锁箱（主确证场）

1. **M0 · 测量层操纵检查（`Causal EB-FBAM`）**：`18` 个通道-频带格在 `30` 名未见被试上的 `ICC` 变化、1,000 次置换 $p$、`EQ-rand` 对照、被试内条件差保真误差（`< 1e-9`）。
2. **M1 · L1 方向性主检验（10 格 `F1-01..10` + 2 负控 `NC-01`, `NC-02`，唯一冻结方向沿用 `PREREG-MAINLINE-A-v1.0`）**：
   - **逐格必报**：一致人数 `k/30 (%)`、精确单侧二项 $p_{\text{sign}}$ 与 BH $q$、被试级连续单侧符号翻转置换 $p_{\text{perm}}$（`10,000` 次）、单侧 Wilcoxon $p_{\text{wilc}}$、有向被试内 `WS AUC`（95% CI）、低/高负荷分层（`LoWS / HiWS`）、**控元数据后逐格单侧置换 $p_{\text{meta}}$**（逐段线性回归残差化 `K3_META` 分数后重算被试内真谎差并做 `10,000` 次被试级符号翻转置换）。
   - **预注册主复合检验（对抗 $N=30$ 单格功效局限）**：对每格在 `30` 名被试的被试内标准化效应（Cohen's $d_s$ / `2*(WS_s - 0.5)`）按预定义方向取平均，构造三项复合分并均报 `10,000` 次被试级符号翻转置换 $p_{\text{perm}}$ 与**控元数据后置换 $p_{\text{meta}}$**：
     - **`L1-Comp-SelReg`**（选择性调控 4 格：`F1-01..04`）；
     - **`L1-Comp-Coup`**（Dev 显著耦合 4 格：`F1-05, F1-07, F1-08, F1-10`）；
     - **`L1-Comp-All8`**（Dev 全部 8 个显著 L1 格：`F1-01..05, F1-07, F1-08, F1-10`）；
     - **特异性负控检验**：`L1-Comp-All8 − mean(NC-01, NC-02) > 0`（`10,000` 次置换 $p$）。
3. **M2 · L2 核心模型对决与锚点检验（`630` 主段 / `30` 未见被试）**：
   - 全部 `23` 行（含 `Human_Interviewer`, `K3_META`, `BSRC_6d`, `A0`, `A0_SR`, `V0`, `B1_CalAdd`, `B1_CalAdd_SR`, `Phys_*`, `FAFA_SpecFilter*`, `FAFA_GRL*`, `MA_V_Pure`, `MA_V_VAD`, `MA_V_Plus_Phys`, `MA_AV_A0`, `MA_AV_A0SR`, `MA_AV_A0SR_Vonly`）统一报：`CS AUC`（+ 2,000 次被试聚类 Bootstrap 95% CI + 5,000 次被试内标签置换 $p_{\text{perm}}$）、`WS AUC`（+ 10,000 次符号翻转 $p_{\text{ws}}$）、`ΔCS|Meta` 与单侧 $p$（控 Dev 冻结 `K3_META`）、`ΔCS vs Human_Interviewer` 与单侧 $p$、`LoWS / HiWS`、`ACC / Macro-F1`；
   - 专项复核：① `BSRC_6d` 与 `V0` 的相关 $r$ / 方差解释率 $R^2$ 及与 `A0` 的正交性 $r$；② `RF4` 融合检查（`MA_AV_A0 − A0`, `MA_AV_A0SR − A0_SR`）；③ 明确遵循“不写 `n.s.` 融合增益、写机制验证性增量”的写作纪律。
4. **M3 · L3 信号级 KOCMI 归因（$K = 50$，完全冻结的 Dev-163 模型，零重训）**：
   - `KO-1` 保功率谱（`<1e-15`）相位随机化：`G2_aud`、`L10_low` vs 负控 `G3_pose`、`G3_eye`；
   - `KO-2` 循环平移（`≥ 2 s`）：`G2_aud + VAD`、`L10_low`；
   - `KO-3` 冻结零遮蔽（`MA_V_Pure + B4`）：`BSRC_6d`、`B1+B2`、`B3`、`B0` vs 负控 `B4 (>5 Hz)`。

### 3.2 DOLOS 8 集锁箱（次级跨库边界场，`198` 段）

严格按 `EVAL-PROTOCOL-v2.0`（唯一陈述级 `E3b_IVW` + 10,000 次集内陈述置换 $p_{\text{perm}}$ + 控时长/集内位置/性别协变量残差化后 `E3b_IVW_ctrl` 与 $p_{\text{ctrl}}$ + 同集同人配对 `WS_pairs` + `Guest / Regular` 拆分）报告：
1. **D0 · 操纵检查**：`EB-FBAM` 12 格 `ICC` 下降与 1,000 次置换 $p$；
2. **D1 · 跨库不变量与极性翻转（全部唯一方向由 Dev-65 / MDPE Dev-163 预冻结）**：
   - `CC-1`：`VAD voiced_ratio`（预测 `+`）；
   - `CC-2`：`MDPE Dev-163 → DOLOS Lockbox-8` 零样本 `M2D_VAD_CorpusAlign (3d)` 与 `M2D_SelReg_CorpusAlign (71d)`（预测 `+`）；
   - `CC-3`：高唤醒极性翻转 `G3_eye B2 Voiced`（预测 `+`）与 `G3_pose B2 Voiced`（预测 `+`，与 MDPE 冻结反号）；
   - `CC-4`：跨库同向解耦 `wPLI(G2_aud, G3_eye, B3 All)`（预测 `-`）；
   - `CC-5`：`DOLOS Dev-65 → Lockbox-8` 冻结 `MA_DOLOS_VAD_Only (3d)`（预测 `+`）；
   - `D-NC`：负控 `env_corr(G1_art, G3_pose, B4 > 5 Hz)`（预期近 `0.50`）。

---

## 四、三选一硬性 Kill Criteria（严格对应老师 12-12 策略 1 / 2 / 3，揭盲前写死）

| 判定分支 | 对应策略 | 冻结判据（全部基于 MDPE 30 人主锁箱；DOLOS 8 集作次级跨库辅证） | 12-18 决策执行纪律 |
|---|---|---|---|
| **分支 1：锁箱通过（CONFIRMED）** | **策略 1：冲 IJCAI 2027** | 同时满足 4 条：<br>① `Causal EB-FBAM` 操纵检查通过 `≥ 15/18` 格（`p_perm < 0.01`）；<br>② **L1 主方向确证**：`L1-Comp-All8`（或 `L1-Comp-SelReg`）单侧置换 `p_perm < 0.05` **且** 控元数据后 `p_meta < 0.05`，**且** `≥ 6/8` 个 Dev 显著 L1 格方向与预测一致（`WS > 0.50`），**且** `L1-Comp-All8 > mean(NC-01, NC-02)`；<br>③ **L2 核心锚点成立**：`MA_AV_A0SR` 与 `MA_AV_A0` 均显著优于 `K3_META`（`ΔCS\|Meta > 0, p < 0.05`）与 `Human_Interviewer`（`p < 0.05`），且 `Phys_B_EBDR` / `MA_V_Pure` / `BSRC_6d` 至少 2 项满足 `CS > 0.52` 且 `WS > 0.52`；<br>④ **L3 归因方向一致**：`KO-3 BSRC_6d` 与 `KO-2 G2_aud+VAD` 均呈正向掉点（`ΔCS > 0`）且大于对应负控（`B4 > 5 Hz` / `G3_pose` 相位）。 | 12-18 拍板冲 IJCAI（01-04 摘要 / 01-11 全文），冻结一切新分析，全程执行临界数字分层与诚实表述（并纳入 12-13 B1 DOLOS `R²=19.2%` 与 Stage III 非线性边界修正）。 |
| **分支 2：方向一致但未达显著（DIRECTIONAL_NS）** | **策略 2：谨慎可投 IJCAI 或转边界，12-18 拍板** | `L1-Comp-All8 > 0`（或 `L1-Comp-SelReg > 0`）、`≥ 5/8` 个 Dev 显著 L1 格方向一致、`Phys_B_EBDR` 与 `MA_V_Pure` 至少 1 项 `WS > 0.50` 且 `KO-3 BSRC_6d > 0`，但 **未同时满足** 分支 1 的 `p_perm < 0.05` 与 `p_meta < 0.05`（或仅差单项落入 $N=30$ 低功效灰色区）。 | 按“验证性证据 + 小样本锁箱边界”诚实呈现；12-18 与老师共同权衡是否冲 IJCAI 还是直接转 TAFFC/PR。 |
| **分支 3：锁箱未检出（KILL_TRIGGERED）** | **策略 3：触发 Kill Criteria，不硬冲 IJCAI 主 track** | 出现以下任一情况：<br>• `L1-Comp-All8 ≤ 0` **且** `L1-Comp-SelReg ≤ 0`；<br>• Dev 显著 8 格中 `< 5/8` 方向一致；<br>• `Phys_B_EBDR` 与 `MA_V_Pure` 均塌缩至 `WS ≤ 0.50`；<br>• 负控 `NC-01` 或 `NC-02` 效应大于等于 `L1-Comp-All8`；<br>• `KO-3 BSRC_6d ≤ 0` **且** `KO-2 G2_aud+VAD ≤ 0`。 | **铁律执行**：绝不硬冲 IJCAI 主 track，立即转写干净的边界与方法学报告（TAFFC/PR），彻底释放时间保 CMAS → NeurIPS。 |
