# TAFFC P0 交付件 #3：本地冻结时间线、`12-04/05 → 12-16` 协议变更与执行偏差完整日志

**日期**：2026-12-20（面向 12-21 18:00 P0 截点）  
**门控状态（J0 透明定性）**：**部分完成 / 不可外部核验揭盲前存在性**（本地双 SHA-256 冻结于揭盲前的 `2026-12-04/05` 与 `2026-12-16 11:17`，但外部公开归档创建于揭盲后的 `2026-12-21`）。

---

## 一、必须放入正文 / Limitations / 存档页的强制透明声明（按导师 12-20 审定原文）

> **English Standard Statement**:  
> *"The analysis plan was locally time-stamped and hashed on 2026-12-04/12-16 before lockbox unblinding, but the public archive was created on 2026-12-21 after unblinding; therefore we do not claim a publicly verifiable pre-registration."*

* **术语替换红线**：全稿不单独使用 `"pre-registered"` / `"publicly pre-registered"`，统一写为 **`prospectively frozen analysis plan (local hash; externally deposited after unblinding)`**。
* **时间精细注记**：`PREREG_MAINLINE_A_v1.0.md` 文本头签署日期为 `2026-12-04`，文件系统落盘时间为 `2026-12-05 00:06:03`，其与执行脚本 `code/mainline_a_suite.py` 的双 SHA-256 校验文件（`PREREG_MAINLINE_A_v1.0.sha256`）落盘于 `2026-12-05 04:09:13`；锁箱协议 `PREREG_MAINLINE_A_LOCKBOX_v1.0.md` 与执行脚本 `code/mainline_a_lockbox_confirm.py` 的双 SHA-256 冻结于 `2026-12-16 11:17:59`，**严格早于**一次性锁箱运行日志落盘时间 `2026-12-16 11:58:39`（滞后 41 分钟）。所有原始文件**未做任何重写、未倒填时间戳**。

---

## 二、本地冻结产物与 B/C/D 探索报告完整 SHA-256 校验总表

| 阶段 | 本地文件 mtime (UTC+8) | 字节数 | SHA-256（实测与原 `.sha256` 核验状态） | 路径（相对仓库根） |
|---|---|---:|---|---|
| Step A1 盲审 | `2026-12-04 23:42:06` | 117,685 | `169103192f97b8ff9a9e6698ccbec45f8771b2b4c96c1d874b70f995a8370b08` | `04_实验/阶段L/l5_mdpe/mainline_a/stepA1_audit_summary.json` |
| 主线 A 协议 v1.0 | `2026-12-05 00:06:03` | 12,112 | `8146b22a19d0516e1f59448e52efc2817c8dfc6473f03815e830e9189da3976b` ✅ 匹配 `.sha256` | `04_实验/阶段L/l5_mdpe/PREREG_MAINLINE_A_v1.0.md` |
| 主线 A 脚本 | `2026-12-05 04:08:26` | 88,140 | `1b62d816eb2b0f48627d5a56831921e8ca851553226f2189dad2fde8e34fc644` ✅ 匹配 `.sha256` | `04_实验/阶段L/l5_mdpe/code/mainline_a_suite.py` |
| 主线 A 冻结指纹 | `2026-12-05 04:09:13` | 183 | `5c67d8bb6de67037e1600191a91bd9225305b29ec4dfae46eabfca03d79925bf` | `04_实验/阶段L/l5_mdpe/PREREG_MAINLINE_A_v1.0.sha256` |
| Dev 主线 A 结果 | `2026-12-05 05:23:43` | 56,716 | `9d4f409996da97a627880240226835c5a54a19955863cc07423834dca1eb305d` | `04_实验/阶段L/l5_mdpe/mainline_a/mainline_a_summary.json` |
| 锁箱前盲态功效审计 | `2026-12-12 19:25:01` | 23,046 | `08af9b060d4a3ebfe946860541333ebce4dc8b76d6b832a82aee0562dc791a2e` | `04_实验/阶段L/l5_mdpe/mainline_a/lockbox_power_and_dolos_blind_audit.json` |
| **锁箱协议 v1.0** | **`2026-12-16 11:00:09`** | 12,938 | `ae346f8a448238dfedb39c822de1d612531a148f799833b43cd5a0e74a7d984d` ✅ 匹配 `.sha256` | `04_实验/阶段L/l5_mdpe/PREREG_MAINLINE_A_LOCKBOX_v1.0.md` |
| **锁箱执行脚本** | **`2026-12-16 11:17:11`** | 108,624 | `6a83f6e2f7c686cf9573f4a19e5184dd30c40a8d4ccc063020f7ce5a7993d803` ✅ 匹配 `.sha256` | `04_实验/阶段L/l5_mdpe/code/mainline_a_lockbox_confirm.py` |
| **锁箱冻结指纹** | **`2026-12-16 11:17:59`** | 201 | `e971239fb3274939e78901f3a2c4ade757519f9c926985954fc9b7c034a84ef5` | `04_实验/阶段L/l5_mdpe/PREREG_MAINLINE_A_LOCKBOX_v1.0.sha256` |
| **一次性锁箱原样日志** | **`2026-12-16 11:58:39`** | 14,429 | `7c5f5e39bf9d6f50020ef2683d5ab2101f65d02d0446f0649aa87fcbe293a37b` | `04_实验/阶段L/l5_mdpe/mainline_a/lockbox_confirmation_run.log` |
| DOLOS D1 补跑脚本 | `2026-12-16 12:00:46` | 16,212 | `be054cb6f3c8e2ce8e95b0bb516af5ad742e6f41b8b53843d0686e68c2246bee` | `04_实验/阶段L/l5_mdpe/mainline_a/run_dolos_lockbox8_d1_only.py` |
| DOLOS D1 补跑日志 | `2026-12-16 12:01:41` | 1,655 | `e42684ba354e137e06a08d3ac1f070d23260b87b82044b3ef0a0ed54c7fd130d` | `04_实验/阶段L/l5_mdpe/mainline_a/dolos_lockbox8_d1_run.log` |
| DOLOS D0/D1 结果 JSON | `2026-12-16 12:01:41` | 5,551 | `7d2d5914b3100c471d99c4e713c5f54e4523a1018c803a232e9f8d3ed2304646` | `04_实验/阶段L/l5_mdpe/mainline_a/dolos_lockbox8_d0_d1_results.json` |
| 双锁箱总表 JSON | `2026-12-16 12:03:02` | 32,052 | `e02e472b27fe5e05322474545605f2326a9ae09dd78c07aec83d1d5898f8d931` | `04_实验/阶段L/l5_mdpe/mainline_a/lockbox_confirmation_summary.json` |
| *Exploratory D.1 (B1)* | `2026-12-13 14:25:13` | 23,025 | `36560d476d50ec00c6053f9808205029f852144e76f777c6169ceab645faa883` *(早于启封)* | `04_实验/阶段L/l5_mdpe/stage1_quickchecks/B1_DOLOS_L10_BSRC_REPORT.md` |
| *Exploratory C (Stage3)* | `2026-12-13 18:07:55` | 13,893 | `bba24864cfcbb51d750d394a858f1a0c12f18d4ae5ed3d4dabd1578131b1f47c` *(早于启封)* | `04_实验/阶段L/l5_mdpe/stage3_dynamics/STAGE3_UNLABELED_DYNAMICS_REPORT.md` |
| *Exploratory D.2 (P0)* | `2026-12-15 10:29:51` | 29,659 | `af8895172ba8e4baab72dec3e5f30c43980692663a98edd90fb0bfbbd9bfb83e` *(早于启封)* | `04_实验/阶段L/l5_mdpe/clean_p0/P0_GAP_CLOSURE_REPORT_20261214.md` |
| *Exploratory B (Route A)* | `2026-12-15 19:00:20` | 11,949 | `b410e90fba92b5269124153c047bf2e5918ce1b07cb8df143655883fbfdb2c45` *(早于启封)* | `04_实验/阶段L/l5_mdpe/route_a_deep_seq/ROUTE_A_PILOT_GONOGO_REPORT_20261215.md` |

> **核验结论**：① `PREREG_MAINLINE_A_v1.0.sha256` 与 `PREREG_MAINLINE_A_LOCKBOX_v1.0.sha256` 内全部 4 项文件指纹与当前磁盘文件 **100% 逐位一致**；② 全部 4 份 Dev 探索报告（B/C/D）均落盘于 `12-13 ～ 12-15`，**早于 `12-16 11:58` 锁箱启封**，且各自报告内均记录了零锁箱交集断言。

---

## 三、`2026-12-04/05 → 2026-12-16` 协议变更透明披露（有无改动及原因）

| 维度 | `PREREG_MAINLINE_A_v1.0`（2026-12-04/05） | `PREREG_MAINLINE_A_LOCKBOX_v1.0`（2026-12-16 11:00） | 变更原因（均写死于锁箱启封前） |
|---|---|---|---|
| **评估数据域** | 仅限 MDPE Dev-163（5 折 CV，零锁箱接触） | 扩展为一次性评估 **MDPE 30 人锁箱**（主确证）+ **DOLOS 8/9 集锁箱**（次级跨库，提前登记 `HPlXvaGFJ3I` 21 段缺失） | 12-12 盲态可得性审计发现主目录 DOLOS 9 集全缺、备份库实存 8/9 集且含 `+2.0 s` 缓冲，故在揭盲前降格为低功效次级检查 |
| **模型与特征流水线** | 18 行核心模型 + `RF1` 锚点 + 固定正则超参 | **零改动**，100% 沿用 12-05 冻结流水线；仅在评估表显式补列 5 项锚点/参考行（`Human_Interviewer`, `K3_META`, `BSRC_6d`, `FAFA_SpecFilter_EBDR`, `FAFA_GRL_EBDR`，共 23 行）并要求 7 个 Dev `RF1` 锚点 `max_diff ≤ 0.001` 前置断言 | 严格禁止混入 12-13～12-15 的任何 Dev 新探索模型（`SmythZ`、Clean P0、Route A 均被显式排除） |
| **L1 检验补充** | 10 格逐格二项符号检验 + Wilcoxon + BH | 保留全部逐格检验，**新增 3 项预指定连续被试级复合分**（`L1-Comp-SelReg`, `L1-Comp-Coup`, `L1-Comp-All8`）+ 10,000 次置换 `p_perm` + 控元数据置换 `p_meta` + 负控特异性 `All8 − NegCtrl` | 12-12 盲态功效审计测出 $N=30$ 单格二项功效仅 `27%–48%`，故在揭盲前预指定连续复合分以平衡功效 |
| **决策门 / Kill Criteria** | Dev 内部止损规约（`RF1`, `RF4`, KOCMI 分化） | 新增 **三选一硬性机械判定规则**（§四：分支 1 CONFIRMED / 分支 2 DIRECTIONAL_NS / 分支 3 `BRANCH_3_KILL_TRIGGERED` 5 条硬否决触发器） | 响应导师 12-12 策略 1/2/3，锁箱启封前将 IJCAI 弃权条件写死为自动触发 |

---

## 四、锁箱执行偏差完整日志（Deviation Log，均零调参、零标签窥视）

| 编号 | 发生环节 | 偏差客观事实 | 处理方式与对主结论的影响 |
|---|---|---|---|
| **DEV-01** | MDPE 30 人锁箱特征提取 | 630 主段中 1 段极短片段（`145-21-21`，时长 `1.0 s`，`T15 = 15 < 16`）在物理特征提取中标记 `ok = False` 返回 `NaN`；其余 `629/630` 主段与 `90/90` 热身段全部正常提取 | 沿用 Dev-163 相同预处理规程，使用 **Dev-163 训练集特征中位数** 填充该段缺失值（零锁箱信息泄漏），影响面 `1/630 = 0.16%` |
| **DEV-02** | DOLOS 锁箱数据可得性与切片口径 | `bad_episodes.txt` 原列 9 集 / 219 段；`HPlXvaGFJ3I`（21 段）本地无源视频，实际评估本地实存全部 **8 集 / 198 段**（`/bigdisk/zc/deception/DOLOS_Video/`）；因 GOP 关键帧对齐中位时长 `6.97 s`（较 manifest `5.00 s` 多 `+2.0 s` 缓冲），帧率混杂 `24/25/29.97 fps` | 均在 12-12 盲审与 12-16 协议 §一.2 **揭盲前提前登记**；该库仅作低功效次级记录，不单独用于推翻或证实主结论 |
| **DEV-03** | DOLOS D1 协变量残差化报错与独立补跑 | 主脚本 `mainline_a_lockbox_confirm.py` 完整跑完 MDPE 全部 M0–M3 与 DOLOS D0（`12/12`）后，在 DOLOS D1 `X_ctrl_dol` 线性残差化处因 `duration_s` 全列缺失（`198/198 NaN`）抛出异常退出（未输出任何 D1 指标） | 严格遵守“**绝不重跑 MDPE 主锁箱**”铁律，未重跑主脚本；使用独立脚本 `mainline_a/run_dolos_lockbox8_d1_only.py` 仅对 `duration_s` 缺失列做中位数填充（等效控制 `rel_pos, srank, male, female` 其余 4 项协变量），单次完成 DOLOS D1 评估 |
| **DEV-04** | `KO-1` 边界保护（不改冻结结果） | 短停顿窗口在个别相位随机化抽样中偶发负均值触发 `log` 域报错 | 本地仅加非负截断保护，未改动任何模型参数、超参或上游脚本 |
| **DEV-05** | 历史报告三处 Dev 口径纠偏（12-20 自查） | 12-16 锁箱报告表 3.3 中 `K3_META` Dev CS 错录为 `0.5335`（实为 `0.5306` 5-fold / `0.5266` pooled；WS `0.5618`）、`BSRC_6d` Dev CS 错录为 `0.5387`（实为 `0.5513` 5-fold / `0.5562` WS）、`Human` 曾混引 WS `0.5392` 与 Pooled CS `0.5412`（5-fold CS `0.5411`） | 已在 `01_UNIFIED_TRUTH_TABLE_AND_AUDIT_STATS.md` 中逐项溯源并正式撤回两处错录数（`BSRC_6d` Dev→LB 同步修正为 `−0.0151`）；**锁箱实测数值零变动** |
