# RT-ERCS：动态遮挡与实时算力受限下的机器人可恢复安全导航框架

本交付包归档了 **实时事件触发可恢复安全控制与无损增量多模态运动规划框架（RT-ERCS）** 的完整源码、锁定模型权重、未见评测基准数据集、原始实验记录、英文出版级全套矢量图表（含 1080p 仿真演示视频）及中文科研成果汇报 Word 文档。

## 1. 方法概述与核心实测指标

面向视线受阻路口、窄会车湾及双通道中央岛中“盲区风险一步突增 + 车载 80.0 ms 硬截止计算超限”并发的安全导航问题，`RT-ERCS` 由三项核心机制组成：

1. **基于最迟安全更新时间（LSRT）的事件触发双层可恢复安全证书**：在主行驶轨迹之上预置 `k_b ∈ {1, 3, 5, 7}` 交错紧急制动支路，在 `[t_lad, t_LSRT)` 窗口内实现零查询安全复用，消除日常重复二阶制动验算，并在突发风险或计算超限时保障零查询应急驻车。
2. **互补四模态轨迹生成与共享时间片零误差（0.0-ULP）快速认证引擎**：生成空间走向与速度节奏互补的四类候选轨迹（`M0` 直通、`M1` 外切、`M2` 慢起跟进、`M3` 内探），每 15 拍共享 1 棵线段中点 `cKDTree` 并结合三角不等式四级无损裁剪，筛除 `80.3%` 冗余求距，与逐拍全量检查最大净空误差严格为 `0.000000 m`，单步主动备份认证均值压缩 `5.2` 倍至 `3.96–3.99 ms`。
3. **兼容轻量异步强化学习与免训练规则的双配置预算调度**：在同一实时安全引擎上提供 `RT-ERCS-RL`（`96,125` 可训练参数，单评论家保留超时样本异步更新）与 `RT-ERCS-Rule`（`0` 参数确定性余量/寿命状态机）两种互补配置。

### 核心锁定指标（全程 0 实体碰撞，零事后调参）

| 控制器配置 | 可训练参数 | 全新未见 `eval_v6` 非平稳完成率 (`n=240`) | `eval_v6` 单局平均状态查询 | `eval_v6` 超 80 ms 拍数 | 54 局真实物理墙钟完成率 / 总超限 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Non-Learned Ada+Skip (B=4)` | `0` | `86.25%` (`207/240`) | `19,570.4` | `8,102` | `77.78%` (`42/54`) / `1,331` |
| `Phase-3 ERCS-RL`（旧引擎 `B=4`） | `198,255` | `86.25%` (`207/240`) | `10,015.6` | `2,680` | `79.63%` (`43/54`) / `851` |
| **`RT-ERCS-Rule`（免训练双配置 B）** | **`0`** | **`84.58%` (`203/240`)** | **`2,926.5` (`-85.0%`)** | **`172` (`-93.6%`)** | **`83.33%` (`45/54`) / `175`** |
| **`RT-ERCS-RL`（轻量学习双配置 A）** | **`96,125`** | **`84.58%` (`203/240`)** | **`2,599.1` (`-86.7%`)** | **`129` (`-95.2%`)** | **`79.63%` (`43/54`) / `143`** |

---

## 2. 目录结构

```text
RT_ERCS_Final_Delivery/
├── data/                       # 未见测试集 (eval_v6, eval_v5, eval_v4, eval_v3) 与训练/密封划分数据及说明
├── logs/
│   ├── training/               # 正式强化学习与消融变体训练收敛记录
│   └── results/
│       ├── main/               # 未见 eval_v6 (720 局) 与 54 局配对真实物理墙钟汇总及逐局原始记录
│       ├── comparison/         # 先进基线对比与 0–250 ms 多延迟评测汇总表
│       ├── ablation/           # 同引擎机制消融与参数敏感性实验数据
│       ├── figures/            # 9 组主图 + 4 组补充图 (PDF/SVG/600-DPI PNG)、5 张三线表 (CSV/XLSX/TEX) 及英文图注
│       ├── cases/              # 1080p 闭环仿真演示视频 (MP4) 与高危反例/多拓扑轨迹遥测数据
│       └── docs/               # 15 页中文科研成果汇报 Word 文档 (RT_ERCS_科研成果汇报.docx)
├── models/                     # 正式评测权重 rt_ercs_rl.pt、冻结锚点 lah_sbg_sup.pt、核心源码镜像及模型卡片
├── train/                      # 统一命令行运行入口（快速校验、评估、训练、图表重绘）
├── utils/
│   ├── plotting/               # 出版级图表与三线表绘制脚本副本
│   └── system/                 # 保持原始包相对路径的完整闭环仿真与认证引擎源码系统
├── README.md                   # 项目总览与复现指南（本文件）
├── config.py                   # 顶层统一配置与检查点路径加载模块
└── requirements.txt            # Python 运行环境依赖清单
```

---

## 3. 环境安装与最短可用验证命令

建议使用 Python 3.10 或 3.11 环境安装依赖：

```bash
pip install -r requirements.txt
```

### 3.1 15 秒开箱即用闭环与哈希校验（推荐首步执行）

在解压后的包根目录下直接运行：

```bash
python train/verify_quickstart.py
```

该脚本自动核验正式评测权重 `models/rt_ercs_rl.pt` 与 `models/anchors/lah_sbg_sup.pt` 的 SHA-256 哈希，加载 `96,125` 参数策略与 `0` 参数规则控制器，在全新未见非平稳盲区十字路口 `79600000/3` 上运行完整闭环仿真并核对 `logs/results/main/` 正式实验指标。

### 3.2 一键重绘全套英文出版级图表与三线表

```bash
python train/rebuild_figures.py
```

输出自动同步至 `logs/results/figures/main/`（`Fig1..Fig9`）、`logs/results/figures/supplementary/`（`FigS1..FigS4`）与 `logs/results/figures/tables/`（`Table1..Table5`）。

只重跑图 9 和演示视频使用的三局 `eval_v6` 主动观察与绕行案例，并重新生成图和视频：

```bash
python utils/system/reports/PUBLICATION_FIGURES_FINAL/source/eval_v6_showcase.py --extract
```

省略 `--extract` 时，脚本直接从已保存的逐拍仿真数据生成图和视频。

### 3.3 复现未见测试集与真实物理墙钟评测 / 重新训练

```bash
# 运行未见 eval_v6 大规模固定时钟评估
python train/eval_rt_ercs.py --suite u1_v6 --workers 4

# 运行单进程隔离 80.0 ms 真实物理墙钟测试（54 局配对任务）
python train/eval_rt_ercs.py --suite w1_wall --wall-split all

# 在 train_fit (156 布局) 上重新训练并通过 train_val (24 布局) 锁定权重
python train/train_rt_ercs.py --algo parsimonious_fixed --iters 6 --workers 4 --seed 2080 --out-dir logs/retrain_output
```

---

## 4. 主要交付成果快速索引

- **方法论说明 Word 文档**：`logs/results/docs/01_RT_ERCS_方法论说明.docx`
- **代码架构与详细复现指南 Word 文档**：`logs/results/docs/02_RT_ERCS_代码架构与详细复现指南.docx`
- **核心实验结果简述 Word 文档**：`logs/results/docs/03_RT_ERCS_实验结果简述.docx`
- **完整科研成果汇报 Word 文档（15 页，`CN_Gshi` 标准排版）**：`logs/results/docs/RT_ERCS_科研成果汇报.docx`
- **英文 SCI 论文主图（9 组 × PDF/SVG/600-DPI PNG）**：`logs/results/figures/main/`
- **英文 SCI 论文补充图（4 组 × PDF/SVG/600-DPI PNG）**：`logs/results/figures/supplementary/`
- **核心学术三线表（5 张 × CSV/XLSX/LaTeX）**：`logs/results/figures/tables/`
- **完整英文图注、表注与数据溯源台账**：`logs/results/figures/captions/FIGURE_AND_TABLE_CAPTIONS.md`
- **1080p 科研仿真演示视频**：`logs/results/cases/RT_ERCS_Navigation_Simulation_Demo.mp4`
- **核心实时安全认证与策略模块**：`models/src/ercs_realtime_engine.py`、`models/src/final_ercs_shield.py`、`models/src/final_ercs_policy.py`
