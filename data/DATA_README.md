# 评测基准数据集与数据划分说明

本目录归档了 `RT-ERCS` 训练、模型选择与零调参独立测试所使用的全部结构化场景定义文件（无需额外下载外部数据集，开箱即用）：

## 1. 数据集目录结构

- `research_v2/`：基础几何布局与仿真器参数
  - `train.json`（180 个布局：严格划分为 156 个 `train_fit` 训练布局与 24 个 `train_val` 验证选模布局）
  - `test.json`（60 个密封独立测试布局，共 240 个任务，SHA-256: `b73c881e4970d85401e5c942cf4e5de3806aff7bc96a6a2d217b49b91e91173a`）
  - `development.json`、`freeze.json`：协议冻结清单
- `eval_v6/`：**最终零调参全新未见测试集**（ID `79600000..79600059`，60 个全新几何布局 × 4 条动态目标分支 = 240 个任务/工况，SHA-256: `070c1d75c7f6d773675562c0b9a90fa4475d1b68fa3116d822f838ec357aa9a4`）
  - 覆盖三类受限拓扑：`blind_crossing`（盲区十字路口）、`passing_bay`（单车道窄会车湾）、`two_channels`（双通道中央岛），以及 `stepped` / `staggered` 两种走廊几何变体
  - 三套评测工况：`nominal`（240 局）、`full_nonstationary`（240 局，含延迟抖动、CPU 负载突增、激光丢帧、盲区一步骤增）、`concurrent_surge_burst`（80 局并发突增高压测试）
- `eval_v5/`、`eval_v4/`、`eval_v3/`：跨代非平稳泛化对比与 54 局配对真实物理墙钟测试（36 局 `eval_v5` + 18 局 `eval_v6`）场景集

## 2. 防泄漏与划分隔离约束

模型训练仅访问 `train_fit`（156 布局），检查点锁定仅依据 `train_val`（24 布局，288 多工况任务）。`test.json`、`eval_v3`、`eval_v4`、`eval_v5` 与 `eval_v6` 均不参与任何训练、归一化拟合、阈值整定或早停选模。
