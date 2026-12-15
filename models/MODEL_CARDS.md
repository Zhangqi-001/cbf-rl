# 模型权重清单、输入输出约定与哈希校验

## 1. 正式评测与对比检查点

| 权重文件 | 角色状态 | 可训练参数量 | SHA-256 | 说明 |
| :--- | :--- | :---: | :--- | :--- |
| `rt_ercs_rl.pt` | **正式评测主权重** | `96,125` | `b7c23eb1d77bdc824531218c3b87528e01cb980241872b4ccc7d270570eaca51` | 产出报告与论文图表全部 `RT-ERCS-RL` 指标的锁定权重（由 `train_val` 选出） |
| `anchors/lah_sbg_sup.pt` | **冻结几何锚点** | `0`（推理冻结） | `9fac451a570ae73eaae31bf0a5f2c5e58af9e12835b314cbe37621aba4c5c1ee` | 四模态监督轨迹先验编码器（`RT-ERCS-RL` 与 `RT-ERCS-Rule` 共用） |
| `ablations/rt_ercs_sc_pdo_rl.pt` | 同引擎消融权重 | `133,710` | `50c79ef2f1bb5b57597c852b3a05ffaabf6361d72cb206fa2ac9e9340dccb690` | 保留双评论家与 6 个拉格朗日对偶乘子的对比消融模型 |
| `ablations/rt_ercs_init.pt` | 热启动初始权重 | `96,125` | `0e4e5b067d2283e9ca2af578b0d9e6e40f5b0112f14bc6e46fdbbe05a69e4531` | 未经异步强化学习更新前的初始化检查点 |
| `baselines/*.pt` | 历史演进基线权重 | `131K–198K` | 见 `config.py` | `Phase-3 ERCS`、`RCS-SMDP-RL`、`CS-SMDP-RL`、`AT-LAH-SBG-RL` 配对评测权重 |

注：免训练规则配置 `RT-ERCS-Rule`（`rt_ercs_simple_rule_k4`）无可训练神经网络参数（`0` 参数），仅调用同一冻结几何锚点 `anchors/lah_sbg_sup.pt` 与共享时间片无损认证引擎。

## 2. 模型输入输出接口约定（`ParsimoniousERCSPolicy`）

- **源码位置**：`models/src/final_ercs_policy.py`（完整系统内路径 `utils/system/src/branch_recovery/final_ercs_policy.py`）
- **输入张量**：
  1. `obs44`: `float32 [B, 44]`，自车运动学状态、目标相对位姿、通道喉口宽度与有向遮挡信念图几何统计特征；
  2. `cert14`: `float32 [B, 14]`，当前活跃安全证书剩余步数、`LSRT` 剩余更新裕度、当拍基础滤波后墙钟毫秒余量、风险突增标志及连续未命中计数；
  3. `stage_mask` / `halt_mask`: `bool [B, 4]`，由物理安全跳过条件与边际计算价值门控生成的可行动作掩码。
- **输出字典**：
  - `prop_mu`: `float32 [B, 4, 6]`，互补四模态（直通/外切/慢起跟进/内探）连续轨迹参数；
  - `head_logits`: `float32 [B, 4]`，几何条件化互补模态检验优先级排序对数几率；
  - `halt_logits`: `float32 [B, 4]`，随时停时预算深度 `K ∈ {0, 1, 2, 4}` 选择对数几率；
  - `v_pred`: `float32 [B]`，单评论家异步任务回报减去固定查询/超限代价的价值估计。

## 3. 一键加载与闭环校验命令

```bash
python train/verify_quickstart.py
```
