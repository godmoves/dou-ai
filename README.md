# dou-ai

斗地主（Dou Dizhu）AI 项目：包含 **训练（分布式强化学习）**、**离线评测**、**本地试玩调试脚本** 与 **线上推理服务（Flask/Gunicorn + Prometheus）**。

> 代码以 `src/` 为主目录：环境在 `src/envs/`，agent/网络在 `src/ai/` 与 `src/evaluations/`，训练入口在 `src/train.py`，线上服务在 `src/server/run.py`。

## 功能概览

- **对局环境与规则实现**：发牌、信息集（InfoSet）、合法动作生成、牌型识别、对局推进等。
- **Agent（策略）**：提供本地模型 agent、不同“难度/等级”agent、随机/基线 agent 等封装，便于评测与线上部署。
- **训练（Flow 分布式管线）**：Actor 采样、ReplayBuffer 存储、Learner 学习、Predictor 推理服务的典型 RL 训练流水线。
- **评测**：对固定离线对局数据进行多进程模拟评估，输出胜率/得分等指标。
- **线上服务**：提供预测/发牌/结果回传等接口，并暴露 Prometheus 指标。

## 目录结构（摘选）

- `src/envs/`：斗地主环境与规则
  - `game.py` / `env.py`：对局推进、信息集
  - `move_generator.py` / `move_detector.py`：动作生成与牌型识别
- `src/ai/`：特征、网络、奖励等
- `src/main/`：Flow 训练所需的 env/model 封装（`flow_env.py`, `flow_model.py`）
- `src/evaluations/`：评测与 agent 封装（`evaluate.py`, `local_agent.py` 等）
- `src/server/`：线上推理服务（Flask 应用、Gunicorn 配置等）
- `src/tools/`：本地试玩/导出 ONNX/回放检查等工具脚本
- `config/online.toml`：线上配置
- `models/`：示例模型/权重（例如 `doudizhu_adp.npz`）
- `doudizhu_ai.onnx`：示例 ONNX 模型

## 环境依赖

Python 依赖见 `requirements.txt`，主要包括：

- `rlcard`
- `Flask`, `gunicorn`, `flask-cors`
- `prometheus-client`
- `toml/pytoml`

## AI 设计架构（概览）

本项目的 AI 设计可以拆成 **环境层（规则/信息集）→ 表征层（特征）→ 策略/价值网络 → 动作选择 → 训练/评测/部署** 的一条链路。

### 1) 环境层：状态、动作与回合推进

- **对局推进与信息集**：
  - `src/envs/game.py` / `src/envs/env.py`：管理对局流程、轮转、终局判定等。
  - `InfoSet`（在 `src/envs/game.py` 附近）：对“当前玩家可见信息”的结构化描述（手牌、历史动作、剩余牌数、地主身份与阶段等）。
- **动作空间**：
  - `src/envs/move_generator.py`：从手牌生成可出的组合。
  - `src/envs/move_detector.py`：对一个动作（出牌）做牌型识别、rank 计算等。
  - `GameEnv.get_legal_card_play_actions_static(...)`：给定手牌与上家动作时的合法动作集合。

> 设计要点：环境层负责“斗地主规则正确性”和“生成合法动作”，AI 不需要自己学规则。

### 2) 表征层：从 InfoSet 到模型输入（详细）

表征实现见 `src/ai/features.py` 的 `obs2input(obs, cache)`：将 `envs/sim_env.py` 的 `Observation`（核心是 `obs.infoset` + `obs.sim_obs`）转换为模型输入字典：

- `cards`: **按“牌面维度”展开的稠密特征矩阵**（每一种牌一个 feature row）
- `players`: **按“相对玩家（我/上家/下家）”展开的玩家侧特征矩阵**
- `common`: **局面级（global）特征**
- `bid_mask` / `play_mask`: **合法动作 mask**（用于将非法动作置 0）

#### 2.1 `cards`：逐牌特征（card-wise features）

- **形状**：`[N_CARD, D_CARD] = [15, 57]`
  - `N_CARD=15` 对应 `CARD_LIST = sorted(EnvCard2RealCard.keys())` 的 15 种牌面（3~A、2、小王、大王）
  - `D_CARD=57` 来自 `FEATURE_CONFIG[const.cards]`
- **类型**：float32（由 `deep_numpy(..., dtype=np.float32)` 转换）

每一行对应某个 `card`，实际由以下字段拼接（按代码顺序）：

| 特征名（README 约定） | 含义 | 类型 | 尺寸 |
|---|---|---:|---:|
| `card_id_1h` | 当前行对应的牌面 one-hot（在 `CARD_LIST` 中的位置） | one-hot | 15 |
| `hand_count_1h` | 我手牌里该牌面张数（计数 0~4） | one-hot | 5 |
| `selected_count_1h` | `obs.sim_obs.selected` 中该牌面张数（用于交互/选择中的牌） | one-hot | 5 |
| `my_played_count_1h` | 我已出过的该牌面张数（played history） | one-hot | 5 |
| `up_played_count_1h` | 上家已出过的该牌面张数 | one-hot | 5 |
| `down_played_count_1h` | 下家已出过的该牌面张数 | one-hot | 5 |
| `up_last_move_count_1h` | 上家“上一手牌（last move）”里该牌面张数 | one-hot | 5 |
| `down_last_move_count_1h` | 下家“上一手牌（last move）”里该牌面张数 | one-hot | 5 |
| `in_solo_chain` | 该牌面是否出现在我当前可出的顺子集合（长度≥5 的单顺） | bool/0-1 | 1 |
| `in_pair_chain` | 该牌面是否出现在我当前可出的连对集合（长度≥3 的连对） | bool/0-1 | 1 |
| `in_trio_chain` | 该牌面是否出现在我当前可出的飞机集合（长度≥2 的三顺） | bool/0-1 | 1 |
| `landlord3_left_count_1h` | 三张底牌里该牌面剩余张数（0~3），来自 `three_landlord_cards` 计数 | one-hot | 4 |

> 备注：代码中还预留了 `TODO: three_landlord_card, color` 等扩展方向；目前 `cards` 里并未编码花色。

#### 2.2 `players`：玩家侧特征（player-wise features）

- **形状**：`[3, 49]`
  - 3 行对应 `(agent, agent_up, agent_down)`（我、上家、下家）
  - 49 维来自 `FEATURE_CONFIG[const.players]`
- **类型**：float32

每一行对应一个“相对位置玩家”，字段拼接如下：

| 特征名（README 约定） | 含义 | 类型 | 尺寸 |
|---|---|---:|---:|
| `rel_pos_1h` | 相对位置 one-hot：0=我，1=上家，2=下家 | one-hot | 3 |
| `abs_pos_1h` | 绝对身份/位置 one-hot：竞叫阶段用 `first/second/third`，出牌阶段用 `landlord/landlord_down/landlord_up`（并入一个全集编码） | one-hot | 6 |
| `num_cards_left_1h` | 该玩家剩余手牌数（1~20） | one-hot | 20 |
| `last_move_type_1h` | 该玩家上一手牌的牌型（`get_move_type(last_move)["type"]`，范围 0~14） | one-hot | 15 |
| `last_bid_score_1h` | 该玩家最近一次叫分（-1 表示未叫） | one-hot | 5 |

#### 2.3 `common`：局面级特征（global/common features）

- **形状**：`[1, 8]`（实现里是一行）
- **类型**：float32

字段如下：

| 特征名（README 约定） | 含义 | 类型 | 尺寸 |
|---|---|---:|---:|
| `boss` | 是否我方拥有出牌权（上两手都 pass 或刚开局） | bool/0-1 | 1 |
| `has_rocket` | 我手里是否有王炸（大小王齐） | bool/0-1 | 1 |
| `bomb_cnt` | 我手里炸弹数量（由 move generator 枚举得到；当前为数值特征） | scalar | 1 |
| `max_bid_score_1h` | 当前对局历史最高叫分（无叫分则 -1） | one-hot | 5 |

#### 2.4 动作 mask：`bid_mask` / `play_mask`

mask 用于“只允许网络在合法动作上分配概率/输出”。这部分在 `features.py` 的末尾生成：

- `bid_mask`：
  - **形状**：`[len(BID_ACTION_CONFIG[...])]`（由 `ai/actions.py` 定义）
  - **含义**：叫分阶段，`obs.sim_obs.legal_actions` 中存在的叫分动作置 1
- `play_mask`：
  - **形状**：`[len(PLAY_ACTION_CONFIG[num]), len(PLAY_ACTION_CONFIG[card])]`
  - **含义**：出牌阶段，合法动作是 `(num, card)` 二元组；对应格子置 1

> 注意：mask 的精确维度取决于 `src/ai/actions.py` 中的 `BID_ACTION_CONFIG` / `PLAY_ACTION_CONFIG` 定义。

### 3) 模型层：策略/价值网络（`src/ai/network.py` 结构说明）

核心网络类为 `Network`，整体可以概括为：

**(多分支特征编码器) → (token 序列拼接 + Transformer Encoder) → (CLS 汇聚) → (Value Head + Action Heads)**

#### 3.1 关键超参与张量形状

- 隐层宽度：`F = 256`
- 输入特征来自 `FEATURE_CONFIG`（见 `src/ai/features.py`）：
  - `cards`: `[B, 15, 57]`
  - `players`: `[B, 3, 49]`
  - `common`: `[B, 1, 8]`
- 每个分支先经 encoder 映射到 `F` 维：
  - `cards_enc`: `[B, 15, 256]`
  - `players_enc`: `[B, 3, 256]`
  - `common_enc`: `[B, 1, 256]`

随后拼成 token 序列（按 dim=1 拼接）并加上一个可学习的 `cls_token`：

- token 序列长度 `S = 1 + 15 + 3 + 1 = 20`
- `feature_seq`: `[B, S, F] = [B, 20, 256]`

#### 3.2 分支 Encoder（输入对齐到同一 embedding 空间）

每个输入分支的 encoder 由 `build_encoder(input_size, F)` 构造：

- `Linear(input_size → F) + ReLU + Linear(F → F) + ReLU`

对应代码：`self.encoders = ModuleDict({feature_name: build_encoder(...)})`。

#### 3.3 Transformer 主干（token mixing）

使用 PyTorch `TransformerEncoder`：

- 单层结构：`TransformerEncoderLayer(d_model=256, nhead=4, dim_feedforward=256, dropout=0, batch_first=True)`
- 层数：`num_layers=3`

forward 时：

1. `feature_seq = cat(cards_enc, players_enc, common_enc)`
2. `feature_seq = cat(cls_token, feature_seq)`
3. `feature_seq = transformer(feature_seq)` → `[B, 20, 256]`
4. 取 `CLS` token 作为全局表征：`feature = feature_seq[:, 0]` → `[B, 256]`

#### 3.4 Value Head（局面打分）

`value_head` 为两层残差 MLP + 线性输出：

- `Residual(Linear(F,F)+ReLU) × 2 → Linear(F,1) → Flatten`
- 输出：`value: [B]`

#### 3.5 Action Heads：叫分（bid） + 出牌（play，自回归）

**叫分 head（bid）**

- `bid_action_head`: 残差 MLP ×2 → Linear(F, |BID_ACTION_CONFIG[bid]|)
- logits 做合法性 mask：
  - `bid_logits = bid_logits - (1 - bid_mask) * 1e12`
- 采样与推理：
  - 训练/采样：`Categorical(logits).sample()`
  - 推理 greedy：`argmax=True` 时取 `argmax`
  - 也支持“teacher forcing”：传入 `outputs_b` 直接指定动作

**出牌 head（play）为“多头 + 自回归”的结构**

`PLAY_ACTION_CONFIG` 定义了多个 action 维度（例如 `num`、`card` 等），网络对每个维度都有一套 head：

- `play_action_heads[action_name]`: 残差 MLP ×2 → Linear(F, |options|)
- `play_action_embeddings[action_name]`: `Embedding(|options|, F)`

自回归流程（重要）：

1. 基于当前 `feature` 预测某个 action 维度的 logits
2. 用 `obs[play_mask]` 生成该维度可选动作的 mask，并进行 `-1e12` 屏蔽非法项
3. 采样 / argmax 得到该维度动作 `action`
4. 用 embedding 把动作“写回”到隐藏状态：
   - `feature = feature + Embedding(action)`
5. 用选中的动作索引去收缩下一步的 `mask`：
   - `mask = mask[range(B), action]`

这种设计相当于把一个“组合动作”（如 `(num, card)`）拆成多步决策，并通过 embedding 让后续 head 感知前面已选的部分，从而实现条件化决策。

### 4) 决策层：合法动作约束与动作选择

- 动作选择一般遵循：
  1. 环境生成 `legal_actions`
  2. 网络对候选动作打分（policy/value）
  3. 对非法动作做 mask（或只对候选集合打分）
  4. 选择 argmax / 采样（训练时）

相关实现通常分散在 agent 封装中：
- `src/evaluations/local_agent.py`、`src/evaluations/local_level_agent.py`、`src/evaluations/local_mask_agent.py`

### 5) 训练架构：Actor/Learner/Predictor + Replay

训练入口：`src/train.py`，整体是典型的分布式 RL 结构：

- **Actor**：运行 `main/flow_env.py` 包装的环境并产生 samples
- **ReplayBuffer**：存储交互数据并支持采样（可配 data reuse）
- **Learner**：运行 `main/flow_model.py` 中的模型更新逻辑并定期保存 checkpoint
- **Predictor**：为 Actor 提供批量推理服务（可 prefetch 到 GPU）

### 6) 部署形态：本地推理 / 线上服务

- **本地推理/脚本**：`src/tools/play_doudizhu.py`
- **线上服务**：`src/server/run.py`
  - 启动时按 `config/online.toml` 加载不同模型/难度级别 agent
  - 提供健康检查 `/health` 与监控 `/metrics`

## 配置与环境变量

环境变量配置表:

```
飞书 hook:
DOU_FEISHU_HOOK=

是否向飞书发送错误请求:
DOU_SEND_FEISHU_EXCEPTION=0
```

线上配置通常在 `config/online.toml` 中维护（模型路径、服务参数等）。