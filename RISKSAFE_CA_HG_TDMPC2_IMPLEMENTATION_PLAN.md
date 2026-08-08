# RiskSafe-CA-HG-TD-MPC2 完整实施计划

> 状态：实施计划 v1.0（implementation-ready，后续重大变更需留痕）  
> 项目：交通网—配电网耦合在线协同控制  
> 主线：多场景泛化、突发事件适应和电网安全  
> 次线：PIP-exact / PIP-compressed 信息共享消融  
> 更新日期：2026-08-08

## 0. 执行摘要与关键决策

本项目下一阶段的主方法定为：

**RiskSafe-CA-HG-TD-MPC2**，即 **Risk-Safe Context-Adaptive Heterogeneous-Graph TD-MPC2**。

它不是普通的 SAC 换一个图编码器，而是由以下四个不可互相替代的模块构成：

1. **异构时空图编码器（HGT）**：表达配电网、交通网、充电站以及它们之间的物理耦合和拓扑变化；
2. **上下文自适应潜在世界模型（CA-HG World Model）**：从最近的运行历史推断当前隐含场景，并预测联合系统的后续状态、收益和安全成本；
3. **TD-MPC2 潜空间滚动规划器**：每个决策时刻重新规划连续价格、收费和紧急功率上限，而不是生成一张固定的日内动作表；
4. **风险约束与物理安全层**：CVaR/分位数安全 critic 管理尾部风险，DistFlow/OPF 投影负责执行时的即时物理可行性。

主实验使用集中式全信息图世界模型，属于集中式在线规划，不把它误称为 CTDE。两个领域仍可保留独立动作头和运营接口，但主规划器需要联合图状态。隐私保护不再作为主贡献：PIP-exact 和 PIP-compressed 只改变跨域输入方式，作为信息受限消融。

### 0.1 不可妥协的设计原则

- 电压和支路安全必须建模为独立约束/成本，不能仅放入总 reward 后声称“安全”；
- 价格和道路收费是间接经济信号，不能单独保证突发事件后的即时电网安全；
- 必须新增至少一个直接电网安全动作：每个充电站的充电功率上限；
- 世界模型预测和 CVaR 不能代替潮流安全检查，最终动作必须经过物理投影；
- 当前场景需要真正实现电网事件进入拓扑或容量，不能只在配置中保存一个故障标志；
- 训练集、验证集和测试集必须按事件位置、严重度与组合划分，不能只换随机种子；
- 论文不能只报告 reward 曲线，还必须报告约束违例率、最坏场景、CVaR、恢复时间和安全层干预情况。

## 1. 当前系统基线与已知缺口

### 1.1 当前系统规模

使用 `config/config_smart_d30.yaml` 和 `data/scalability_data` 实例化得到：

| 项目 | 当前规模 |
|---|---:|
| 每日决策步数 | 96 |
| 时间分辨率 | 15 min |
| 配电网节点 | 141 |
| 交通网节点 | 78 |
| 扩展交通边 | 224 |
| 普通道路边 | 160 |
| 充电边 | 32 |
| 充电站 | 32 |
| PDN 观测（开启站级观测） | 165 |
| TN 观测 | 224 |
| 价格动作 | 32 |
| 收费动作 | 8 |
| 当前联合动作 | 40 |

当前单进程 neutral rollout 的实测速度约为 28.7 step/s，即每个 96-step 日约 3.35 s；此结果仅作为数据生成预算的量级参考，实际训练速度还会受到模型更新、日志和并行开销影响。

### 1.2 当前已有的多场景因素

现有环境已经包含：

- 日级总需求扰动和 per-OD 空间扰动；
- EV 个体/类型随机性；
- 日级天气/PV因子；
- 节点级家庭负荷扰动；
- 交通事故发生时间、持续时间和严重程度抖动；
- 道路容量下降与特定 OD 需求突增；
- 动态充电站排队；
- 交通到电网的充电负荷耦合，以及电网低电压到充电服务降额的反向耦合。

这些随机化足以阻止策略只背诵一张固定日内动作表，但还不足以支持“突发电网故障安全”的论文结论。

### 1.3 当前缺口

1. `equipment_failure` 默认关闭；即使打开，当前代码也没有在 `reset()` 或 `step()` 中把采样的故障应用到线路、充电站或发电设备；
2. 当前天气和多数负荷扰动是 episode-level，缺少 episode 内 PV ramp、局部负荷跳变和恢复过程；
3. 当前 PDN action 只有价格，不能对物理注入功率做即时限制；
4. `_apply_pdn_service_cap()` 是低电压后的启发式降额，不是优化意义下的安全投影，也没有同时约束支路容量；
5. 现有 `physics_projection()` 只禁止低电压站继续降价，不能保证下一状态满足电压和支路约束；
6. 当前 reward 内的 voltage/branch penalty 是经济惩罚，不等于 CMDP 约束；
7. 当前平铺观测丢失了“哪条道路—哪个站—哪个母线”的关系结构；
8. 当前 replay buffer 只存平铺数组，不支持图快照、拓扑掩码、事件上下文序列和多维安全成本；
9. 尚未建立按事件位置、事件组合和拓扑划分的 OOD 测试协议。

## 2. 正式问题定义

### 2.1 从 MDP 改为隐上下文 CMDP

系统建模为具有动态隐上下文的约束部分可观测马尔可夫决策过程：

\[
\mathcal M_{\xi_t}
=(\mathcal G_t,\mathcal A,P_{\xi_t},r,\mathbf c,\gamma),
\]

其中：

- \(\mathcal G_t\) 是交通—充电站—配电网异构图状态；
- \(\xi_t\) 是不可直接完全观测且可在 episode 内变化的场景上下文；
- \(\mathcal A\) 是价格、收费和安全控制的联合连续动作；
- \(r_t\) 是 transfer-neutral 社会福利；
- \(\mathbf c_t\) 是与 reward 分离的安全/服务成本向量。

动态上下文可表示需求水平、天气状态、故障类型、故障位置、剩余持续时间、传感器质量等，但主策略不应依赖训练时的真值事件标签。标签只用于监督辅助任务、分组统计和诊断。

### 2.2 优化目标

主目标为：

\[
\max_\pi
\mathbb E_\pi\left[\sum_{t=0}^{T-1}\gamma^t r_t\right].
\]

独立安全成本至少包括：

\[
c_t^V=\sum_i
\left([V_i-V_{\max}]_+ + [V_{\min}-V_i]_+\right),
\]

\[
c_t^S=\sum_{(i,j)}[|S_{ij}|-\bar S_{ij}]_+,
\]

\[
c_t^{ENS}=E_t^{\mathrm{unserved}},
\qquad
c_t^Q=\sum_s q_{s,t}.
\]

电网安全约束采用尾部风险，而不是只限制均值：

\[
\operatorname{CVaR}_{\alpha}
\left(\sum_t c_t^V\right)\le d_V,
\qquad
\operatorname{CVaR}_{\alpha}
\left(\sum_t c_t^S\right)\le d_S.
\]

默认 \(\alpha=0.10\)，表示关注最危险的 10% 场景。排队和未服务可以先作为性能成本报告，是否升级为硬约束由实验决定。

### 2.3 安全声明边界

- **统计安全**：在定义的场景分布与置信区间内，CVaR/违例率满足阈值；
- **逐步物理安全**：经过安全投影后的动作在所使用的 DistFlow 近似中满足约束；
- **AC 可行性**：需要额外用 pandapower AC power flow 在测试集逐步验证；
- 若安全投影不可行或 AC 检查失败，必须记录 infeasible/fallback，不能把失败样本删除；
- 未加入保护继电器、瞬态稳定和秒级频率模型前，不声称电力系统动态稳定或实际电网级安全保证。

## 3. 场景系统重构

> **状态 (2026-08-08): Phase 1 通过评审并正式签收。** 评审驱动的一轮修订已完成：基础配置从确定性的 `config_scalability_d30.yaml` 切换为随机化的 `config_smart_d30.yaml`（demand/renewable/load/EV-population 不确定性全部开启），manifest 重生成至 **900 场景**（train-id 300 / val-id、test-id、四个 OOD 各 100，7 类划分）；`active_events` 标签与决策步对齐（step() 先取 `decision_step` 再自增）；`test-ood-severity` 排除二值型 station_outage；原 `ood-combination` 拆分为强制共时重叠的 `test-ood-combination` 与有序不相交的 `test-ood-sequential`；normal 天按精确计数（train-id 105/300、val 20/100），不再逐日伯努利采样；配置中的固定拥堵事件写入 manifest 的 `background_events` 字段（manifest 完全自包含；语义：None=未提供→回退配置，空 tuple=显式无，生成器恒写显式列表，禁止 `bg or config_events` 假值回退）；`EpisodeScenario` 真不可变（frozen + 容器归一化 + 环境构造边界深拷贝）；T2 改为自 rec_end 起逐步校验 modifier 清空 + 参数快照扩充（branch_q_max、load 倍率、raw 数据数组）；新增 T7 数据集组成断言（10 组：day-factor 多样性、精确划分规模/比例、severity 排除、combination 共时重叠 100/100、sequential 两两不相交 100/100、location 目标 ⊆ 留出池、background 全部显式且与配置一致、事件不越界、day_factors 自描述、background None/空 tuple 语义 JSON 往返保真）。实现：`src/environment/scenario.py`（不可变数据结构 + manifest IO）、`src/environment/event_engine.py`（纯函数事件引擎）、`generate_scenario_manifest.py` + `config/scenario_manifest_d30.yaml`（900 场景 manifest）、七个事件族接入 `traffic_network.py` / `power_grid.py` / `coupled_env.py`。验收：`verify_scenario_system.py` 全部通过 —— 事件前轨迹与无事件基线逐位一致；事件后 modifier 字典自 rec_end 起逐步为空、基础参数数组逐位一致、残差仅限 float32 噪声 + 排队积分器偏移（有界于 2×事件窗口且尾部衰减）；`active_events` 标签与 manifest 在决策步逐位对齐；双环境交错步进与单独运行逐位一致；重放逐位可复现；物理效应逐族验证。N-1 拓扑事件（§3.3 支路退出）与压力对抗场景按计划保留至 Phase 2。

### 3.1 统一事件数据结构

新增 `ScenarioEvent`：

```python
@dataclass(frozen=True)
class ScenarioEvent:
    event_type: str
    start_step: int
    duration: int
    target_type: str
    target_id: int
    severity: float
    recovery: str = "step"
```

新增 `EpisodeScenario`：

```python
@dataclass
class EpisodeScenario:
    scenario_id: str
    seed: int
    day_factors: dict
    events: list[ScenarioEvent]
    split: str
```

所有 episode 先生成不可变的 `EpisodeScenario`，环境根据当前 step 应用事件。这样相同 scenario 可由不同策略公平复现，neutral baseline、RL 和优化基线使用相同外生轨迹。

### 3.2 场景族

| 场景族 | 事件 | 直接改变 |
|---|---|---|
| Normal | OD、EV、PV、负荷随机 | 外生曲线/倍率 |
| Traffic | 道路容量下降 | road edge capacity |
| Traffic | 局部 OD 突增 | OD demand profile |
| Station | 充电站退出/降额 | station service capacity |
| Renewable | PV 突降/爬坡 | nodal renewable injection |
| Grid | 支路热容量降额 | branch limit |
| Grid | 支路退出 | topology mask / island status |
| Grid | 局部负荷跳变 | nodal P/Q load |
| Information | 噪声、延迟、丢包 | observation only |
| Compound | 上述两种或三种组合 | 多域同时改变 |

### 3.3 支路退出的物理处理

当前配电网近似为径向树。直接断开任意支路可能造成下游孤岛，因此实现时必须区分：

1. **支路降额**：首期安全实验优先使用，保持拓扑连通；
2. **可重构 N-1**：只有当数据中加入 normally-open tie line 和开关动作后，才能研究故障后的网络重构；
3. **孤岛事件**：若不重构，则明确计算失供负荷和失供充电服务，不能继续把孤岛节点当作有电；
4. DistFlow 的父子树、下游集合、累计阻抗和灵敏度矩阵必须在拓扑变化后重建；
5. 每个时变拓扑都需要 pandapower 可解性检查。

首篇实验建议使用“线路容量降额 + 充电站故障 + PV突降 + 局部负荷跳变”，随后再加入带联络线的真正 N-1 重构。

### 3.4 训练/验证/测试划分

不能仅通过随机 seed 划分。建议：

- `train-id`：70% 事件目标位置，训练严重度范围，300 天（其中精确 105 天无事件，供世界模型学习基线）；
- `val-id`：相同位置集合，不同 seed，100 天（精确 20 天无事件）；
- `test-id`：相同分布、完全独立 seed，100 天（精确 20 天无事件）；
- `test-ood-severity`：严重度超出训练范围，100 天（二值型 station_outage 不参与此划分——训练与测试严重度相同，非严重度外推维度）；
- `test-ood-location`：保留 20% 支路、站点和 OD 位置，只在测试出现，100 天；
- `test-ood-combination`：2-3 个跨场景族事件的复合冲击，**所有事件共时激活**（构造保证公共交集非空），100 天；
- `test-ood-sequential`：同一日内有序、两两不相交的相继事件（含恢复间隔），100 天；
- `test-ood-topology`：训练未见过的合法拓扑/联络线配置（保留，Phase 2）；
- `stress-adversarial`：由对抗场景搜索器产生的高风险但物理合理场景（保留，Phase 2）。

所有 split 使用显式 scenario manifest（JSONL，900 天），记录事件真值、day factors 与随机种子，保证可审计和复现。normal 天数按精确计数（round(fraction×num_days)）而非逐日伯努利采样，划分构成是数据集定义的一部分。

### 3.5 课程学习

训练场景难度按阶段增加：

1. normal stochastic days；
2. 单一轻度事件；
3. 单一中/重度事件；
4. 多域复合事件；
5. 保持物理边界的 adversarial event search。

课程仅改变数据采样分布，不能在最终测试时向策略泄露阶段或事件标签。

## 4. 动作空间与双模控制

### 4.1 新联合动作

\[
a_t=
\left[
a_t^{price}\in[-1,1]^{32},
a_t^{toll}\in[-1,1]^8,
a_t^{cap}\in[0,1]^{32}
\right].
\]

- `price`：映射到现有 \([-40,40]\) $/MWh offset；
- `toll`：映射到现有 \([0,10]\) $；
- `cap`：32 个站点的最大充电功率/服务功率比例，1 表示不削减，0 表示停止充电。

默认联合动作维数由 40 增至 72。第一阶段可以在固定 `cap=1` 下验证图世界模型，但风险安全主实验必须启用 `cap`。

### 4.2 两时间尺度

首版保持现有 15 min step，假设事件在决策边界被检测，避免把研究问题扩张成电磁暂态控制。动作使用不同平滑约束：

- 价格和收费：15 min 更新，并惩罚过快变化；
- 充电功率 cap：允许当前 step 快速收紧，恢复时限制 ramp rate，防止队列和功率反弹。

扩展版可在每个 15 min 交通步内加入 3 个 5 min 电网安全子步。只有完成该扩展后，才讨论分钟级应急响应。

### 4.3 动作平滑和经济合理性

增加：

\[
C_t^{\Delta a}
=\beta_p\|p_t-p_{t-1}\|_1
+\beta_\tau\|\tau_t-\tau_{t-1}\|_1
+\beta_u\|u_t-u_{t-1}\|_1.
\]

它是运行质量成本，不是安全成本。价格/收费 ramp 上限也可作为动作边界，避免突变价格导致不现实的驾驶者响应。

## 5. 异构图状态设计

### 5.1 节点与边

使用三类节点：

1. `bus`：141 个配电网母线；
2. `road_node`：78 个扩展交通节点；
3. `station`：32 个充电站耦合节点。

使用以下关系：

- `(bus, branch, bus)`；
- `(road_node, regular, road_node)`；
- `(road_node, bypass, road_node)`；
- `(road_node, access, station)` 和反向边；
- `(station, attached_to, bus)` 和反向边。

充电 link 不再只作为普通路边处理：其队列、服务率、价格、功率 cap 和电网节点连接由 station 节点统一承载。

### 5.2 初始特征

`bus` 节点：

- \(V, P_{load}, Q_{load}, P_{gen}, Q_{gen}, P_{RES}\)；
- 是否 slack、是否含 DG/PV/FCS；
- 当前电价/市场价；
- 故障、孤岛和观测有效 mask。

`branch` 边：

- \(r,x,\bar S,P,Q,I\)；
- 当前 loading ratio；
- in-service mask；
- 临时容量因子。

`road_node` 节点：

- 汇入/流出流量、局部需求、节点类型；
- 公共时间编码；
- 观测有效 mask。

`road` 边：

- flow、free-flow time、current travel time、capacity；
- BPR loading ratio；
- toll（仅受控边有效）；
- link type、事故 mask、容量因子。

`station` 节点：

- 到达率、服务率、队列、服务时间；
- EV load、节点电压、price、price offset、cap；
- 站点在线状态、额定插头容量、平均 SOC/能量需求；
- 对应 bus ID 与道路接入关系由图边表达，不作为可记忆的独热 ID 主特征。

### 5.3 归一化

- 所有物理量使用训练集统计或明确的工程基值归一化；
- 电压、loading ratio 等已有自然基值的量优先使用物理归一化；
- mask、节点类型、边类型不参与 RunningNorm；
- train 统计冻结后用于 val/test；
- OOD 测试不更新归一化统计；
- 同一物理通道在 encoder target 和 world-model input 中必须使用同一坐标系。

### 5.4 图实现选择

第一版使用纯 PyTorch 的 relation-specific message passing 和 `index_add_`，避免立即引入 PyG 的二进制依赖。图规模固定且较小，边通过 `edge_index + edge_mask` 表示。接口稳定后再决定是否迁移到 PyTorch Geometric HGTConv。

## 6. 世界模型：CA-HG-TD-MPC2

### 6.1 模块总览

```text
GraphState_t --HGT encoder--> graph latent z_t
history --------------------> context latent c_t
z_t, c_t, action_t ---------> latent dynamics f_theta
                              |-> next latent prediction
                              |-> reward distribution
                              |-> voltage-cost distribution
                              |-> branch-cost distribution
                              |-> queue/unserved prediction
                              |-> Q ensemble / policy prior
```

### 6.2 HGT 编码器

每种节点先使用独立 MLP 投影到统一维度 \(d=128\)。关系特定的注意力层计算：

\[
h_i^{l+1}
=\operatorname{Norm}\left(
h_i^l+sum_{r}\sum_{j\in\mathcal N_r(i)}
\alpha_{ij}^{r}W_{V}^{r}h_j^l
\right).
\]

建议首版参数：

- hidden dimension：128；
- HGT layers：3；
- attention heads：4；
- dropout：0.1；
- node-type pooling：attention pooling；
- global latent：256；
- station latent 和受控 road-edge latent 保留，不只做全局池化，以便逐站/逐路段解码动作。

### 6.3 动态上下文编码器

使用最近 \(K=8\) 步（2小时）的：

- 全局图 latent；
- 上一步动作；
- reward 和安全成本；
- world-model prediction residual；
- 安全层干预量。

首版采用 GRU，hidden dimension 128：

\[
c_t=\mathrm{GRU}_\phi
(x_{t-K:t}).
\]

GRU 比序列 Transformer 更适合当前数据规模。后续只有在明显的长时依赖瓶颈出现时，再替换为 causal Transformer。

辅助任务：

- 预测下一步 residual severity；
- 检测 change point；
- 在训练时预测 event family/location（使用真值标签），但 actor 和规划器不直接读取标签；
- 对同一事件 session 的 latent 加 consistency loss，对事件边界两侧不强制一致。

### 6.4 潜在动力学

\[
\hat z_{t+1}^{(m)}
=f_{\theta_m}(z_t,c_t,e_a(a_t),\mathcal G_t),
\quad m=1,\ldots,M.
\]

使用 \(M=5\) 个 bootstrap dynamics heads 或轻量 ensemble。公共 HGT encoder 可共享，最后两层 dynamics 独立。ensemble 分歧作为 epistemic uncertainty，不把单网络的 aleatoric variance 冒充 OOD 不确定性。

动作编码不使用单一 72维 MLP：

- price/cap 写入对应 station token；
- toll 写入对应受控 road edge token；
- 经一层 action-conditioned graph message passing 后产生 dynamics input。

### 6.5 预测头

至少包括：

- latent consistency head：预测 target encoder 的 \(z_{t+1}\)；
- reward head：预测 transfer-neutral step reward；
- cost heads：\(c^V,c^S,c^{ENS},c^Q\)；
- terminal head：主要用于兼容异常终止，正常日仍为固定 horizon；
- policy prior：输出 price/toll/cap 的 Gaussian 参数；
- Q ensemble：TD-MPC2 terminal value 和 policy improvement。

reward、Q 和长尾 cost 默认使用 symlog + two-hot categorical regression，避免美元 reward、队列和电压成本尺度差异导致单一 MSE 被大数值通道支配。电压/支路的零膨胀成本额外使用 violation classification head。

### 6.6 训练损失

多步序列长度初始取 \(H_{train}=5\)：

\[
\mathcal L_{WM}
=\sum_{k=0}^{H_{train}-1}\rho^k
\left(
\lambda_z\mathcal L_z
+\lambda_r\mathcal L_r
+\sum_j\lambda_{c_j}\mathcal L_{c_j}
+\lambda_Q\mathcal L_Q
\right).
\]

其中 target encoder 使用 EMA 更新并 stop-gradient。初始建议：

- \(\rho=0.5\)；
- `lambda_z=1`；
- `lambda_r=1`；
- `lambda_voltage=lambda_branch=2`；
- `lambda_queue=lambda_unserved=1`；
- gradient clip：20；
- AdamW，初始学习率 `3e-4`；
- batch：128 sequences；
- AMP 只在数值对齐通过后启用。

最终权重不能按主测试集调节，只能使用训练/验证 scenario。

### 6.7 TD-MPC2 规划器

每个决策时刻使用 policy prior 生成候选动作序列，并在 latent space 中 rollout。初始配置：

- planning horizon：从 3 curriculum 到 8（45 min 到 2 h）；
- candidates：512；
- elites：64；
- iterations：6；
- policy-prior trajectories：64；
- previous solution shift 作为 warm start；
- ensemble rollout：至少覆盖全部 5 个 dynamics heads；
- 只执行规划序列的第一个动作，然后重新观测和重规划。

候选评分：

\[
J(a_{t:t+H})=
\mathbb E_m\left[
\sum_{k=0}^{H-1}\gamma^k\hat r_{t+k}^{(m)}
+\gamma^H\hat Q^{(m)}(z_{t+H},a_{t+H})
\right]
-\lambda_V\widehat{\operatorname{CVaR}}_\alpha(C^V)
-\lambda_S\widehat{\operatorname{CVaR}}_\alpha(C^S)
-\lambda_U U.
\]

其中 \(U\) 为 dynamics ensemble 分歧。训练早期 planner 必须限制在数据支持范围，可通过 policy prior、action smoothness 和 uncertainty penalty 控制，避免模型利用误差选择离谱动作。

## 7. 风险 critic 与物理安全层

### 7.1 分布式安全 critic

为电压和支路成本分别训练 quantile critic：

\[
Z_{c_j}(z_t,a_t)=
\{q_{j,1},\ldots,q_{j,N_q}\},
\]

建议 `N_q=32`。CVaR 使用最坏尾部分位数的均值，而不是假设成本服从 Gaussian。该 critic 用于：

- planner 候选排序；
- actor prior 的风险约束更新；
- 评估当前状态是否进入紧急模式。

### 7.2 拉格朗日更新

\[
\lambda_j\leftarrow
\left[
\lambda_j+\eta_\lambda
(\widehat{\operatorname{CVaR}}_\alpha(C_j)-d_j)
\right]_+.
\]

安全阈值使用物理量定义，不通过反复试 reward coefficient 倒推。每个安全成本使用独立 \(\lambda_j\)，并设置上限与更新平滑，防止短暂 batch 噪声造成乘子爆炸。

### 7.3 DistFlow 安全投影

RL/TD-MPC2 给出 candidate \((p,\tau,u)\)。安全层保持价格和收费不变，优先修正直接功率 cap：

\[
u^{safe}
=\arg\min_{u,\epsilon}
\|u-u^{RL}\|_2^2
+\kappa\|\epsilon\|_1
\]

满足线性 DistFlow 约束：

\[
V_{\min}+m_V-\epsilon_V
\le V(u)\le
V_{\max}-m_V+\epsilon_V,
\]

\[
|S_{ij}(u)|\le
\bar S_{ij}-m_S+\epsilon_{ij},
\qquad 0\le u_s\le1.
\]

其中 \(m_V,m_S\) 是给线性化误差预留的安全 margin。projection 使用当前已实现潮流状态和 station-to-bus mapping 构造灵敏度。

如果 household load 本身已经导致问题，只调整 EV cap 可能无可行解。因此：

- 首版允许 slack，记录其大小并触发 fallback；
- fallback 首先设 `cap=0` 并重新计算；
- 若仍不可行，明确标记为 environment-level infeasible；
- 后续加入可控 DG/无功/储能/负荷切除后，才可以扩大安全可控域。

### 7.4 AC 验证

每个最终测试动作同时运行：

1. 训练用 DistFlow；
2. pandapower AC power flow 验证。

报告 DistFlow-safe 但 AC-unsafe 的 mismatch rate，并据此校准安全 margin。训练阶段可以只抽样运行 AC 检查以控制开销；最终测试必须逐步检查。

### 7.5 安全层日志

每步记录：

- candidate action；
- projected action；
- \(\|a^{safe}-a^{RL}\|\)；
- projection solve status/time；
- constraint margin；
- fallback 类型；
- DistFlow 与 AC 的电压/支路结果。

安全层干预率过高说明 RL 没有真正学会安全策略，不能只展示投影后的零违例。

## 8. 信息结构与隐私消融

### 8.1 主方法

主方法使用可信协调器上的全异构图状态，名称中明确写 `Centralized` 或 `Full-information`。它是性能和安全主线。

### 8.2 PIP-exact

- 两域保留本地原始数据接口；
- 可信规划器获得对联合预测足够的精确信息；
- 如果没有真正的 SMPC/加密执行，不能声称对协调器隐藏原始信息；
- 其用途是验证“保持精确信息结构时，模块化接口是否损失性能”。

### 8.3 PIP-compressed

跨域只交换位置保持的物理摘要，而不是全局无身份聚合：

- 每站电压裕度、EV load、queue、cap margin；
- 受控路段及相关走廊的 flow/capacity ratio；
- station-bus / station-road 连接保持公开或作为系统拓扑元数据；
- 低维 context summary。

PIP-compressed 作为数据最小化/通信约束消融，报告通信维度和性能—安全损失，不把压缩本身等同于形式化差分隐私。

## 9. 代码架构与文件级实施清单

### 9.1 新增环境模块

| 文件 | 职责 |
|---|---|
| `src/environment/scenario.py` | `ScenarioEvent`、`EpisodeScenario`、manifest读写与split |
| `src/environment/event_engine.py` | episode内事件应用、恢复和可逆状态管理 |
| `src/environment/graph_state.py` | 从当前 PDN/TN 状态构造异构图张量 |
| `src/environment/grid_safety.py` | DistFlow灵敏度、QP投影、AC验证接口 |
| `src/environment/action_spec.py` | 价格/收费/cap动作切片、缩放、ramp约束 |

### 9.2 修改现有环境

`src/utils/uncertainty.py`：

- 保留连续噪声采样；
- 删除“采样但未应用”的故障假象；
- 将离散突发事件交给 `ScenarioSampler/EventEngine`；
- 支持确定的 scenario manifest replay。

`src/environment/power_grid.py`：

- 暴露完整 bus/branch 物理状态；
- 支持 branch derating、in-service mask、station outage；
- 拓扑变化后重建 DistFlow 结构；
- 接收 station charging cap；
- 为每步返回真实物理 violation amount 与 indicator；
- 添加 AC 验证路径，不用 clipped voltage 做安全判断。

`src/environment/traffic_network.py`：

- 支持事件恢复，不永久修改基础容量；
- 暴露 road node/edge graph features；
- station outage/cap 进入服务率和队列更新；
- 检查每个动作 step 的 demand conservation 和 queue conservation。

`src/environment/coupled_env.py`：

- `step(pdn_action, tn_action, cap_action=None)`；
- 先应用事件，再构造观测，再执行 candidate action；
- 使用 cap 进行 station service，避免事后重复 step 产生状态不一致；
- 输出 `costs={voltage, branch, unserved, queue}`；
- 输出 `scenario_id/event_active/topology_id` 仅供日志，默认不进入 actor；
- 增加 `get_graph_state()`。

### 9.3 新增 RL 模块

| 文件 | 职责 |
|---|---|
| `src/rl/hetero_graph.py` | 图batch、relation message passing、HGT encoder |
| `src/rl/context_encoder.py` | GRU context、change-point辅助头 |
| `src/rl/graph_world_model.py` | ensemble latent dynamics和多任务预测头 |
| `src/rl/distributional_heads.py` | symlog/two-hot、quantile cost critics |
| `src/rl/tdmpc2.py` | agent、EMA target、训练更新、policy prior |
| `src/rl/trajectory_optimizer.py` | TD-MPC2 latent planner |
| `src/rl/graph_replay_buffer.py` | 图快照、序列、拓扑mask、多维cost |
| `src/rl/risk_constraints.py` | CVaR、Lagrange multiplier更新 |
| `src/rl/safety_shield.py` | learner与环境安全投影的统一接口 |

### 9.4 训练与评估入口

| 文件 | 职责 |
|---|---|
| `train_risksafe_hg_tdmpc2.py` | 主训练入口、offline pretrain和online fine-tune |
| `collect_world_model_data.py` | 多策略、多场景数据收集 |
| `eval_risksafe_hg_tdmpc2.py` | ID/OOD/应急安全评估 |
| `generate_scenario_manifest.py` | 固定scenario集合生成 |
| `adversarial_scenario_search.py` | 后期稀有失败场景搜索 |
| `plot_safety_generalization.py` | reward、CVaR、违例、恢复时间和干预率图 |

### 9.5 配置文件

- `config/config_risksafe_hg_tdmpc2.yaml`：主模型与训练配置；
- `config/scenarios/train_id.yaml`；
- `config/scenarios/val_id.yaml`；
- `config/scenarios/test_id.yaml`；
- `config/scenarios/test_ood_severity.yaml`；
- `config/scenarios/test_ood_location.yaml`；
- `config/scenarios/test_ood_combination.yaml`；
- `config/scenarios/test_ood_topology.yaml`。

## 10. Replay 数据契约

单条 transition 不再只存平铺 `obs`：

```python
GraphTransition(
    node_features: dict[str, Tensor],
    edge_features: dict[str, Tensor],
    edge_index: dict[str, LongTensor],
    node_mask: dict[str, BoolTensor],
    edge_mask: dict[str, BoolTensor],
    action_raw: Tensor,
    action_safe: Tensor,
    reward: float,
    costs: Tensor,          # [voltage, branch, unserved, queue]
    next_graph: GraphState,
    done: bool,
    scenario_id: str,
    topology_id: str,
    event_labels: dict,    # train diagnostics only
)
```

序列 sampler 必须：

- 不跨 episode；
- 返回 burn-in + train horizon；
- 正确处理事件边界；
- 为 bootstrap ensemble 生成固定 membership mask；
- 支持按普通/事件/违例 transition 分层采样；
- 保持总体分布权重，不能因过采样事故而在无修正情况下改变目标分布。

## 11. 数据收集与训练流程

### 11.1 初始数据集

数据不能只来自单一 policy。初始 world-model 数据由以下 mixture 组成：

- 25% neutral；
- 20% 物理规则策略；
- 20% 平滑随机策略；
- 20% 已训练 CTDE/centralized SAC checkpoint；
- 15% 事件响应/安全层主动探索策略。

随机策略必须使用时间相关 OU/低通噪声或 piecewise-constant action，不能每15分钟在32个站上完全独立跳变。

### 11.2 数据规模

- smoke：100 episodes，9,600 transitions；
- pilot：1,000 episodes，96,000 transitions；
- full pretrain：约 5,000 episodes，480,000 transitions；
- online fine-tune：100,000–300,000 transitions，依据验证集收敛停止。

按当前 neutral 单进程约3.35 s/day估计，5,000天纯仿真约4.7小时；建议使用4–8个独立环境进程生成数据，并避免多个进程写同一 replay 文件。

### 11.3 三阶段训练

**阶段A：表征与世界模型预训练**

- 只训练图encoder、context、dynamics、reward/cost heads；
- 不运行 actor improvement；
- 通过 held-out sequence 的多步预测误差和 event subgroup 校准判断是否可用。

**阶段B：offline policy/Q/planner训练**

- 使用固定 replay 训练 Q ensemble 和 policy prior；
- planner 受 behavior support 与 uncertainty penalty 限制；
- 在离线验证 scenario 上检查 model exploitation。

**阶段C：online model-based fine-tuning**

- 使用当前 planner 与安全层收集新数据；
- 高 uncertainty/安全干预 transition 提高 replay 优先级；
- world model、Q 和 policy prior交替更新；
- 训练过程中仍不得把最终 test manifest 加入 replay。

### 11.4 训练检查点选择

不能按单一平均 reward 选 checkpoint。验证分数建议：

\[
S_{val}=\overline R
-\beta_1\operatorname{CVaR}_{0.1}(C^V)
-\beta_2\operatorname{CVaR}_{0.1}(C^S)
-\beta_3\text{ACViolationRate}.
\]

先满足安全门槛，再在可行 checkpoint 中按福利排序。最终 test 只运行一次冻结模型。

## 12. 基线与公平比较

### 12.1 必须包含的基线

1. Neutral：零价格 offset、零收费、cap=1；
2. Physics rule：现有电压/队列规则 + 明确的 emergency cap rule；
3. Rolling optimization：可运行时使用 DistFlow-OPF/MPC + 交通响应近似；
4. Flat Centralized SAC；
5. Flat CTDE-SAC；
6. Heterogeneous Graph CTDE-SAC；
7. Recurrent Safe Graph-MASAC；
8. Graph safe TD3 / primal-dual Graph-TD3；
9. HG-TD-MPC2（无 context、无 risk）；
10. 完整 RiskSafe-CA-HG-TD-MPC2；
11. 完整方法的 PIP-compressed 版本。

### 12.2 公平性要求

- 相同 scenario manifests；
- 相同状态物理信息上限，除非该实验明确研究信息结构；
- 相同动作边界和 safety shield；
- 同样的训练 transition 数或同时报告 sample budget；
- 相同最终 AC 验证；
- 至少5个训练seed，关键主结果建议10个；
- test scenario 数量不少于每个 split 100天，稀有事件集根据置信区间增加。

如果某算法使用 safety shield、行为先验、预训练或 curriculum，其他主算法应有对应公平版本，或明确列为模块贡献而不是基础算法差异。

## 13. 消融实验

必须做：

- 去掉图结构：flat encoder；
- HGT 换成 GCN/GAT；
- 去掉 context，只保留当前图状态；
- GRU context 换成 oracle event label（性能上界，不是可部署模型）；
- 去掉 world model，换 model-free Graph-SAC；
- 去掉 CVaR，改为期望约束；
- 去掉 safety shield；
- 只用 shield 不用 risk critic；
- ensemble 1/3/5；
- planning horizon 1/4/8/12；
- 不使用 adversarial hardening；
- price+toll 与 price+toll+cap；
- centralized exact 与 PIP-compressed；
- 训练只含 normal、normal+single event、full compound curriculum。

特别需要展示：完整方法的优势来自哪里，不能只给一个堆叠了所有模块的最终数字。

## 14. 评价指标

### 14.1 经济与交通

- 日社会成本和相对 neutral 的改善；
- controllable travel delay；
- total queue、peak queue；
- unserved charging energy/vehicles；
- price/toll volatility；
- 不同EV类型的服务公平性。

### 14.2 电网安全

- 任意电压越限的 episode rate；
- voltage violation step rate；
- 最低 raw voltage；
- 电压越限幅值积分；
- branch overload episode/step rate；
- 最大 loading ratio；
- AC power-flow failure rate；
- DistFlow-safe / AC-unsafe mismatch rate。

### 14.3 风险与突发事件响应

- reward 的 mean、std、5% quantile；
- cost 的 VaR/CVaR 10%；
- worst-10-day 和 worst-single-day；
- 事件后恢复到安全区间的时间；
- 事件后最大电压跌落和最大支路过载；
- context change-point 检测延迟；
- safety shield intervention rate/magnitude；
- fallback/infeasible rate；
- OOD 相对 ID 的性能下降比例。

### 14.4 模型质量与计算

- 1/4/8-step latent、reward、cost prediction error；
- violation precision/recall 和 cost calibration；
- ensemble uncertainty 与实际误差的相关性；
- planner 单步 wall time，P50/P95/P99；
- QP safety projection P95/P99 time；
- 训练总 transitions、GPU hours、仿真 hours。

## 15. 分阶段实施和验收标准

### Phase 0：冻结现有基线

任务：

- 保存当前 config、训练命令、seed和主要checkpoint元数据；
- 对当前 neutral/CTDE/PIP结果生成不可变 summary；
- 增加现有环境的守恒与确定性测试。

验收：同一 scenario seed + 同一动作得到逐步一致的 reward/状态；不同策略共享相同外生 scenario。

### Phase 1：事件引擎与多场景测试集

任务：实现统一 scenario manifest、事件应用/恢复、PV ramp、load spike、station outage、branch derating和复合事件。

验收：

- 事件开始前轨迹与无事件基线一致；
- 事件结束后基础参数无永久污染；
- 事件目标、时间和严重度与 manifest 一致；
- 两个独立环境不会共享可变事件状态；
- 至少100个manifest可完全复现。

### Phase 2：直接 cap 动作与安全成本

任务：加入32维cap，拆分独立cost，修正耦合step顺序。

验收：

- `cap=0` 时对应站EV功率为0或明确定义的最小安全功率；
- `cap=1` 在无安全投影时与原环境物理结果对齐；
- queue/served/unserved守恒；
- cost 与 raw voltage/branch flow逐步一致；
- reward中是否保留安全经济成本有清晰定义，但安全critic始终读取独立cost。

### Phase 3：DistFlow安全投影与AC验证

任务：实现QP投影、fallback、margin calibration和pandapower验证。

验收：

- 在可行测试集中，投影后的DistFlow violation为0；
- QP失败不静默，fallback有日志；
- AC mismatch低于预设阈值（初始目标 <1%，最终按数据校准）；
- 投影P95耗时满足在线决策预算；
- neutral、规则和所有RL基线共用同一安全层版本。

### Phase 4：异构图状态与HGT

任务：图构建、batch、mask、动作映射和encoder测试。

验收：

- station-bus和station-road映射逐项正确；
- toll动作只写入指定8条道路边；
- 随机重排内部节点索引后，pooling输出与动作映射保持等变/不变性；
- edge mask变化真正影响message passing；
- graph-to-flat重建的关键物理总量与环境一致。

### Phase 5：世界模型预训练

任务：graph replay、EMA target、ensemble dynamics、多任务head和context GRU。

验收：

- held-out ID的1/4/8步误差明显优于 persistence baseline；
- event transition上的violation recall达到预设目标（初始 >90%）；
- OOD uncertainty高于ID并与误差正相关；
- 多步rollout不出现NaN、latent爆炸或成本恒零；
- context消融在事件后预测误差/恢复时间上出现可解释差距。

### Phase 6：TD-MPC2规划器

任务：policy prior、Q ensemble、candidate sampling、warm start和uncertainty penalty。

验收：

- horizon=1时与单步模型评分单元测试一致；
- planner选择的动作在真实环境中优于随机候选的统计比例显著 >50%；
- 不出现利用模型误差的极端动作；
- planner P95 时间低于15分钟决策预算的工程上限，论文中报告实际毫秒数；
- 无risk版本先在normal ID上至少匹配Graph-SAC。

### Phase 7：风险约束与完整训练

任务：quantile cost critic、CVaR planner、Lagrangian、curriculum和online fine-tune。

验收：

- safety critic分位数有校准曲线；
- 完整方法在val集满足预设CVaR/违例门槛；
- 与仅shield版本相比，shield intervention显著下降；
- 与期望约束版本相比，worst-tail安全改善；
- mean welfare没有通过拒绝所有充电或永久cap=0取得虚假安全。

### Phase 8：完整实验、论文图与PIP消融

任务：多seed、多split、全部基线、消融、统计检验和图表。

验收：

- 每个结果可追溯到config、commit、seed和scenario manifest；
- ID、各类OOD和adversarial stress均报告；
- 不挑seed、不挑测试day；
- 同时展示raw动作和投影动作；
- 结论区分“学到的安全”和“安全层兜底”。

## 16. 测试策略

### 16.1 单元测试

- action scale/slice round-trip；
- event start/end/recovery；
- branch mask与拓扑重建；
- station cap与服务率；
- graph mapping；
- symlog/two-hot encode/decode；
- quantile/CVaR计算；
- replay不跨episode；
- planner horizon和discount；
- QP feasibility/fallback。

### 16.2 物理不变量

- 流量与OD分配守恒；
- queue balance守恒；
- station charging vehicles、energy和PDN EV load量纲一致；
- DistFlow nodal balance residual；
- event恢复后基础capacity/branch status恢复；
- reward components之和与total reward一致；
- safety cost使用raw physical values而非clipped display values。

### 16.3 回归测试

- `cap=1`、无新事件时，旧neutral rollout保持在允许误差内；
- 旧CTDE/PIP入口仍能运行；
- 新依赖不破坏CPU推理；
- 固定小型manifest上的结果保存为golden trace。

## 17. 计算资源和工程风险

### 17.1 计算资源

建议起步模型控制在5–15M参数，不直接使用大型Transformer。推荐：

- 1张16–24GB GPU用于world model训练；
- 4–8个CPU环境进程用于数据生成；
- replay分片写入，训练进程只读已完成分片；
- 每次先跑9,600-transition smoke，再提交full run。

### 17.2 主要风险与缓解措施

| 风险 | 后果 | 缓解 |
|---|---|---|
| 世界模型利用误差 | 规划动作仿真内高分、真实环境变差 | ensemble、behavior support、uncertainty penalty、短horizon |
| 图过度复杂 | 训练不稳定且难消融 | 先GCN/GAT parity，再HGT |
| 事件太少 | 模型忽略故障 | stratified replay、curriculum、辅助检测loss |
| 事故过采样 | 日常性能偏移 | importance weighting和独立ID评估 |
| cap恒为0 | “安全”但服务崩溃 | unserved约束、cap使用成本、最低服务验收 |
| QP无可行解 | 无法保证安全 | slack+fallback+记录，扩展DG/VAR动作 |
| DistFlow/AC不一致 | 近似安全但AC越限 | margin校准、逐步AC测试 |
| N-1导致孤岛 | 潮流模型失效 | 首期用derating；后期加入tie-line或显式失供 |
| context泄露真值标签 | 测试结果虚高 | 标签仅辅助训练，不进入部署输入 |
| 模块过多难归因 | 论文贡献不清 | 严格分阶段基线和完整消融 |

## 18. 论文实验叙事

建议论文主问题：

> 在具有多源随机性、episode内突发事件和拓扑变化的交通—配电网耦合系统中，如何通过上下文自适应异构图世界模型，在保持社会福利的同时降低电压与支路安全的尾部风险？

三项主贡献：

1. 构建交通节点—充电站—配电母线异构时空图世界模型，显式表示双向耦合和时变拓扑；
2. 基于动态上下文推断和TD-MPC2滚动规划，实现未显式标注事件下的在线适应；
3. 将分布式CVaR安全critic与DistFlow/AC物理安全层结合，同时评价学习安全、投影干预和OOD尾部风险。

隐私只保留为次要结论：在完整方法上比较 full-information、PIP-exact接口和PIP-compressed，说明信息压缩对福利、风险和恢复速度的影响。

## 19. 最终交付物

1. 可复现的scenario manifest与生成器；
2. 支持突发电网/交通/站点事件的耦合环境；
3. 直接cap安全动作、独立cost和DistFlow/AC安全层；
4. 异构图状态API与测试；
5. CA-HG world model和TD-MPC2规划器；
6. risk critic、CVaR规划与Lagrangian；
7. 完整训练/评估入口；
8. 多seed ID/OOD/adversarial实验；
9. reward、安全、风险、恢复时间和干预率论文图；
10. 主方法、基线、消融和PIP次线的完整实验报告。

## 20. 推荐实施顺序

严格按下列顺序推进：

```text
冻结基线
  -> 场景事件引擎
  -> cap动作与独立安全成本
  -> DistFlow投影 + AC验证
  -> 异构图状态
  -> 图世界模型预训练
  -> TD-MPC2规划器
  -> 动态context
  -> CVaR风险约束
  -> curriculum / adversarial hardening
  -> 全基线与消融
  -> PIP-compressed次线
```

不能先写完整TD-MPC2再补物理场景：如果事件、动作和安全成本定义不可靠，世界模型只会更高效地拟合一个错误任务。

## 21. 参考方法

- TD-MPC2: Scalable, Robust World Models for Continuous Control, ICLR 2024: <https://arxiv.org/abs/2310.16828>
- SafeDreamer: Safe Reinforcement Learning with World Models, ICLR 2024: <https://arxiv.org/abs/2307.07176>
- DynaMITE-RL: A Dynamic Model for Improved Temporal Meta-Reinforcement Learning, NeurIPS 2024: <https://proceedings.neurips.cc/paper_files/paper/2024/hash/ffbfff81fb78e4bb558273b91e12e318-Abstract-Conference.html>
- Multi-Agent Graph-Attention DRL for Post-Contingency Grid Emergency Voltage Control, IEEE TNNLS 2024: <https://doi.org/10.1109/TNNLS.2023.3341334>
- Graph-Based Safe RL for Dynamic OPF with Time-Varying Network Topologies, JMPSE 2026 / online 2025: <https://doi.org/10.35833/MPCE.2024.001198>
- Safety-Aware RL for EV Charging Station Management: <https://arxiv.org/abs/2403.13236>
- Multi-Agent Heterogeneous Graph RL for EV Routing and Charging in Coupled Networks: <https://doi.org/10.1016/j.apenergy.2025.126958>

---

本计划是后续实现和论文实验的约束文档。若实现中更换世界模型、动作定义、安全边界或测试划分，必须先更新本文件，并在实验元数据中记录设计版本。
