# Developmental Affordance Curriculum

这个仓库已经从最初的“大而全婴儿认知架构”收缩为一条更适合论文投稿的主线：

**Developmental Affordance Curriculum for Object-Centric Causal Transfer**

核心研究问题：

> 在具身环境中，发展式课程 + 对象中心状态 + 局部可供性记忆，
> 是否能提升样本效率与因果迁移能力？

## 当前主线

当前建议只围绕以下 3 个要素做研究：

1. `Developmental curriculum`
2. `Object-centric state abstraction`
3. `Local affordance memory`

以下模块继续保留在仓库里，但不再作为当前主论文的主入口：

- CFEP / 自由能统一理论
- AMS / CHC
- GSE
- 五层大认知架构
- 五维理解总评估

## 论文结构对应的代码入口

### 主方法

- `infant_ai/research/developmental_affordance_agent.py`
- `infant_ai/research/causal_curriculum.py`

### 实验

- `infant_ai/evaluation/benchmark_comparison.py`
- `infant_ai/evaluation/ablation_study.py`

### 环境

- `infant_ai/environments/grid_world.py`
- `infant_ai/environments/causalworld_adapter.py`

### 示例脚本

- `examples/run_developmental_affordance.py`
- `examples/run_ablations.py`
- `examples/run_multiseed_paper_suite.py`
- `examples/run_affordance_contact_benchmark.py`
- `examples/inspect_causalworld_curriculum.py`
- `examples/run_causalworld_smoke.py`
- `examples/run_mvp.py` 兼容旧入口

### 论文辅助文档

- [PAPER_EXPERIMENT_CHECKLIST.md](PAPER_EXPERIMENT_CHECKLIST.md)
- [MINIMAL_RESEARCH_SCOPE.md](MINIMAL_RESEARCH_SCOPE.md)
- [PAPER_RESULTS_SNAPSHOT.md](PAPER_RESULTS_SNAPSHOT.md)

## 研究假设

我们不再主张“完整婴儿 AGI 架构”，而只验证一个更具体、可发表的假设：

> 如果把因果结构按发展顺序逐步引入，而不是让智能体一开始就面对完整复杂任务，
> 那么对象中心 agent 会更快学会局部可供性，并在分布变化下更稳健迁移。

## GridWorld 因果课程

| Phase | GridWorld Stage | Causal Factors | Chain Depth | Transfer Axis | Episodes |
|---|---:|---|---:|---|---:|
| Visible Goal Tracking | 0 | spatial_tracking | 1 | layout | 10 |
| Occlusion and Persistence | 1 | occlusion_invariance | 1 | occlusion | 10 |
| Tool-Dependent Causal Chain | 2 | tool_dependency, interaction_chain | 2 | tool_dependency | 20 |
| Compositional Barrier Transfer | 5 | tool_dependency, interaction_chain, interventional_shift | 3 | layout_and_intervention | 60 |

## 快速开始

### 安装依赖

```bash
cd infant_ai_framework
pip install -r requirements.txt
```

### 跑论文主线 MVP

```bash
python examples/run_developmental_affordance.py
```

### 跑消融

```bash
python examples/run_ablations.py
```

### 跑 5-seed 汇总结果

```bash
python examples/run_multiseed_paper_suite.py
```

### 跑 5-seed affordance/contact 辅助实验

```bash
python examples/run_affordance_contact_benchmark.py
```

### 查看 CausalWorld 扩展计划

```bash
python examples/inspect_causalworld_curriculum.py
```

### 真跑一次 CausalWorld smoke test

```bash
python -m pip install causal_world
python examples/run_causalworld_smoke.py
```

## CausalWorld 扩展

仓库里已经加入 `CausalWorld` 适配骨架：

- 官方仓库: [rr-learning/CausalWorld](https://github.com/rr-learning/CausalWorld)
- 官方 README 说明它支持：
  - `pip install causal_world`
  - `env.do_intervention(...)`
  - `CurriculumWrapper(...)`
  - `generate_task(task_generator_id='reaching'/'pushing'/'general')`

本仓库的 `causalworld_adapter.py` 当前已经不只是计划骨架，还能在本地真实完成：

1. 固定论文的 phase 设计
2. 统一安装提示
3. `reaching -> pushing` 环境创建、重置、步进与 intervention smoke test

## 论文实验建议

最少完成以下 4 组结果：

1. Full model vs DQN end-to-end
2. No curriculum
3. No object-centric state
4. No affordance memory
5. Affordance/contact auxiliary benchmark

然后再扩展：

6. 多随机种子
7. transfer / intervention robustness
8. CausalWorld `reaching → pushing → general`

详见 [PAPER_EXPERIMENT_CHECKLIST.md](PAPER_EXPERIMENT_CHECKLIST.md)。

## 投稿定位

这个版本更适合投“认知发展系统 / 机器人学习 / 因果迁移”方向，而不是“统一 AGI 理论”方向。

更现实的投稿叙事应当是：

- 一个清晰的方法：Developmental Affordance Curriculum
- 一个清晰的机制：Object-centric local affordance memory
- 一个清晰的结果：Sample-efficient causal transfer

## 兼容说明

原来的大架构文件仍在仓库中保留，作为设计档案和后续扩展储备。  
当前主入口已经切换到论文主线，但旧入口 `examples/run_mvp.py` 仍可继续使用。
