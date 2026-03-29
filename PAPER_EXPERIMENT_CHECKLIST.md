# Paper Experiment Checklist

目标论文题目：

**Developmental Affordance Curriculum for Object-Centric Causal Transfer**

## A. 主结果

1. `GridWorld` 主结果
   - Full model vs DQN end-to-end
   - 指标：平均奖励、成功率、样本效率、transfer score

2. 同架构消融
   - 普通难度课程 (`standard curriculum`)
   - 去掉 curriculum
   - 去掉 object-centric state
   - 去掉 affordance memory

3. 多随机种子
   - 至少 5 个 seeds
   - 汇报均值和标准差

## B. 迁移结果

1. 布局变化
2. 遮挡变化
3. 工具依赖变化
4. 组合长度变化

## C. CausalWorld 扩展

1. `reaching`
2. `pushing`
3. `general`

优先验证：

- 颜色等 appearance interventions
- 质量 / 尺寸等 physical interventions
- 目标分布变化

## D. 图表建议

1. 课程阶段示意图
2. 主结果表
3. 消融表
4. 样本效率曲线
5. transfer / intervention robustness 图

## E. 审稿人最可能问的问题

1. 你的提升是否只是来自规划偏置而不是课程？
2. object-centric state 是否提供了额外特权信息？
3. affordance memory 是否只是把经验表缓存了下来？
4. 在更高保真 benchmark 上是否仍然成立？
5. 你的 curriculum 是否优于普通难度课程而不只是 staged training？
6. affordance memory 的独立贡献是否能在 contact task 上单独成立？

## F. 投稿前最低完成线

- [x] `examples/run_developmental_affordance.py` 可运行
- [x] `examples/run_ablations.py` 可运行
- [x] 5 seeds GridWorld 主结果
- [x] 5 seeds GridWorld 消融
- [x] 5 seeds Stage-4 affordance/contact 辅助实验
- [x] CausalWorld adapter 完成一次真实 reset/step
- [x] README 与仓库入口一致
