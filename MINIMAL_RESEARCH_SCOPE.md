# Minimal Research Scope

这个仓库现在保留两条线：

1. `legacy / archive`
   原来的五层认知架构、CFEP、AMS、GSE 等文件继续保留，作为设计档案和后续扩展储备。
2. `active / executable`
   当前可运行、可验证的研究主线收缩为：
   - `DevelopmentalGridWorld`
   - `MinimalDevelopmentalAgent`
   - `DevelopmentalBenchmark`

## 当前只验证什么

当前 MVP 只验证一个小而清晰的命题：

> 在小型具身环境里，发展式课程 + 对象中心状态 + 轻量可供性记忆，
> 是否能比端到端 baseline 更快学会任务结构。

## 当前暂时不验证什么

以下内容暂时不作为主实验路径：

- 统一理论 CFEP 的真实性能收益
- 情感调制 AMS
- 认知稳态 CHC
- 符号涌现 GSE
- 五维理解评估的完整可信版本
- 3D 物理世界

这些模块可以继续存在，但不应挡住最小实验路径。

## 推荐研究顺序

1. 先把 `stage 0-2` 跑稳
2. 只保留一条 development vs end-to-end 对比链
3. 做 2-3 个消融：
   - 去掉课程
   - 去掉对象中心状态
   - 去掉可供性记忆
4. 等最小结果稳定后，再考虑把更大的理论模块接回来

## 成功标准

最小研究版至少应满足：

- `python examples/run_mvp.py` 可以直接运行
- development agent 能在 stage 0-2 完成基础任务
- benchmark 可以输出稳定、可重复的对比报告
- README 入口与实际可运行代码一致
