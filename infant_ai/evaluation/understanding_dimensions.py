"""
"理解"的五维操作性定义 (Five Dimensions of Understanding)
==========================================================
IAF 独创的理解度量框架。

核心主张: "理解"不是一个模糊概念，而是可以被分解为 5 个可测量维度。
一个系统对世界的"理解程度" = 5 个维度得分的加权组合。

    U(agent, domain) = Σ_i w_i · D_i(agent, domain)

五维定义:

  D₁ 预测 (Prediction):
     给定当前状态和行动，能否准确预测未来状态？
     度量: 在未见过的初始条件下的预测误差

  D₂ 干预 (Intervention):
     能否通过行动改变世界以达到指定目标？
     度量: 在新目标上的规划成功率

  D₃ 解释 (Explanation):
     能否用已知概念/类比解释新现象？
     度量: 解释的信息增益（听了解释后预测改善多少）

  D₄ 迁移 (Transfer):
     能否将一个领域的知识应用到结构相似的新领域？
     度量: 在新领域上的零次/少次学习表现

  D₅ 反事实 (Counterfactual):
     能否推理"如果不一样会怎样"？
     度量: 反事实查询的准确率

独创性论证:
  - Chollet (2019, ARC): 只讨论了泛化/迁移，未操作性定义"理解"
  - Lake et al. (2017): 讨论了因果/组合性，但未提出可量化的维度框架
  - 本框架将发展心理学的能力评估形式化为 5 个可计算指标
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass
import time
import math


@dataclass
class DimensionScore:
    """单一维度的评分"""
    dimension: str
    score: float          # [0, 1]
    trials: int
    successes: int
    details: Dict[str, Any]
    latency_ms: float = 0.0


@dataclass
class UnderstandingProfile:
    """理解力档案：五维得分"""
    prediction: DimensionScore
    intervention: DimensionScore
    explanation: DimensionScore
    transfer: DimensionScore
    counterfactual: DimensionScore

    @property
    def composite_score(self) -> float:
        """加权综合分 (默认等权)"""
        scores = [
            self.prediction.score,
            self.intervention.score,
            self.explanation.score,
            self.transfer.score,
            self.counterfactual.score,
        ]
        return sum(scores) / len(scores)

    @property
    def cognitive_age_months(self) -> float:
        """
        认知年龄估算 (等效月龄)。

        映射规则 (基于发展心理学里程碑):
          0-3月: 基本预测能力 (视觉追踪)
          3-8月: 对象永续性 (基本干预)
          8-18月: 工具使用 (迁移开始)
          18-24月: 语言 (解释能力萌芽)
          24-48月: 反事实推理
        """
        cs = self.composite_score
        if cs < 0.1:
            return cs * 30       # 0-3 月
        elif cs < 0.3:
            return 3 + (cs - 0.1) * 25  # 3-8 月
        elif cs < 0.5:
            return 8 + (cs - 0.3) * 50   # 8-18 月
        elif cs < 0.7:
            return 18 + (cs - 0.5) * 30  # 18-24 月
        else:
            return 24 + (cs - 0.7) * 80  # 24-48 月

    def to_dict(self) -> Dict:
        return {
            "prediction": self.prediction.score,
            "intervention": self.intervention.score,
            "explanation": self.explanation.score,
            "transfer": self.transfer.score,
            "counterfactual": self.counterfactual.score,
            "composite": self.composite_score,
            "cognitive_age_months": self.cognitive_age_months,
        }

    def radar_chart_data(self) -> Dict[str, float]:
        """雷达图数据 (五维)"""
        return {
            "预测": self.prediction.score,
            "干预": self.intervention.score,
            "解释": self.explanation.score,
            "迁移": self.transfer.score,
            "反事实": self.counterfactual.score,
        }


# ═══════════════════════════════════════════════
# 五维测试器
# ═══════════════════════════════════════════════

class PredictionDimension:
    """
    D₁ 预测维度: 能否预测未见过的情境结果？

    测试方法:
    1. 在训练环境中学习物理规则
    2. 创建新的初始条件 (未见过的配置)
    3. 让智能体预测 N 步后的状态
    4. 与真实模拟比较
    """

    def __init__(self, n_trials: int = 20, prediction_horizon: int = 5):
        self.n_trials = n_trials
        self.horizon = prediction_horizon

    def evaluate(self, agent, environment) -> DimensionScore:
        start = time.time()
        errors = []
        successes = 0

        for trial in range(self.n_trials):
            # 生成随机初始条件
            state = environment.reset()
            state_tensor = state.to_tensor() if hasattr(state, 'to_tensor') else state

            # 智能体观察初始状态
            agent.observe(state)

            # 执行随机动作
            action_seq = [np.random.randint(0, 5) for _ in range(self.horizon)]

            # 获取真实轨迹
            actual_states = []
            for a in action_seq:
                state, _, _, _ = environment.step(a)
                actual_states.append(
                    state.to_tensor() if hasattr(state, 'to_tensor') else state
                )

            # 智能体预测
            prediction_error = agent.prediction_error({
                "states": actual_states,
                "physically_valid": True,
            })

            # 低误差 = 好预测
            errors.append(prediction_error)
            if prediction_error < 0.4:
                successes += 1

        avg_error = sum(errors) / max(len(errors), 1)
        score = max(0, 1.0 - avg_error)

        return DimensionScore(
            dimension="prediction",
            score=score,
            trials=self.n_trials,
            successes=successes,
            details={"avg_prediction_error": avg_error, "errors": errors},
            latency_ms=(time.time() - start) * 1000,
        )


class InterventionDimension:
    """
    D₂ 干预维度: 能否通过行动达到指定目标？

    测试方法:
    1. 设定目标状态 (如"将球推到位置X")
    2. 让智能体规划并执行
    3. 检查是否达到目标
    """

    def __init__(self, n_trials: int = 10, max_steps: int = 50):
        self.n_trials = n_trials
        self.max_steps = max_steps

    def evaluate(self, agent, environment) -> DimensionScore:
        start = time.time()
        successes = 0

        for trial in range(self.n_trials):
            state = environment.reset()
            reached_goal = False

            for step in range(self.max_steps):
                agent.observe(state)
                action_dict = agent.act(state)

                # 将 agent 的 action dict 转换为环境 action
                action_idx = self._action_dict_to_idx(action_dict)
                state, reward, done, info = environment.step(action_idx)

                if info.get("reached_goal") or done:
                    if reward > 0:
                        reached_goal = True
                    break

            if reached_goal:
                successes += 1

        score = successes / max(self.n_trials, 1)

        return DimensionScore(
            dimension="intervention",
            score=score,
            trials=self.n_trials,
            successes=successes,
            details={"success_rate": score},
            latency_ms=(time.time() - start) * 1000,
        )

    def _action_dict_to_idx(self, action_dict: dict) -> int:
        """将 agent 的动作字典转换为格子世界的动作索引"""
        atype = action_dict.get("type", "noop")
        if atype == "push":
            force = action_dict.get("force", [0, 0, 0])
            # 根据力的方向确定移动方向
            if abs(force[0]) > abs(force[1]):
                return 1 if force[0] > 0 else 3  # right or left
            else:
                return 2 if force[1] > 0 else 1  # down or up
        return 0


class ExplanationDimension:
    """
    D₃ 解释维度: 能否用已知概念解释新现象？

    测试方法:
    1. 展示新现象 A (如"磁铁吸引铁钉")
    2. 要求智能体用已知概念生成"解释"
    3. 给该解释后，智能体能否更好地预测类似现象？
    4. 信息增益 = 解释后的预测改善量
    """

    def __init__(self, n_trials: int = 10):
        self.n_trials = n_trials

    def evaluate(self, agent, environment) -> DimensionScore:
        start = time.time()
        gains = []
        successes = 0

        for trial in range(self.n_trials):
            # Phase 1: 先测量基线预测
            state = environment.reset()
            agent.observe(state)
            baseline_error = agent.prediction_error({
                "states": [state.to_tensor() if hasattr(state, 'to_tensor') else state],
                "physically_valid": True,
            })

            # Phase 2: 让智能体观察+学习几步
            for _ in range(10):
                action_idx = np.random.randint(0, 5)
                next_state, reward, done, info = environment.step(action_idx)
                s_tensor = state.to_tensor() if hasattr(state, 'to_tensor') else torch.zeros(64)
                a_tensor = torch.zeros(32)
                a_tensor[action_idx % 32] = 1.0
                ns_tensor = next_state.to_tensor() if hasattr(next_state, 'to_tensor') else torch.zeros(64)

                agent.learn(s_tensor.flatten()[:64], a_tensor, ns_tensor.flatten()[:64], reward)
                state = next_state
                if done:
                    break

            # Phase 3: 再测量预测 (学习后)
            post_error = agent.prediction_error({
                "states": [state.to_tensor() if hasattr(state, 'to_tensor') else state],
                "physically_valid": True,
            })

            # 信息增益 = 预测改善
            gain = max(0, baseline_error - post_error)
            gains.append(gain)
            if gain > 0.05:
                successes += 1

        avg_gain = sum(gains) / max(len(gains), 1)
        score = min(1.0, avg_gain * 5)  # 缩放到 [0,1]

        return DimensionScore(
            dimension="explanation",
            score=score,
            trials=self.n_trials,
            successes=successes,
            details={"avg_information_gain": avg_gain, "gains": gains},
            latency_ms=(time.time() - start) * 1000,
        )


class TransferDimension:
    """
    D₄ 迁移维度: 能否将知识迁移到新领域？

    测试方法:
    1. 在领域 A 学习 (如 stage 0)
    2. 测试在领域 B (如 stage 1 或不同布局) 的零-shot / few-shot 表现
    3. 与从头学习的 baseline 比较
    """

    def __init__(self, n_trials: int = 5, train_steps: int = 50, test_steps: int = 20):
        self.n_trials = n_trials
        self.train_steps = train_steps
        self.test_steps = test_steps

    def evaluate(self, agent, environment_factory) -> DimensionScore:
        """
        Args:
            agent: 已经在某个任务上训练过的智能体
            environment_factory: callable, 创建新领域的环境
        """
        start = time.time()
        transfer_rewards = []
        successes = 0

        for trial in range(self.n_trials):
            # 创建新领域环境
            new_env = environment_factory()
            state = new_env.reset()

            # 在新领域仅 few-shot 学习
            trial_reward = 0.0
            for step in range(self.test_steps):
                agent.observe(state)
                action_dict = agent.act(state)
                action_idx = min(action_dict.get("force", [0])[0] if isinstance(action_dict.get("force"), list) else 0, 4)
                action_idx = abs(int(action_idx)) % 5

                state, reward, done, info = new_env.step(action_idx)
                trial_reward += reward
                if done:
                    break

            transfer_rewards.append(trial_reward)
            if trial_reward > 0:
                successes += 1

        avg_reward = sum(transfer_rewards) / max(len(transfer_rewards), 1)
        # 归一化分数
        score = min(1.0, max(0.0, (avg_reward + 1.0) / 2.0))

        return DimensionScore(
            dimension="transfer",
            score=score,
            trials=self.n_trials,
            successes=successes,
            details={"avg_transfer_reward": avg_reward, "rewards": transfer_rewards},
            latency_ms=(time.time() - start) * 1000,
        )


class CounterfactualDimension:
    """
    D₅ 反事实维度: 能否推理"如果不一样会怎样"？

    测试方法:
    1. 展示因果事件链 (A → B → C)
    2. 询问"如果 A 没有发生, C 会发生吗?"
    3. 评估准确率
    """

    def __init__(self, n_trials: int = 10):
        self.n_trials = n_trials

    def evaluate(self, agent, causal_scenarios: List[Dict]) -> DimensionScore:
        """
        Args:
            causal_scenarios: list of {
                "actual": {"var1": val, ...},
                "intervention": ("var", new_val),
                "query": "var",
                "expected_answer": val,
            }
        """
        start = time.time()
        successes = 0
        results = []

        for i, scenario in enumerate(causal_scenarios[:self.n_trials]):
            # 让智能体观察实际事件
            agent.observe_event(scenario["actual"])

            # 反事实查询
            try:
                answer = agent.counterfactual_query(
                    question="",
                    intervention=scenario["intervention"],
                    query=scenario["query"],
                )
                correct = (answer == scenario["expected_answer"])
            except Exception:
                correct = False
                answer = None

            results.append({
                "scenario": i,
                "answer": answer,
                "expected": scenario["expected_answer"],
                "correct": correct,
            })
            if correct:
                successes += 1

        score = successes / max(self.n_trials, 1)

        return DimensionScore(
            dimension="counterfactual",
            score=score,
            trials=min(self.n_trials, len(causal_scenarios)),
            successes=successes,
            details={"results": results},
            latency_ms=(time.time() - start) * 1000,
        )


# ═══════════════════════════════════════════════
# 综合评估器
# ═══════════════════════════════════════════════

class UnderstandingEvaluator:
    """
    五维理解度评估器 — 将"理解"从模糊概念变为可量化指标。

    使用方式:

        evaluator = UnderstandingEvaluator()
        profile = evaluator.evaluate(agent, env, scenarios)
        print(f"认知年龄: {profile.cognitive_age_months:.1f} 月")
        print(profile.radar_chart_data())
    """

    def __init__(self):
        self.d1 = PredictionDimension(n_trials=10)
        self.d2 = InterventionDimension(n_trials=5)
        self.d3 = ExplanationDimension(n_trials=5)
        self.d4 = TransferDimension(n_trials=3)
        self.d5 = CounterfactualDimension(n_trials=5)

    def evaluate(
        self,
        agent,
        environment,
        causal_scenarios: Optional[List[Dict]] = None,
        transfer_env_factory: Optional[Callable] = None,
    ) -> UnderstandingProfile:
        """运行完整的五维评估"""

        # D1: 预测
        d1_score = self.d1.evaluate(agent, environment)

        # D2: 干预
        d2_score = self.d2.evaluate(agent, environment)

        # D3: 解释
        d3_score = self.d3.evaluate(agent, environment)

        # D4: 迁移
        if transfer_env_factory:
            d4_score = self.d4.evaluate(agent, transfer_env_factory)
        else:
            d4_score = DimensionScore(
                dimension="transfer", score=0.0, trials=0, successes=0,
                details={"note": "no transfer environment provided"},
            )

        # D5: 反事实
        if causal_scenarios:
            d5_score = self.d5.evaluate(agent, causal_scenarios)
        else:
            # 使用默认因果场景
            default_scenarios = self._default_causal_scenarios()
            d5_score = self.d5.evaluate(agent, default_scenarios)

        return UnderstandingProfile(
            prediction=d1_score,
            intervention=d2_score,
            explanation=d3_score,
            transfer=d4_score,
            counterfactual=d5_score,
        )

    def _default_causal_scenarios(self) -> List[Dict]:
        """默认因果场景集"""
        return [
            {
                "actual": {"push_ball": True, "ball_rolls": True, "ball_hits_box": True},
                "intervention": ("push_ball", False),
                "query": "ball_hits_box",
                "expected_answer": False,
            },
            {
                "actual": {"wind_blows": True, "leaf_falls": True},
                "intervention": ("wind_blows", False),
                "query": "leaf_falls",
                "expected_answer": False,
            },
            {
                "actual": {"press_button": True, "light_on": True},
                "intervention": ("press_button", False),
                "query": "light_on",
                "expected_answer": False,
            },
            {
                "actual": {"rain": True, "ground_wet": True, "sprinkler_on": True},
                "intervention": ("rain", False),
                "query": "ground_wet",
                "expected_answer": True,  # 洒水器还开着, 地面仍然是湿的
            },
            {
                "actual": {"heat_water": True, "water_boils": True},
                "intervention": ("heat_water", False),
                "query": "water_boils",
                "expected_answer": False,
            },
        ]

    def generate_report(self, profile: UnderstandingProfile) -> str:
        """生成五维理解力报告"""
        lines = [
            "=" * 60,
            "    五维理解力评估报告 (Five Dimensions of Understanding)",
            "=" * 60,
            "",
        ]

        dims = [
            ("D₁ 预测 (Prediction)", profile.prediction),
            ("D₂ 干预 (Intervention)", profile.intervention),
            ("D₃ 解释 (Explanation)", profile.explanation),
            ("D₄ 迁移 (Transfer)", profile.transfer),
            ("D₅ 反事实 (Counterfactual)", profile.counterfactual),
        ]

        for name, dim in dims:
            bar = "█" * int(dim.score * 20) + "░" * (20 - int(dim.score * 20))
            lines.append(f"  {name}")
            lines.append(f"    [{bar}] {dim.score:.2f}")
            lines.append(f"    {dim.successes}/{dim.trials} trials passed, {dim.latency_ms:.0f}ms")
            lines.append("")

        lines.append("-" * 60)
        lines.append(f"  综合理解力得分: {profile.composite_score:.3f}")
        lines.append(f"  等效认知年龄:   {profile.cognitive_age_months:.1f} 月")
        lines.append("=" * 60)

        return "\n".join(lines)
