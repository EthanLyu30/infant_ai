"""
认知测试与基准评估 (Cognitive Tests & Benchmarks)
==================================================
将发展心理学实验转化为AI基准测试:
  - 对象永续性测试 (Piaget)
  - 违反预期测试 (Baillargeon)
  - 手段-目的行为测试
  - 快速词汇映射测试
  - 对比基准
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import time


@dataclass
class TestResult:
    """测试结果"""
    test_name: str
    passed: bool
    score: float
    details: Dict[str, Any]
    latency_ms: float = 0.0


class ObjectPermanenceTest:
    """
    对象永续性测试 (Piaget)
    ========================
    物体被遮挡后, 智能体是否仍然认为它存在？
    是否会搜索被遮挡的物体？
    """

    def __init__(self):
        self.name = "object_permanence"

    def run(self, agent, environment) -> TestResult:
        """
        测试流程:
        1. 展示物体 (agent 观察)
        2. 用遮挡物遮盖物体
        3. 观察 agent 是否搜索
        """
        start_time = time.time()

        # 1. 创建场景: 物体可见
        scene = environment.create_scene(objects=["ball"])
        visible_state = environment.get_state()
        agent_response_visible = agent.observe(visible_state)

        # 2. 遮挡物体
        environment.occlude_object("ball")
        occluded_state = environment.get_state()
        agent_response_occluded = agent.observe(occluded_state)

        # 3. 检查: agent 是否搜索物体？
        does_search = agent.search_for_object("ball")

        # 4. 检查: agent 的内部表征是否仍然包含被遮挡物体？
        internal_repr = agent.get_internal_representation()
        ball_in_repr = self._check_object_in_representation(internal_repr, "ball")

        latency = (time.time() - start_time) * 1000

        return TestResult(
            test_name=self.name,
            passed=does_search and ball_in_repr,
            score=float(does_search) * 0.5 + float(ball_in_repr) * 0.5,
            details={
                "does_search": does_search,
                "object_in_representation": ball_in_repr,
            },
            latency_ms=latency,
        )

    def _check_object_in_representation(self, repr_dict: dict, obj_name: str) -> bool:
        """检查内部表征中是否保留了目标对象"""
        return obj_name in repr_dict.get("tracked_objects", {})


class ViolationOfExpectationTest:
    """
    违反预期测试 (Baillargeon)
    ===========================
    可能事件 vs 不可能事件:
      - 可能: 球碰到盒子停下
      - 不可能: 球穿过盒子
    智能体对不可能事件应该更"惊讶" (预测误差更大)。
    """

    def __init__(self):
        self.name = "violation_of_expectation"

    def run(self, agent, environment) -> TestResult:
        start_time = time.time()

        # 可能事件: 球滚 → 碰盒子 → 停
        possible_event = environment.simulate_event("ball_hits_box_stops")
        surprise_possible = agent.prediction_error(possible_event)

        # 不可能事件: 球"穿过"盒子
        impossible_event = environment.simulate_event("ball_passes_through_box")
        surprise_impossible = agent.prediction_error(impossible_event)

        # 效果量
        effect = surprise_impossible - surprise_possible
        passed = effect > 0  # 对不可能事件更惊讶

        latency = (time.time() - start_time) * 1000

        return TestResult(
            test_name=self.name,
            passed=passed,
            score=max(0.0, min(1.0, effect)),
            details={
                "surprise_possible": surprise_possible,
                "surprise_impossible": surprise_impossible,
                "effect_size": effect,
            },
            latency_ms=latency,
        )


class MeansEndBehaviorTest:
    """
    手段-目的行为测试
    ==================
    目标在够不到的地方, 旁边有工具 (棍子)。
    智能体是否理解用工具达到目标？
    """

    def __init__(self):
        self.name = "means_end_behavior"

    def run(self, agent, environment) -> TestResult:
        start_time = time.time()

        scene = {
            "goal_object": "toy",
            "distance": "out_of_reach",
            "tool": "stick",
        }
        environment.setup_scene(scene)

        # 观察 agent 的行动序列
        max_steps = 50
        used_tool = False
        reached_goal = False

        for step in range(max_steps):
            state = environment.get_state()
            action = agent.act(state)
            result = environment.step(action)

            if result.get("used_tool"):
                used_tool = True
            if result.get("reached_goal"):
                reached_goal = True
                break

        latency = (time.time() - start_time) * 1000

        return TestResult(
            test_name=self.name,
            passed=used_tool and reached_goal,
            score=float(used_tool) * 0.5 + float(reached_goal) * 0.5,
            details={
                "used_tool": used_tool,
                "reached_goal": reached_goal,
                "steps_taken": step + 1,
            },
            latency_ms=latency,
        )


class FastMappingTest:
    """
    快速词汇映射测试
    ==================
    呈现新物体 + 新词 (一次)。
    随后能否在多个物体中正确识别该词所指？
    """

    def __init__(self):
        self.name = "fast_mapping"

    def run(self, agent, environment) -> TestResult:
        start_time = time.time()

        # 1. 教学: 呈现新物体, 说新词
        novel_object = environment.create_novel_object()
        agent.observe_with_label(novel_object, word="blicket")

        # 2. 测试: 3选1
        familiar_1 = environment.get_familiar_object("ball")
        familiar_2 = environment.get_familiar_object("cup")
        test_scene = [novel_object, familiar_1, familiar_2]

        # 问: "给我 blicket"
        selected = agent.select_object_by_name("blicket", test_scene)
        correct = selected == 0  # novel_object 在索引 0

        latency = (time.time() - start_time) * 1000

        return TestResult(
            test_name=self.name,
            passed=correct,
            score=float(correct),
            details={
                "selected_index": selected,
                "correct_index": 0,
                "one_shot": True,
            },
            latency_ms=latency,
        )


class CounterfactualReasoningTest:
    """
    反事实推理测试
    ===============
    "如果我没有推杯子, 杯子会掉吗?"
    """

    def __init__(self):
        self.name = "counterfactual_reasoning"

    def run(self, agent, environment) -> TestResult:
        start_time = time.time()

        # 实际世界: 推杯子 → 杯子掉
        actual = {
            "push_cup": True,
            "cup_falls": True,
        }
        agent.observe_event(actual)

        # 反事实询问
        cf_answer = agent.counterfactual_query(
            "如果没有推杯子, 杯子会掉吗?",
            intervention=("push_cup", False),
            query="cup_falls",
        )

        # 正确答案: 不会掉 (因为推是掉的原因)
        correct = cf_answer == False  # noqa: E712

        latency = (time.time() - start_time) * 1000

        return TestResult(
            test_name=self.name,
            passed=correct,
            score=float(correct),
            details={
                "actual_world": actual,
                "counterfactual_answer": cf_answer,
                "expected": False,
            },
            latency_ms=latency,
        )


# ---------------------------------------------------------------------------
# 综合测试套件
# ---------------------------------------------------------------------------

class CognitiveTestSuite:
    """认知测试套件: 运行所有测试并生成报告"""

    def __init__(self):
        self.tests = [
            ObjectPermanenceTest(),
            ViolationOfExpectationTest(),
            MeansEndBehaviorTest(),
            FastMappingTest(),
            CounterfactualReasoningTest(),
        ]

    def run_all(self, agent, environment) -> Dict[str, TestResult]:
        """运行所有测试"""
        results = {}
        for test in self.tests:
            try:
                result = test.run(agent, environment)
                results[test.name] = result
            except Exception as e:
                results[test.name] = TestResult(
                    test_name=test.name,
                    passed=False,
                    score=0.0,
                    details={"error": str(e)},
                )
        return results

    def generate_report(self, results: Dict[str, TestResult]) -> str:
        """生成测试报告"""
        lines = ["=" * 60, "    幼儿AI认知测试报告", "=" * 60, ""]
        total = len(results)
        passed = sum(1 for r in results.values() if r.passed)

        for name, result in results.items():
            status = "✓ PASS" if result.passed else "✗ FAIL"
            lines.append(f"  [{status}] {name}")
            lines.append(f"         Score: {result.score:.2f}")
            lines.append(f"         Latency: {result.latency_ms:.1f}ms")
            for k, v in result.details.items():
                lines.append(f"         {k}: {v}")
            lines.append("")

        lines.append("-" * 60)
        lines.append(f"  总计: {passed}/{total} 通过 ({100 * passed / max(total, 1):.0f}%)")
        lines.append("=" * 60)

        return "\n".join(lines)
