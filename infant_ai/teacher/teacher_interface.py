"""
老师AI接口 (Teacher AI Interface)
==================================
幼儿AI与成人AI之间的交互:
  - 共同注意 (joint attention)
  - 脚手架教学 (scaffolding, ZPD)
  - 苏格拉底式对话
  - 知识迁移 (课程生成、类比教学)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class TeachingAction:
    """老师的教学行为"""
    action_type: str         # demonstrate, hint, question, label, guide_attention
    content: dict
    difficulty_assessment: float = 0.0


class TeacherAI:
    """
    老师AI: 模拟成人/教师角色, 提供脚手架式教学。
    可以是规则驱动, 也可以接入 LLM。
    """

    def __init__(
        self,
        zpd_lower: float = 0.3,
        zpd_upper: float = 0.7,
        socratic_mode: bool = True,
    ):
        self.zpd_lower = zpd_lower
        self.zpd_upper = zpd_upper
        self.socratic_mode = socratic_mode
        self.teaching_log: List[TeachingAction] = []

    def joint_attention(
        self,
        scene_objects: List[dict],
        target_object_idx: int,
        word: Optional[str] = None,
    ) -> TeachingAction:
        """
        共同注意: 引导幼儿AI关注特定对象, 可选地附加标签。

        模拟: 妈妈指着球说 "球"
        """
        action = TeachingAction(
            action_type="guide_attention",
            content={
                "target_idx": target_object_idx,
                "target_object": scene_objects[target_object_idx] if target_object_idx < len(scene_objects) else None,
                "label": word,
                "instruction": f"看这个{'!' if word is None else '，这是' + word + '。'}",
            },
        )
        self.teaching_log.append(action)
        return action

    def scaffolding(
        self,
        task: dict,
        infant_ability: float,
    ) -> TeachingAction:
        """
        脚手架教学: 根据幼儿能力提供恰当的帮助。
        维果茨基 "最近发展区" (ZPD)。
        """
        task_difficulty = task.get("difficulty", 0.5)
        gap = task_difficulty - infant_ability

        if gap > self.zpd_upper:
            # 任务太难 → 分解任务并示范
            subtasks = self._decompose_task(task)
            action = TeachingAction(
                action_type="demonstrate",
                content={
                    "original_task": task,
                    "subtasks": subtasks,
                    "message": "我来把这个分成几步给你看...",
                },
                difficulty_assessment=gap,
            )
        elif gap < self.zpd_lower:
            # 任务太简单 → 让幼儿独立完成
            action = TeachingAction(
                action_type="independent",
                content={
                    "task": task,
                    "message": "你自己试试看!",
                },
                difficulty_assessment=gap,
            )
        else:
            # ZPD 范围 → 给提示但不直接演示
            hint = self._generate_hint(task)
            action = TeachingAction(
                action_type="hint",
                content={
                    "task": task,
                    "hint": hint,
                    "message": f"提示: {hint}",
                },
                difficulty_assessment=gap,
            )

        self.teaching_log.append(action)
        return action

    def socratic_dialogue(self, question: str) -> TeachingAction:
        """
        苏格拉底式对话: 不直接给答案, 引导幼儿自己思考和发现。
        """
        response = self._generate_socratic_response(question)
        action = TeachingAction(
            action_type="question",
            content=response,
        )
        self.teaching_log.append(action)
        return action

    def label_object(
        self,
        object_features: torch.Tensor,
        label: str,
        context_description: str = "",
    ) -> TeachingAction:
        """标记对象: 将语言标签与感知绑定"""
        action = TeachingAction(
            action_type="label",
            content={
                "features": object_features,
                "label": label,
                "context": context_description,
            },
        )
        self.teaching_log.append(action)
        return action

    def design_curriculum(
        self,
        concept: str,
        infant_stage: int,
    ) -> List[dict]:
        """
        设计体验课程: 不是直接灌输知识, 而是设计让幼儿自己发现的经验。
        """
        curricula = {
            "gravity": [
                {"experience": "释放不同物体并观察", "goal": "发现一切都向下掉"},
                {"experience": "在斜坡上放球", "goal": "观察加速运动"},
                {"experience": "提问:'如果我松手会怎样?'", "goal": "检验理解"},
            ],
            "causality": [
                {"experience": "按按钮→灯亮", "goal": "发现因果联系"},
                {"experience": "推球→球滚", "goal": "理解接触因果"},
                {"experience": "多次重复+变化", "goal": "确认因果稳定性"},
            ],
            "counting": [
                {"experience": "1个球和2个球的对比", "goal": "区分数量"},
                {"experience": "添加和移除物体", "goal": "理解加减"},
                {"experience": "配对数量与标签", "goal": "数字接地"},
            ],
        }

        return curricula.get(concept, [
            {"experience": f"探索与{concept}相关的情境", "goal": "自主发现"},
        ])

    def analogical_teaching(
        self,
        new_concept: str,
        known_concept: str,
        mapping: Dict[str, str],
    ) -> TeachingAction:
        """
        类比教学: 用已知概念解释新概念。
        """
        action = TeachingAction(
            action_type="analogy",
            content={
                "new": new_concept,
                "known": known_concept,
                "mapping": mapping,
                "message": f"你知道{known_concept}吧? {new_concept}就像{known_concept}一样, 只是...",
            },
        )
        self.teaching_log.append(action)
        return action

    # --- 内部方法 ---

    def _decompose_task(self, task: dict) -> List[dict]:
        """将复杂任务分解为子任务"""
        subtasks = []
        base_name = task.get("name", "task")
        difficulty = task.get("difficulty", 0.5)
        num_steps = max(2, int(difficulty * 4))
        for i in range(num_steps):
            subtasks.append({
                "name": f"{base_name}_step_{i + 1}",
                "difficulty": difficulty / num_steps,
                "description": f"Step {i + 1} of {base_name}",
            })
        return subtasks

    def _generate_hint(self, task: dict) -> str:
        """生成任务提示"""
        hints = {
            "object_permanence": "物体消失了不代表不存在, 想想它去哪了?",
            "tool_use": "你的手够不到, 有没有什么东西可以帮你?",
            "causal_exploration": "试试碰一碰它, 看看会发生什么?",
            "fast_mapping": "注意看我在指什么, 这个词就是它的名字。",
        }
        return hints.get(task.get("task_type", ""), "仔细观察, 试试看!")

    def _generate_socratic_response(self, question: str) -> dict:
        """生成苏格拉底式回应"""
        return {
            "counter_question": "你觉得呢? 你自己试过吗?",
            "experiment_suggestion": "试试改变一个条件, 看看结果会不会不同。",
            "reflection_prompt": "想想看, 这和你之前见过的什么情况类似?",
        }
