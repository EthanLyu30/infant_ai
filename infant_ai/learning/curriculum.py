"""
发展课程学习 (Developmental Curriculum)
========================================
模仿人类婴幼儿的发展阶段, 渐进式地学习:
  Stage 0: 基础感知整合 (0-3月)
  Stage 1: 对象概念 + 因果探索 (3-8月)
  Stage 2: 心理模拟 + 工具使用 (8-18月)
  Stage 3: 符号接地 + 语言爆发 (18月-2岁)
  Stage 4: 抽象推理 + 心智理论 (2-4岁)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from enum import IntEnum


class DevelopmentalStage(IntEnum):
    STAGE_0_BASIC_PERCEPTION = 0
    STAGE_1_OBJECT_CAUSAL = 1
    STAGE_2_MENTAL_SIMULATION = 2
    STAGE_3_LANGUAGE_GROUNDING = 3
    STAGE_4_ABSTRACT_REASONING = 4


@dataclass
class Task:
    """学习任务"""
    name: str
    task_type: str
    difficulty: float            # 0.0 ~ 1.0
    description: str = ""
    success_metric: str = ""
    success_threshold: float = 0.7
    max_episodes: int = 1000


@dataclass
class StageConfig:
    """发展阶段配置"""
    stage: DevelopmentalStage
    focus: str
    duration: int                 # 最大 episodes
    tasks: List[Task] = field(default_factory=list)
    capabilities: List[str] = field(default_factory=list)
    prerequisites: List[str] = field(default_factory=list)
    advancement_criteria: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# 各阶段的任务定义
# ---------------------------------------------------------------------------

STAGE_0_TASKS = [
    Task(
        name="visual_tracking",
        task_type="track_object",
        difficulty=0.2,
        description="追踪单个缓慢移动的物体",
        success_metric="tracking_accuracy",
        success_threshold=0.8,
    ),
    Task(
        name="cross_modal_binding",
        task_type="cross_modal_matching",
        difficulty=0.3,
        description="将物体的视觉和声音绑定",
        success_metric="modality_alignment",
        success_threshold=0.7,
    ),
    Task(
        name="habituation",
        task_type="habituation",
        difficulty=0.1,
        description="对重复刺激习惯化, 对新刺激去习惯化",
        success_metric="novelty_detection_accuracy",
        success_threshold=0.7,
    ),
]

STAGE_1_TASKS = [
    Task(
        name="object_permanence",
        task_type="object_permanence",
        difficulty=0.5,
        description="物体被遮挡后, 预期其仍然存在并搜索",
        success_metric="search_rate",
        success_threshold=0.6,
    ),
    Task(
        name="causal_contact",
        task_type="causal_exploration",
        difficulty=0.5,
        description="发现接触→运动的因果关系",
        success_metric="causal_discovery_rate",
        success_threshold=0.7,
    ),
    Task(
        name="means_end",
        task_type="tool_use",
        difficulty=0.7,
        description="用工具够到远处的物体",
        success_metric="tool_success_rate",
        success_threshold=0.5,
    ),
]

STAGE_2_TASKS = [
    Task(
        name="mental_simulation",
        task_type="mental_simulation",
        difficulty=0.6,
        description="在行动前预测结果 (心理模拟)",
        success_metric="prediction_accuracy",
        success_threshold=0.6,
    ),
    Task(
        name="action_imitation",
        task_type="imitation",
        difficulty=0.6,
        description="模仿观察到的复杂动作序列",
        success_metric="imitation_accuracy",
        success_threshold=0.6,
    ),
    Task(
        name="goal_directed_planning",
        task_type="goal_planning",
        difficulty=0.8,
        description="设定目标并规划多步行动",
        success_metric="plan_success_rate",
        success_threshold=0.5,
    ),
]

STAGE_3_TASKS = [
    Task(
        name="fast_word_mapping",
        task_type="fast_mapping",
        difficulty=0.5,
        description="一次经验就建立词-物映射",
        success_metric="one_shot_accuracy",
        success_threshold=0.6,
    ),
    Task(
        name="instruction_following",
        task_type="instruction_following",
        difficulty=0.6,
        description="理解并执行语言指令",
        success_metric="task_completion",
        success_threshold=0.7,
    ),
    Task(
        name="pretend_play",
        task_type="pretend_play",
        difficulty=0.7,
        description="将一个对象假装成另一个 (象征性游戏)",
        success_metric="symbolic_use",
        success_threshold=0.5,
    ),
]

STAGE_4_TASKS = [
    Task(
        name="analogical_reasoning",
        task_type="analogical_reasoning",
        difficulty=0.8,
        description="发现两个情境之间的结构类比",
        success_metric="analogy_accuracy",
        success_threshold=0.5,
    ),
    Task(
        name="false_belief",
        task_type="false_belief",
        difficulty=0.9,
        description="理解他人可能持有错误信念 (心智理论)",
        success_metric="false_belief_pass_rate",
        success_threshold=0.5,
    ),
    Task(
        name="counterfactual_reasoning",
        task_type="counterfactual",
        difficulty=0.9,
        description="进行反事实推理: '如果我没做X, 会怎样?'",
        success_metric="counterfactual_accuracy",
        success_threshold=0.5,
    ),
]


# ---------------------------------------------------------------------------
# 阶段配置
# ---------------------------------------------------------------------------

STAGE_CONFIGS = {
    DevelopmentalStage.STAGE_0_BASIC_PERCEPTION: StageConfig(
        stage=DevelopmentalStage.STAGE_0_BASIC_PERCEPTION,
        focus="基础感知整合",
        duration=1000,
        tasks=STAGE_0_TASKS,
        capabilities=["视觉追踪", "简单条件反射", "多模态同步"],
        advancement_criteria={"tracking_accuracy": 0.8, "modality_alignment": 0.7},
    ),
    DevelopmentalStage.STAGE_1_OBJECT_CAUSAL: StageConfig(
        stage=DevelopmentalStage.STAGE_1_OBJECT_CAUSAL,
        focus="对象概念 + 因果探索",
        duration=5000,
        tasks=STAGE_1_TASKS,
        capabilities=["对象永续性", "因果接触理解", "手段-目的行为"],
        prerequisites=["tracking_accuracy >= 0.8"],
        advancement_criteria={"search_rate": 0.6, "causal_discovery_rate": 0.7},
    ),
    DevelopmentalStage.STAGE_2_MENTAL_SIMULATION: StageConfig(
        stage=DevelopmentalStage.STAGE_2_MENTAL_SIMULATION,
        focus="心理模拟 + 工具使用",
        duration=10000,
        tasks=STAGE_2_TASKS,
        capabilities=["内部表征", "目标导向规划", "模仿复杂动作"],
        prerequisites=["causal_discovery_rate >= 0.7"],
        advancement_criteria={"prediction_accuracy": 0.6, "plan_success_rate": 0.5},
    ),
    DevelopmentalStage.STAGE_3_LANGUAGE_GROUNDING: StageConfig(
        stage=DevelopmentalStage.STAGE_3_LANGUAGE_GROUNDING,
        focus="符号接地 + 语言爆发",
        duration=20000,
        tasks=STAGE_3_TASKS,
        capabilities=["词汇快速映射", "简单句理解", "假装游戏"],
        prerequisites=["prediction_accuracy >= 0.6"],
        advancement_criteria={"one_shot_accuracy": 0.6, "task_completion": 0.7},
    ),
    DevelopmentalStage.STAGE_4_ABSTRACT_REASONING: StageConfig(
        stage=DevelopmentalStage.STAGE_4_ABSTRACT_REASONING,
        focus="抽象推理 + 心智理论",
        duration=50000,
        tasks=STAGE_4_TASKS,
        capabilities=["类比推理", "错误信念理解", "反事实推理"],
        prerequisites=["task_completion >= 0.7"],
        advancement_criteria={"analogy_accuracy": 0.5, "false_belief_pass_rate": 0.5},
    ),
}


# ---------------------------------------------------------------------------
# 课程控制器
# ---------------------------------------------------------------------------

class CurriculumController:
    """
    课程控制器: 管理发展阶段进度, 自适应调整难度。
    """

    def __init__(self):
        self.current_stage = DevelopmentalStage.STAGE_0_BASIC_PERCEPTION
        self.episode_count = 0
        self.performance_history: Dict[str, List[float]] = {}
        self.stage_history: List[DevelopmentalStage] = [self.current_stage]

    @property
    def stage_config(self) -> StageConfig:
        return STAGE_CONFIGS[self.current_stage]

    def get_current_tasks(self) -> List[Task]:
        """获取当前阶段的任务"""
        return self.stage_config.tasks

    def record_performance(self, metric: str, value: float):
        """记录任务表现"""
        if metric not in self.performance_history:
            self.performance_history[metric] = []
        self.performance_history[metric].append(value)

    def get_average_performance(self, metric: str, window: int = 100) -> float:
        """获取近期平均表现"""
        history = self.performance_history.get(metric, [])
        if not history:
            return 0.0
        recent = history[-window:]
        return sum(recent) / len(recent)

    def should_advance(self) -> bool:
        """检查是否应该进入下一阶段"""
        config = self.stage_config
        for metric, threshold in config.advancement_criteria.items():
            if self.get_average_performance(metric) < threshold:
                return False
        return True

    def advance_stage(self) -> bool:
        """尝试进入下一阶段"""
        if self.current_stage >= DevelopmentalStage.STAGE_4_ABSTRACT_REASONING:
            return False  # 已经是最高阶段

        if self.should_advance():
            self.current_stage = DevelopmentalStage(self.current_stage + 1)
            self.episode_count = 0
            self.stage_history.append(self.current_stage)
            return True
        return False

    def adaptive_difficulty(self, current_performance: float) -> float:
        """
        自适应难度调整 (维果茨基最近发展区)

        Returns:
            difficulty_modifier: 难度调整系数
        """
        if current_performance > 0.9:
            return 1.2  # 太简单, 增加难度
        elif current_performance < 0.4:
            return 0.8  # 太难, 降低难度
        else:
            return 1.0  # 适中

    def step(self) -> dict:
        """推进一个 episode"""
        self.episode_count += 1
        advanced = self.advance_stage()

        return {
            "stage": self.current_stage,
            "stage_name": self.current_stage.name,
            "episode": self.episode_count,
            "advanced": advanced,
            "tasks": [t.name for t in self.get_current_tasks()],
        }
