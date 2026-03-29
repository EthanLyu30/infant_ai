"""
Paper-oriented curriculum definitions for the Developmental Affordance project.

The goal is to separate a causal curriculum from generic task difficulty.
Each phase introduces a new causal factor or intervention regime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class CausalFactor(str, Enum):
    SPATIAL_TRACKING = "spatial_tracking"
    OCCLUSION_INVARIANCE = "occlusion_invariance"
    TOOL_DEPENDENCY = "tool_dependency"
    INTERACTION_CHAIN = "interaction_chain"
    INTERVENTIONAL_SHIFT = "interventional_shift"


@dataclass
class CausalStageSpec:
    stage_id: int
    stage_name: str
    gridworld_stage: int
    description: str
    causal_factors: List[CausalFactor] = field(default_factory=list)
    chain_depth: int = 1
    transfer_axis: str = "layout"
    recommended_episodes: int = 20

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["causal_factors"] = [factor.value for factor in self.causal_factors]
        return payload


@dataclass
class CausalWorldPhase:
    phase_id: int
    phase_name: str
    task_generator_id: str
    description: str
    example_intervention: Dict[str, Any] = field(default_factory=dict)
    evaluation_axes: List[str] = field(default_factory=list)
    training_episodes: int = 100

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DevelopmentalCausalCurriculum:
    """
    Encodes the paper's central curriculum hypothesis.

    GridWorld is used for the lightweight, repeatable main experiments.
    CausalWorld is the intended higher-fidelity extension benchmark.
    """

    def __init__(self):
        self._gridworld_stages = [
            CausalStageSpec(
                stage_id=0,
                stage_name="Visible Goal Tracking",
                gridworld_stage=0,
                description="Learn to approach visible targets and stabilize short-horizon sensorimotor control.",
                causal_factors=[CausalFactor.SPATIAL_TRACKING],
                chain_depth=1,
                transfer_axis="layout",
                recommended_episodes=10,
            ),
            CausalStageSpec(
                stage_id=1,
                stage_name="Occlusion and Persistence",
                gridworld_stage=1,
                description="Introduce object persistence under occlusion to force state abstraction beyond immediate visibility.",
                causal_factors=[CausalFactor.OCCLUSION_INVARIANCE],
                chain_depth=1,
                transfer_axis="occlusion",
                recommended_episodes=10,
            ),
            CausalStageSpec(
                stage_id=2,
                stage_name="Tool-Dependent Causal Chain",
                gridworld_stage=2,
                description="Require acquiring a key before opening a door and reaching the goal.",
                causal_factors=[CausalFactor.TOOL_DEPENDENCY, CausalFactor.INTERACTION_CHAIN],
                chain_depth=2,
                transfer_axis="tool_dependency",
                recommended_episodes=20,
            ),
            CausalStageSpec(
                stage_id=3,
                stage_name="Compositional Barrier Transfer",
                gridworld_stage=5,
                description="Transfer the learned key-door-goal relation into a randomized barrier layout that stresses compositional planning.",
                causal_factors=[
                    CausalFactor.TOOL_DEPENDENCY,
                    CausalFactor.INTERACTION_CHAIN,
                    CausalFactor.INTERVENTIONAL_SHIFT,
                ],
                chain_depth=3,
                transfer_axis="layout_and_intervention",
                recommended_episodes=60,
            ),
        ]

        self._causalworld_phases = [
            CausalWorldPhase(
                phase_id=0,
                phase_name="Goal Reaching",
                task_generator_id="reaching",
                description="Warm-up phase for stable control and goal-conditioned behavior.",
                example_intervention={"stage_color": [0.2, 0.5, 0.8]},
                evaluation_axes=["appearance_shift", "goal_shift"],
                training_episodes=100,
            ),
            CausalWorldPhase(
                phase_id=1,
                phase_name="Contact and Pushing",
                task_generator_id="pushing",
                description="Introduce contact-mediated object effects and simple intervention shifts.",
                example_intervention={"stage_color": [0.8, 0.4, 0.2]},
                evaluation_axes=["appearance_shift", "object_mass_shift"],
                training_episodes=200,
            ),
            CausalWorldPhase(
                phase_id=2,
                phase_name="General Construction",
                task_generator_id="general",
                description="Transfer to broader task families with multiple causal factors and distribution shifts.",
                example_intervention={"stage_color": [0.4, 0.8, 0.3]},
                evaluation_axes=["mass_shift", "size_shift", "goal_shift"],
                training_episodes=300,
            ),
        ]

    def gridworld_stage_specs(self) -> List[CausalStageSpec]:
        return list(self._gridworld_stages)

    def gridworld_stage_episodes(self, scale: float = 1.0) -> List[int]:
        return [max(1, int(stage.recommended_episodes * scale)) for stage in self._gridworld_stages]

    def gridworld_stage_schedule(self, scale: float = 1.0) -> List[Tuple[int, int]]:
        episodes = self.gridworld_stage_episodes(scale=scale)
        return [
            (stage.gridworld_stage, stage_episodes)
            for stage, stage_episodes in zip(self._gridworld_stages, episodes)
        ]

    def gridworld_manifest(self, scale: float = 1.0) -> List[Dict[str, Any]]:
        episodes = self.gridworld_stage_episodes(scale=scale)
        manifest = []
        for stage, stage_episodes in zip(self._gridworld_stages, episodes):
            payload = stage.to_dict()
            payload["stage_episodes"] = stage_episodes
            manifest.append(payload)
        return manifest

    def causalworld_phase_plan(self) -> List[CausalWorldPhase]:
        return list(self._causalworld_phases)

    def summarize_markdown(self) -> str:
        lines = [
            "| Phase | GridWorld Stage | Causal Factors | Chain Depth | Transfer Axis | Episodes |",
            "|---|---:|---|---:|---|---:|",
        ]
        for stage in self._gridworld_stages:
            factors = ", ".join(f.value for f in stage.causal_factors)
            lines.append(
                f"| {stage.stage_name} | {stage.gridworld_stage} | {factors} | "
                f"{stage.chain_depth} | {stage.transfer_axis} | {stage.recommended_episodes} |"
            )
        return "\n".join(lines)

    def export_manifest(self, scale: float = 1.0) -> Dict[str, Any]:
        return {
            "paper_focus": "Developmental Affordance Curriculum for Object-Centric Causal Transfer",
            "gridworld": self.gridworld_manifest(scale=scale),
            "causalworld": [phase.to_dict() for phase in self._causalworld_phases],
        }

    def phase_for_task(self, task_generator_id: str) -> Optional[CausalWorldPhase]:
        for phase in self._causalworld_phases:
            if phase.task_generator_id == task_generator_id:
                return phase
        return None
