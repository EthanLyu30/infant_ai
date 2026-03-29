"""
Optional CausalWorld integration skeleton.

This module follows the official CausalWorld README examples:
  - `pip install causal_world`
  - `from causal_world.envs import CausalWorld`
  - `from causal_world.task_generators import generate_task`
  - `env.do_intervention(...)`
  - `CurriculumWrapper(... intervention_actors=...)`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..research.causal_curriculum import CausalWorldPhase, DevelopmentalCausalCurriculum


@dataclass
class CausalWorldAvailability:
    available: bool
    message: str


class CausalWorldAdapter:
    def __init__(
        self,
        task_generator_id: str = "general",
        skip_frame: int = 10,
        enable_visualization: bool = False,
        curriculum: Optional[DevelopmentalCausalCurriculum] = None,
    ):
        self.task_generator_id = task_generator_id
        self.skip_frame = skip_frame
        self.enable_visualization = enable_visualization
        self.curriculum = curriculum or DevelopmentalCausalCurriculum()
        self.env = None

    @staticmethod
    def availability() -> CausalWorldAvailability:
        try:
            import causal_world  # noqa: F401
            return CausalWorldAvailability(True, "causal_world is importable")
        except Exception as exc:
            return CausalWorldAvailability(
                False,
                (
                    "causal_world is not installed. Install the optional dependency with "
                    "`pip install causal_world` to enable the real benchmark adapter. "
                    f"Original import error: {exc}"
                ),
            )

    def make_env(self):
        availability = self.availability()
        if not availability.available:
            raise ImportError(availability.message)

        from causal_world.envs import CausalWorld
        from causal_world.task_generators import generate_task

        task = generate_task(task_generator_id=self.task_generator_id)
        self.env = CausalWorld(
            task=task,
            skip_frame=self.skip_frame,
            enable_visualization=self.enable_visualization,
        )
        return self.env

    def reset(self):
        if self.env is None:
            self.make_env()
        return self.env.reset()

    def step(self, action):
        if self.env is None:
            self.make_env()
        return self.env.step(action)

    def do_intervention(self, intervention: Dict[str, Any]):
        if self.env is None:
            self.make_env()
        return self.env.do_intervention(intervention)

    def wrap_goal_curriculum(self, active_window=(0, 1_000_000_000, 1, 0)):
        availability = self.availability()
        if not availability.available:
            raise ImportError(availability.message)

        from causal_world.intervention_actors import GoalInterventionActorPolicy
        from causal_world.wrappers.curriculum_wrappers import CurriculumWrapper

        if self.env is None:
            self.make_env()

        self.env = CurriculumWrapper(
            self.env,
            intervention_actors=[GoalInterventionActorPolicy()],
            actives=[active_window],
        )
        return self.env

    def paper_phase_plan(self) -> List[CausalWorldPhase]:
        return self.curriculum.causalworld_phase_plan()

    def phase_manifest(self) -> Dict[str, Any]:
        return {
            "task_generator_id": self.task_generator_id,
            "skip_frame": self.skip_frame,
            "enable_visualization": self.enable_visualization,
            "paper_phases": [phase.to_dict() for phase in self.paper_phase_plan()],
        }

    @staticmethod
    def official_installation_notes() -> str:
        return (
            "Official CausalWorld README indicates `pip install causal_world` for the package, "
            "and shows examples using `generate_task`, `CausalWorld`, `env.do_intervention(...)`, "
            "and `CurriculumWrapper` for intervention-driven curricula."
        )
