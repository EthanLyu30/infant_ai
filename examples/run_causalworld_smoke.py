"""
Smoke test the real CausalWorld adapter on reaching -> pushing.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infant_ai.environments.causalworld_adapter import CausalWorldAdapter
from infant_ai.research.causal_curriculum import DevelopmentalCausalCurriculum


def summarize_observation(observation):
    if isinstance(observation, dict):
        return {key: getattr(value, "shape", None) for key, value in observation.items()}
    return getattr(observation, "shape", type(observation).__name__)


def run_phase(task_generator_id: str, steps: int = 8):
    adapter = CausalWorldAdapter(task_generator_id=task_generator_id, skip_frame=10, enable_visualization=False)
    env = adapter.make_env()
    phase = DevelopmentalCausalCurriculum().phase_for_task(task_generator_id)

    observation = adapter.reset()
    initial_summary = summarize_observation(observation)
    total_reward = 0.0
    action_shape = getattr(env.action_space, "shape", None)
    action_dtype = getattr(env.action_space, "dtype", np.float32)
    last_done = False

    for _ in range(steps):
        if action_shape is None:
            action = env.action_space.sample()
        else:
            action = np.zeros(action_shape, dtype=action_dtype)
        observation, reward, done, info = adapter.step(action)
        total_reward += float(reward)
        last_done = bool(done)
        if done:
            break

    intervention_result = None
    if phase and phase.example_intervention:
        intervention_result = adapter.do_intervention(phase.example_intervention)

    if hasattr(env, "close"):
        env.close()

    return {
        "task": task_generator_id,
        "initial_observation": initial_summary,
        "steps_executed": steps,
        "total_reward": total_reward,
        "done": last_done,
        "intervention_applied": bool(phase and phase.example_intervention),
        "intervention_result_type": type(intervention_result).__name__ if intervention_result is not None else "None",
    }


def main():
    availability = CausalWorldAdapter.availability()
    print("=" * 72)
    print("  CausalWorld Reaching -> Pushing Smoke Test")
    print("=" * 72)
    print(availability.message)
    if not availability.available:
        raise SystemExit(1)

    for task_id in ["reaching", "pushing"]:
        result = run_phase(task_id)
        print()
        print(f"[{task_id}]")
        for key, value in result.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
