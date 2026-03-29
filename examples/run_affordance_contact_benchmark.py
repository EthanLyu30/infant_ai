"""
Run a dedicated 5-seed contact/affordance benchmark on GridWorld stage 4.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infant_ai.environments.grid_world import DevelopmentalGridWorld
from infant_ai.evaluation.ablation_study import AblationConfig, AblationStudy
from infant_ai.evaluation.benchmark_comparison import DevelopmentalBenchmark


def main():
    seeds = [0, 1, 2, 3, 4]
    stage_schedule = [(4, 24)]
    configs = [
        AblationConfig(
            name="Full Model",
            curriculum_mode="causal",
            description="Object-centric agent with causal curriculum shaping and affordance memory",
        ),
        AblationConfig(
            name="No Affordance Memory",
            curriculum_mode="causal",
            affordance_memory_enabled=False,
            description="Remove learned local action-effect bias on the contact task",
        ),
        AblationConfig(
            name="No Object-Centric State",
            curriculum_mode="causal",
            object_centric_enabled=False,
            description="Remove typed target selection on the contact task",
        ),
    ]

    benchmark = DevelopmentalBenchmark(
        total_episodes=24,
        eval_interval=6,
        eval_episodes=5,
        default_max_steps=40,
    )
    study = AblationStudy(benchmark=benchmark)
    records = study.run_gridworld_multiseed(
        DevelopmentalGridWorld,
        seeds=seeds,
        configs=configs,
        stage_schedule=stage_schedule,
        max_steps_by_stage={4: 40},
        include_dqn_baseline=False,
    )

    print("=" * 84)
    print("  Developmental Affordance Curriculum — 5-Seed Contact Benchmark")
    print("=" * 84)
    print(f"Seeds: {seeds}")
    print(f"Stage schedule: {stage_schedule}")
    print()
    print(study.render_aggregate_markdown_table(records))


if __name__ == "__main__":
    main()
