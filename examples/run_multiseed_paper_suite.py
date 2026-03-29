"""
Run the paper-facing 5-seed ablation suite and print mean+-std tables.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infant_ai.environments.grid_world import DevelopmentalGridWorld
from infant_ai.evaluation.ablation_study import AblationStudy
from infant_ai.evaluation.benchmark_comparison import DevelopmentalBenchmark
from infant_ai.research.causal_curriculum import DevelopmentalCausalCurriculum


def main():
    seeds = [0, 1, 2, 3, 4]
    curriculum = DevelopmentalCausalCurriculum()
    stage_schedule = curriculum.gridworld_stage_schedule(scale=0.4)
    benchmark = DevelopmentalBenchmark(
        total_episodes=sum(episodes for _, episodes in stage_schedule),
        eval_interval=8,
        eval_episodes=4,
    )
    study = AblationStudy(benchmark=benchmark, curriculum=curriculum)
    records = study.run_gridworld_multiseed(
        DevelopmentalGridWorld,
        seeds=seeds,
        stage_schedule=stage_schedule,
        max_steps_by_stage={5: 140},
    )

    print("=" * 84)
    print("  Developmental Affordance Curriculum — 5-Seed Aggregate Ablations")
    print("=" * 84)
    print(f"Seeds: {seeds}")
    print(f"Stage schedule: {stage_schedule}")
    print()
    print(study.render_aggregate_markdown_table(records))


if __name__ == "__main__":
    main()
