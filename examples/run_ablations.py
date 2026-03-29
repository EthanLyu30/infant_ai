"""
Run the paper ablation suite on GridWorld.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infant_ai.environments.grid_world import DevelopmentalGridWorld
from infant_ai.evaluation.ablation_study import AblationStudy
from infant_ai.evaluation.benchmark_comparison import DevelopmentalBenchmark


def main():
    benchmark = DevelopmentalBenchmark(total_episodes=40, eval_interval=8, eval_episodes=4)
    study = AblationStudy(benchmark=benchmark)
    records = study.run_gridworld(
        DevelopmentalGridWorld,
        scale=0.4,
        max_steps_by_stage={5: 140},
    )
    print("=" * 72)
    print("  Developmental Affordance Curriculum — Ablation Study")
    print("=" * 72)
    print()
    print(study.render_markdown_table(records))


if __name__ == "__main__":
    main()
