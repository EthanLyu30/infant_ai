"""
Paper-facing demo entrypoint.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from infant_ai.environments.grid_world import DevelopmentalGridWorld
from infant_ai.evaluation.benchmark_comparison import DevelopmentalBenchmark
from infant_ai.research.causal_curriculum import DevelopmentalCausalCurriculum
from infant_ai.research.developmental_affordance_agent import DevelopmentalAffordanceAgent


def run_paper_mvp(scale: float = 0.15, max_steps: int = 40):
    curriculum = DevelopmentalCausalCurriculum()
    stage_episodes = curriculum.gridworld_stage_episodes(scale=scale)

    print("=" * 72)
    print("  Developmental Affordance Curriculum — Paper MVP")
    print("=" * 72)
    print(curriculum.summarize_markdown())
    print()

    agent = DevelopmentalAffordanceAgent()
    print(f"[初始化] 代理变体: {agent.variant_name()}")
    print(f"[初始化] 阶段配置: {stage_episodes}")
    print()

    for stage_spec, episodes in zip(curriculum.gridworld_stage_specs(), stage_episodes):
        stage = stage_spec.gridworld_stage
        agent.set_stage(stage)
        env = DevelopmentalGridWorld(developmental_stage=stage, max_steps=max_steps, seed=stage)

        print(f"[{stage_spec.stage_name}] episodes={episodes}")
        print(env.render_ascii())
        print()

        for episode in range(episodes):
            state = env.reset()
            done = False
            episode_reward = 0.0

            while not done:
                agent.observe(state)
                action = agent.act(state)
                next_state, reward, done, info = env.step(action["action_idx"])
                agent.learn(state, action["action_idx"], next_state, reward, done=done, info=info)
                state = next_state
                episode_reward += reward

            agent.on_episode_end()
            print(
                f"  episode={episode + 1:02d} reward={episode_reward:>5.2f} "
                f"status={agent.get_status()}"
            )
        print()


def run_paper_benchmark(scale: float = 0.25):
    curriculum = DevelopmentalCausalCurriculum()
    stage_schedule = curriculum.gridworld_stage_schedule(scale=scale)
    benchmark = DevelopmentalBenchmark(
        total_episodes=sum(episodes for _, episodes in stage_schedule),
        eval_interval=max(1, sum(episodes for _, episodes in stage_schedule) // 3),
        eval_episodes=2,
    )

    developmental = benchmark.run_developmental(
        DevelopmentalGridWorld,
        DevelopmentalAffordanceAgent(),
        stage_schedule=stage_schedule,
    )
    baseline = benchmark.run_end_to_end(
        DevelopmentalGridWorld,
        target_stage=stage_schedule[-1][0],
    )
    print(benchmark.generate_report(developmental, baseline))


if __name__ == "__main__":
    np.random.seed(0)
    run_paper_mvp()
    print()
    run_paper_benchmark()
