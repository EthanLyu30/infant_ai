"""
Ablation runner for the Developmental Affordance paper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import time
import numpy as np

from .benchmark_comparison import BenchmarkResult, DevelopmentalBenchmark
from ..research.causal_curriculum import DevelopmentalCausalCurriculum
from ..research.developmental_affordance_agent import DevelopmentalAffordanceAgent


@dataclass
class AblationConfig:
    name: str
    curriculum_enabled: bool = True
    curriculum_mode: str = "causal"
    object_centric_enabled: bool = True
    affordance_memory_enabled: bool = True
    description: str = ""


@dataclass
class AblationRecord:
    config: AblationConfig
    result: BenchmarkResult


@dataclass
class AggregatedAblationRecord:
    config: AblationConfig
    mean: BenchmarkResult
    std: Dict[str, float]
    seeds: List[int]


class AblationStudy:
    def __init__(
        self,
        benchmark: Optional[DevelopmentalBenchmark] = None,
        curriculum: Optional[DevelopmentalCausalCurriculum] = None,
    ):
        self.benchmark = benchmark or DevelopmentalBenchmark(total_episodes=60, eval_interval=10, eval_episodes=3)
        self.curriculum = curriculum or DevelopmentalCausalCurriculum()

    def default_configs(self) -> List[AblationConfig]:
        return [
            AblationConfig(
                name="Full Model",
                curriculum_mode="causal",
                description="Developmental curriculum + object-centric state + affordance memory",
            ),
            AblationConfig(
                name="Standard Curriculum",
                curriculum_mode="standard",
                description="Stage progression without the causal target ordering or causal bonus shaping",
            ),
            AblationConfig(
                name="No Curriculum",
                curriculum_enabled=False,
                curriculum_mode="none",
                description="Train the same agent architecture directly on the final stage",
            ),
            AblationConfig(
                name="No Object-Centric State",
                curriculum_mode="causal",
                object_centric_enabled=False,
                description="Remove typed object-target selection",
            ),
            AblationConfig(
                name="No Affordance Memory",
                curriculum_mode="causal",
                affordance_memory_enabled=False,
                description="Remove learned local action-effect bias",
            ),
        ]

    def run_gridworld(
        self,
        env_class,
        configs: Optional[List[AblationConfig]] = None,
        stage_episodes: Optional[List[int]] = None,
        stage_schedule: Optional[List[Tuple[int, int]]] = None,
        scale: float = 0.4,
        seed: int = 0,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
        include_dqn_baseline: bool = True,
    ) -> List[AblationRecord]:
        configs = configs or self.default_configs()
        if stage_schedule is None:
            if stage_episodes is not None:
                stage_schedule = [(stage, int(episodes)) for stage, episodes in enumerate(stage_episodes)]
            else:
                stage_schedule = self.curriculum.gridworld_stage_schedule(scale=scale)
        target_stage = stage_schedule[-1][0]
        total_episodes = sum(episodes for _, episodes in stage_schedule)

        records: List[AblationRecord] = []
        for config in configs:
            agent = DevelopmentalAffordanceAgent(
                rng_seed=seed,
                curriculum_enabled=config.curriculum_enabled,
                curriculum_mode=config.curriculum_mode,
                object_centric_enabled=config.object_centric_enabled,
                affordance_memory_enabled=config.affordance_memory_enabled,
                fixed_stage=target_stage if not config.curriculum_enabled else None,
            )

            if config.curriculum_enabled:
                result = self.benchmark.run_developmental(
                    env_class,
                    agent,
                    stage_schedule=stage_schedule,
                    seed=seed,
                    max_steps_by_stage=max_steps_by_stage,
                )
            else:
                result = self._run_fixed_stage_agent(
                    env_class=env_class,
                    agent=agent,
                    target_stage=target_stage,
                    total_episodes=total_episodes,
                    seed=seed,
                    max_steps_by_stage=max_steps_by_stage,
                )

            records.append(AblationRecord(config=config, result=result))

        if include_dqn_baseline:
            baseline = self.benchmark.run_end_to_end(
                env_class,
                target_stage=target_stage,
                seed=seed,
                total_episodes=total_episodes,
                max_steps_by_stage=max_steps_by_stage,
            )
            records.append(
                AblationRecord(
                    config=AblationConfig(
                        name="DQN End-to-End Baseline",
                        curriculum_enabled=False,
                        curriculum_mode="none",
                        object_centric_enabled=False,
                        affordance_memory_enabled=False,
                        description="Benchmark baseline from benchmark_comparison.py",
                    ),
                    result=baseline,
                )
            )

        return records

    def render_markdown_table(self, records: List[AblationRecord]) -> str:
        lines = [
            "| Variant | Avg Reward | Success Rate | Steps | Transfer | Time (ms) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for record in records:
            r = record.result
            lines.append(
                f"| {record.config.name} | {r.avg_reward:.3f} | {r.success_rate:.1%} | "
                f"{r.total_steps:,} | {r.transfer_score:.3f} | {r.training_time_ms:,.0f} |"
            )
        return "\n".join(lines)

    def run_gridworld_multiseed(
        self,
        env_class,
        seeds: List[int],
        configs: Optional[List[AblationConfig]] = None,
        stage_schedule: Optional[List[Tuple[int, int]]] = None,
        scale: float = 0.4,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
        include_dqn_baseline: bool = True,
    ) -> List[AggregatedAblationRecord]:
        per_seed_runs: List[List[AblationRecord]] = []
        for seed in seeds:
            per_seed_runs.append(
                self.run_gridworld(
                    env_class=env_class,
                    configs=configs,
                    stage_schedule=stage_schedule,
                    scale=scale,
                    seed=seed,
                    max_steps_by_stage=max_steps_by_stage,
                    include_dqn_baseline=include_dqn_baseline,
                )
            )

        grouped: Dict[str, List[AblationRecord]] = {}
        ordered_configs: Dict[str, AblationConfig] = {}
        for seed_records in per_seed_runs:
            for record in seed_records:
                grouped.setdefault(record.config.name, []).append(record)
                ordered_configs[record.config.name] = record.config

        aggregated: List[AggregatedAblationRecord] = []
        for config_name, records in grouped.items():
            aggregated.append(
                AggregatedAblationRecord(
                    config=ordered_configs[config_name],
                    mean=self._aggregate_mean_result([record.result for record in records]),
                    std=self._aggregate_std([record.result for record in records]),
                    seeds=list(seeds),
                )
            )

        return aggregated

    def render_aggregate_markdown_table(self, records: List[AggregatedAblationRecord]) -> str:
        lines = [
            "| Variant | Avg Reward (mean±std) | Success (mean±std) | Steps (mean±std) | Transfer (mean±std) | Time ms (mean±std) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for record in records:
            mean = record.mean
            std = record.std
            lines.append(
                f"| {record.config.name} | "
                f"{mean.avg_reward:.3f}±{std['avg_reward']:.3f} | "
                f"{mean.success_rate:.1%}±{std['success_rate']:.1%} | "
                f"{mean.total_steps:,.0f}±{std['total_steps']:.0f} | "
                f"{mean.transfer_score:.3f}±{std['transfer_score']:.3f} | "
                f"{mean.training_time_ms:,.0f}±{std['training_time_ms']:.0f} |"
            )
        return "\n".join(lines)

    def _aggregate_mean_result(self, results: List[BenchmarkResult]) -> BenchmarkResult:
        return BenchmarkResult(
            method=results[0].method,
            stage=int(round(float(np.mean([r.stage for r in results])))),
            episodes=int(round(float(np.mean([r.episodes for r in results])))),
            total_steps=int(round(float(np.mean([r.total_steps for r in results])))),
            avg_reward=float(np.mean([r.avg_reward for r in results])),
            success_rate=float(np.mean([r.success_rate for r in results])),
            sample_efficiency=float(np.mean([r.sample_efficiency for r in results])),
            transfer_score=float(np.mean([r.transfer_score for r in results])),
            training_time_ms=float(np.mean([r.training_time_ms for r in results])),
            reward_curve=[],
        )

    def _aggregate_std(self, results: List[BenchmarkResult]) -> Dict[str, float]:
        return {
            "avg_reward": float(np.std([r.avg_reward for r in results])),
            "success_rate": float(np.std([r.success_rate for r in results])),
            "total_steps": float(np.std([r.total_steps for r in results])),
            "transfer_score": float(np.std([r.transfer_score for r in results])),
            "training_time_ms": float(np.std([r.training_time_ms for r in results])),
        }

    def _run_fixed_stage_agent(
        self,
        env_class,
        agent: DevelopmentalAffordanceAgent,
        target_stage: int,
        total_episodes: int,
        seed: int = 0,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
    ) -> BenchmarkResult:
        self.benchmark._set_seed(seed)
        env = env_class(
            developmental_stage=target_stage,
            max_steps=self.benchmark._resolve_max_steps(target_stage, max_steps_by_stage),
            seed=seed,
        )
        agent.set_stage(target_stage, force=True)

        total_steps = 0
        reward_curve: List[float] = []
        start_time = time.time()

        for episode in range(total_episodes):
            state = env.reset()
            done = False

            while not done:
                agent.observe(state)
                action_dict = agent.act(state)
                action_idx = int(action_dict["action_idx"])
                next_state, reward, done, info = env.step(action_idx)
                agent.learn(state, action_idx, next_state, reward, done=done, info=info)
                state = next_state
                total_steps += 1

            agent.on_episode_end()

            if (episode + 1) % self.benchmark.eval_interval == 0:
                eval_reward = self.benchmark._evaluate_dev(
                    agent,
                    env_class,
                    target_stage,
                    seed=seed + 5_000 + episode,
                    max_steps_by_stage=max_steps_by_stage,
                )
                reward_curve.append(eval_reward)

        elapsed = (time.time() - start_time) * 1000
        final_eval_reward = self.benchmark._evaluate_dev(
            agent,
            env_class,
            target_stage,
            seed=seed + 10_000,
            max_steps_by_stage=max_steps_by_stage,
        )
        final_eval_success = self.benchmark._evaluate_dev_success(
            agent,
            env_class,
            target_stage,
            seed=seed + 10_000,
            max_steps_by_stage=max_steps_by_stage,
        )
        transfer_reward = self.benchmark._evaluate_dev(
            agent,
            env_class,
            target_stage,
            seed=seed + 20_000,
            max_steps_by_stage=max_steps_by_stage,
        )

        return BenchmarkResult(
            method="fixed_stage_agent",
            stage=target_stage,
            episodes=total_episodes,
            total_steps=total_steps,
            avg_reward=final_eval_reward,
            success_rate=final_eval_success,
            sample_efficiency=total_steps,
            transfer_score=transfer_reward,
            training_time_ms=elapsed,
            reward_curve=reward_curve,
        )
