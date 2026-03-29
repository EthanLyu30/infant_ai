"""
对比实验: 发展路径 vs 端到端训练 (Benchmark Comparison)
=========================================================
回应"最大的风险：停留在纸面"批评。

本实验在 2D DevelopmentalGridWorld 上对比两种训练范式:

  A) 发展路径 (Developmental): IAF 框架, 按 stage 0→1→2→3→4 逐步解锁
  B) 端到端 (End-to-End): 标准 DQN/PPO, 从 stage 4 直接训练

评估指标:
  1. 样本效率: 达到相同性能所需的交互步数
  2. 零次迁移: 在未见过的环境变体上的表现
  3. 五维理解力: 综合得分
  4. 鲁棒性: 环境扰动后的性能保持

预期结论:
  如果"发展路径"优于"端到端", 则至少说明当前最小原型支持以下假设:
  "发展式课程 + 结构化归纳偏置 有机会优于直接学习复杂任务"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
import time
import json


@dataclass
class BenchmarkResult:
    """单次实验结果"""
    method: str                      # "developmental" 或 "end_to_end"
    stage: int
    episodes: int
    total_steps: int
    avg_reward: float
    success_rate: float
    sample_efficiency: float          # 达到 threshold 性能所需的步数
    transfer_score: float             # 在新布局上的表现
    training_time_ms: float
    reward_curve: List[float] = field(default_factory=list)


class SimpleEndToEndAgent(nn.Module):
    """
    端到端 Baseline: 标准 DQN 风格智能体。
    用于与 IAF 发展路径进行公平对比。

    特意不包含任何 IAF 模块 (无先验、无因果、无情感调制)。
    纯粹的状态→动作映射。
    """

    def __init__(self, obs_dim: int = 300, n_actions: int = 8, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        self.epsilon = 1.0
        self.epsilon_decay = 0.995
        self.epsilon_min = 0.05

        # 经验回放
        self.memory: List[Tuple] = []
        self.memory_size = 10000
        self.batch_size = 32
        self.gamma = 0.99

    def select_action(self, state_tensor: torch.Tensor) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(0, self.net[-1].out_features)
        with torch.no_grad():
            q_values = self.net(state_tensor.flatten().unsqueeze(0))
            return q_values.argmax(dim=-1).item()

    def store_transition(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)

    def update(self):
        if len(self.memory) < self.batch_size:
            return 0.0

        indices = np.random.choice(len(self.memory), self.batch_size, replace=False)
        batch = [self.memory[i] for i in indices]

        states = torch.stack([b[0].flatten() for b in batch])
        actions = torch.tensor([b[1] for b in batch], dtype=torch.long)
        rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        next_states = torch.stack([b[3].flatten() for b in batch])
        dones = torch.tensor([b[4] for b in batch], dtype=torch.float32)

        # DQN 更新
        current_q = self.net(states).gather(1, actions.unsqueeze(1)).squeeze()
        with torch.no_grad():
            next_q = self.net(next_states).max(dim=1).values
            target_q = rewards + self.gamma * next_q * (1 - dones)

        loss = F.mse_loss(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return loss.item()


class DevelopmentalBenchmark:
    """
    对比基准: 发展路径 vs 端到端。

    实验设计:
      1. 两种方法在相同任务上训练相同总步数
      2. 发展路径: stage 0 → 1 → 2 → 3 → 4, 每阶段递增步数
      3. 端到端: 直接在 stage 4 全程训练
      4. 在多个指标上比较
    """

    def __init__(
        self,
        total_episodes: int = 200,
        eval_interval: int = 20,
        eval_episodes: int = 5,
        default_max_steps: int = 100,
    ):
        self.total_episodes = total_episodes
        self.eval_interval = eval_interval
        self.eval_episodes = eval_episodes
        self.default_max_steps = default_max_steps

    def _set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    def _resolve_max_steps(self, stage: int, max_steps_by_stage: Optional[Dict[int, int]] = None) -> int:
        max_steps_by_stage = max_steps_by_stage or {}
        return int(max_steps_by_stage.get(stage, 140 if stage >= 5 else self.default_max_steps))

    def _normalize_stage_schedule(
        self,
        stage_episodes: Optional[List[int]] = None,
        stage_schedule: Optional[List[Tuple[int, int]]] = None,
    ) -> List[Tuple[int, int]]:
        if stage_schedule is not None:
            return [(int(stage), int(episodes)) for stage, episodes in stage_schedule]

        if stage_episodes is None:
            stage_episodes = [20, 30, 40, 50, 60]

        return [(stage, int(episodes)) for stage, episodes in enumerate(stage_episodes)]

    def run_end_to_end(
        self,
        env_class,
        target_stage: int = 4,
        seed: int = 0,
        total_episodes: Optional[int] = None,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
    ) -> BenchmarkResult:
        """
        端到端训练: 直接在最终阶段训练。
        """
        from ..environments.grid_world import DevelopmentalGridWorld

        self._set_seed(seed)
        total_episodes = total_episodes or self.total_episodes
        env = env_class(
            developmental_stage=target_stage,
            max_steps=self._resolve_max_steps(target_stage, max_steps_by_stage),
            seed=seed,
        )
        agent = SimpleEndToEndAgent(obs_dim=300, n_actions=8)

        reward_curve = []
        total_steps = 0
        start_time = time.time()

        for ep in range(total_episodes):
            state = env.reset()
            state_tensor = state.to_tensor()
            done = False

            while not done:
                action = agent.select_action(state_tensor)
                next_state, reward, done, info = env.step(action)
                next_tensor = next_state.to_tensor()

                agent.store_transition(state_tensor, action, reward, next_tensor, done)
                agent.update()

                state_tensor = next_tensor
                total_steps += 1

            if (ep + 1) % self.eval_interval == 0:
                eval_reward = self._evaluate_e2e(
                    agent,
                    env_class,
                    target_stage,
                    seed=seed + 5_000 + ep,
                    max_steps_by_stage=max_steps_by_stage,
                )
                reward_curve.append(eval_reward)

        elapsed = (time.time() - start_time) * 1000

        final_eval_reward = self._evaluate_e2e(
            agent,
            env_class,
            target_stage,
            seed=seed + 10_000,
            max_steps_by_stage=max_steps_by_stage,
        )
        final_eval_success = self._evaluate_e2e_success(
            agent,
            env_class,
            target_stage,
            seed=seed + 10_000,
            max_steps_by_stage=max_steps_by_stage,
        )
        transfer_reward = self._evaluate_e2e(
            agent,
            env_class,
            target_stage,
            seed=seed + 20_000,
            max_steps_by_stage=max_steps_by_stage,
        )

        return BenchmarkResult(
            method="end_to_end",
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

    def run_developmental(
        self,
        env_class,
        agent,
        stage_episodes: Optional[List[int]] = None,
        stage_schedule: Optional[List[Tuple[int, int]]] = None,
        seed: int = 0,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
    ) -> BenchmarkResult:
        """
        发展路径训练: 按阶段递进。
        """
        from ..environments.grid_world import DevelopmentalGridWorld

        self._set_seed(seed)
        normalized_schedule = self._normalize_stage_schedule(
            stage_episodes=stage_episodes,
            stage_schedule=stage_schedule,
        )
        final_stage = normalized_schedule[-1][0]

        reward_curve = []
        total_steps = 0
        total_eps = 0
        start_time = time.time()

        for stage, n_eps in normalized_schedule:
            env = env_class(
                developmental_stage=stage,
                max_steps=self._resolve_max_steps(stage, max_steps_by_stage),
                seed=seed * 100 + stage,
            )
            if hasattr(agent, "set_stage"):
                agent.set_stage(stage)

            for ep in range(n_eps):
                state = env.reset()
                agent.observe(state)
                done = False

                while not done:
                    action_dict = agent.act(state)
                    action_idx = self._action_dict_to_idx(action_dict)

                    next_state, reward, done, info = env.step(action_idx)

                    if getattr(agent, "supports_grid_state", False):
                        agent.learn(state, action_idx, next_state, reward, done=done, info=info)
                    else:
                        s_t = state.to_tensor().flatten()[:64]
                        a_t = torch.zeros(32)
                        a_t[action_idx % 32] = 1.0
                        ns_t = next_state.to_tensor().flatten()[:64]

                        if s_t.shape[0] < 64:
                            s_t = F.pad(s_t, (0, 64 - s_t.shape[0]))
                        if ns_t.shape[0] < 64:
                            ns_t = F.pad(ns_t, (0, 64 - ns_t.shape[0]))

                        agent.learn(s_t, a_t, ns_t, reward)
                    agent.observe(next_state)

                    state = next_state
                    total_steps += 1

                total_eps += 1

                if total_eps % self.eval_interval == 0:
                    eval_reward = self._evaluate_dev(
                        agent,
                        env_class,
                        final_stage,
                        seed=seed + 5_000 + total_eps,
                        max_steps_by_stage=max_steps_by_stage,
                    )
                    reward_curve.append(eval_reward)

                if hasattr(agent, "on_episode_end"):
                    agent.on_episode_end()

        elapsed = (time.time() - start_time) * 1000

        final_eval_reward = self._evaluate_dev(
            agent,
            env_class,
            final_stage,
            seed=seed + 10_000,
            max_steps_by_stage=max_steps_by_stage,
        )
        final_eval_success = self._evaluate_dev_success(
            agent,
            env_class,
            final_stage,
            seed=seed + 10_000,
            max_steps_by_stage=max_steps_by_stage,
        )
        transfer_reward = self._evaluate_dev(
            agent,
            env_class,
            final_stage,
            seed=seed + 20_000,
            max_steps_by_stage=max_steps_by_stage,
        )

        return BenchmarkResult(
            method="developmental",
            stage=final_stage,
            episodes=total_eps,
            total_steps=total_steps,
            avg_reward=final_eval_reward,
            success_rate=final_eval_success,
            sample_efficiency=total_steps,
            transfer_score=transfer_reward,
            training_time_ms=elapsed,
            reward_curve=reward_curve,
        )

    def _evaluate_e2e(
        self,
        agent,
        env_class,
        stage,
        seed=None,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
    ) -> float:
        avg_reward, _ = self._evaluate_e2e_metrics(
            agent,
            env_class,
            stage,
            seed=seed,
            max_steps_by_stage=max_steps_by_stage,
        )
        return avg_reward

    def _evaluate_e2e_success(
        self,
        agent,
        env_class,
        stage,
        seed=None,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
    ) -> float:
        _, success_rate = self._evaluate_e2e_metrics(
            agent,
            env_class,
            stage,
            seed=seed,
            max_steps_by_stage=max_steps_by_stage,
        )
        return success_rate

    def _evaluate_e2e_metrics(
        self,
        agent,
        env_class,
        stage,
        seed=None,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
    ) -> Tuple[float, float]:
        env = env_class(
            developmental_stage=stage,
            max_steps=self._resolve_max_steps(stage, max_steps_by_stage),
            seed=seed,
        )
        total_r = 0.0
        success_count = 0
        epsilon = getattr(agent, "epsilon", None)
        if epsilon is not None:
            agent.epsilon = 0.0

        try:
            for _ in range(self.eval_episodes):
                state = env.reset()
                done = False
                episode_reward = 0.0
                reached_goal = False
                while not done:
                    action = agent.select_action(state.to_tensor())
                    state, r, done, info = env.step(action)
                    reached_goal = reached_goal or bool(info.get("reached_goal"))
                    episode_reward += r
                total_r += episode_reward
                if reached_goal or episode_reward > 0.9:
                    success_count += 1
        finally:
            if epsilon is not None:
                agent.epsilon = epsilon

        return total_r / max(self.eval_episodes, 1), success_count / max(self.eval_episodes, 1)

    def _evaluate_dev(
        self,
        agent,
        env_class,
        stage,
        seed=None,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
    ) -> float:
        avg_reward, _ = self._evaluate_dev_metrics(
            agent,
            env_class,
            stage,
            seed=seed,
            max_steps_by_stage=max_steps_by_stage,
        )
        return avg_reward

    def _evaluate_dev_success(
        self,
        agent,
        env_class,
        stage,
        seed=None,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
    ) -> float:
        _, success_rate = self._evaluate_dev_metrics(
            agent,
            env_class,
            stage,
            seed=seed,
            max_steps_by_stage=max_steps_by_stage,
        )
        return success_rate

    def _evaluate_dev_metrics(
        self,
        agent,
        env_class,
        stage,
        seed=None,
        max_steps_by_stage: Optional[Dict[int, int]] = None,
    ) -> Tuple[float, float]:
        env = env_class(
            developmental_stage=stage,
            max_steps=self._resolve_max_steps(stage, max_steps_by_stage),
            seed=seed,
        )
        if hasattr(agent, "set_stage"):
            agent.set_stage(stage)

        total_r = 0.0
        success_count = 0
        exploration_rate = getattr(agent, "exploration_rate", None)
        if exploration_rate is not None:
            agent.exploration_rate = 0.0

        try:
            for _ in range(self.eval_episodes):
                state = env.reset()
                agent.observe(state)
                done = False
                episode_reward = 0.0
                reached_goal = False
                while not done:
                    action_dict = agent.act(state)
                    action_idx = self._action_dict_to_idx(action_dict)
                    state, r, done, info = env.step(action_idx)
                    reached_goal = reached_goal or bool(info.get("reached_goal"))
                    agent.observe(state)
                    episode_reward += r
                total_r += episode_reward
                if reached_goal or episode_reward > 0.9:
                    success_count += 1
        finally:
            if exploration_rate is not None:
                agent.exploration_rate = exploration_rate

        return total_r / max(self.eval_episodes, 1), success_count / max(self.eval_episodes, 1)

    def _action_dict_to_idx(self, action_dict: Dict) -> int:
        if "action_idx" in action_dict:
            return int(action_dict["action_idx"])

        force = action_dict.get("force", [0, 0, 0])
        if isinstance(force, list) and len(force) >= 2:
            if abs(force[0]) > abs(force[1]):
                return 4 if force[0] > 0 else 3
            if abs(force[1]) > 0:
                return 2 if force[1] > 0 else 1
        return np.random.randint(1, 5)

    def compare(self, dev_result: BenchmarkResult, e2e_result: BenchmarkResult) -> Dict:
        """生成对比报告"""
        return {
            "developmental": {
                "avg_reward": dev_result.avg_reward,
                "success_rate": dev_result.success_rate,
                "total_steps": dev_result.total_steps,
                "transfer_score": dev_result.transfer_score,
                "training_time_ms": dev_result.training_time_ms,
            },
            "end_to_end": {
                "avg_reward": e2e_result.avg_reward,
                "success_rate": e2e_result.success_rate,
                "total_steps": e2e_result.total_steps,
                "transfer_score": e2e_result.transfer_score,
                "training_time_ms": e2e_result.training_time_ms,
            },
            "comparison": {
                "reward_advantage": dev_result.avg_reward - e2e_result.avg_reward,
                "success_rate_advantage": dev_result.success_rate - e2e_result.success_rate,
                "transfer_advantage": dev_result.transfer_score - e2e_result.transfer_score,
                "steps_ratio": e2e_result.total_steps / max(dev_result.total_steps, 1),
            },
        }

    def generate_report(
        self, dev_result: BenchmarkResult, e2e_result: BenchmarkResult
    ) -> str:
        """生成可读的对比报告"""
        comp = self.compare(dev_result, e2e_result)

        lines = [
            "=" * 65,
            "  对比实验: 发展路径 vs 端到端训练",
            "=" * 65, "",
            f"  {'指标':<20} {'发展路径':>12} {'端到端':>12} {'差异':>12}",
            "-" * 65,
            f"  {'平均奖励':<20} {dev_result.avg_reward:>12.3f} {e2e_result.avg_reward:>12.3f} {comp['comparison']['reward_advantage']:>+12.3f}",
            f"  {'成功率':<20} {dev_result.success_rate:>11.1%} {e2e_result.success_rate:>11.1%} {comp['comparison']['success_rate_advantage']:>+11.1%}",
            f"  {'总步数':<20} {dev_result.total_steps:>12,} {e2e_result.total_steps:>12,} {comp['comparison']['steps_ratio']:>11.2f}x",
            f"  {'迁移得分':<20} {dev_result.transfer_score:>12.3f} {e2e_result.transfer_score:>12.3f} {comp['comparison']['transfer_advantage']:>+12.3f}",
            f"  {'训练时间(ms)':<20} {dev_result.training_time_ms:>12,.0f} {e2e_result.training_time_ms:>12,.0f}",
            "", "-" * 65, "",
        ]

        # 判断结论
        dev_wins = sum([
            comp['comparison']['reward_advantage'] > 0,
            comp['comparison']['success_rate_advantage'] > 0,
            comp['comparison']['transfer_advantage'] > 0,
        ])

        if dev_wins >= 2:
            lines.append("  结论: ✓ 在当前最小原型中, 发展路径在多数指标上优于端到端")
        elif dev_wins == 1:
            lines.append("  结论: ≈ 在当前最小原型中, 两种方法各有优势")
        else:
            lines.append("  结论: ✗ 在当前最小原型中, 端到端表现更好, 需要调整实验设计")

        lines.append("=" * 65)
        return "\n".join(lines)
