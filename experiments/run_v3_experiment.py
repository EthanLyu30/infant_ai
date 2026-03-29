"""
IAF v3 实验: 发展式学习 vs 端到端学习 (全面修正版)
=====================================================
相对 v2 的改进:
  1.  统计效力: 10 seeds (可配置), Welch t-test + Cohen's d + Bootstrap 95% CI
  2.  防灾难性遗忘: Reservoir Replay (每 batch 30% 旧阶段样本)
  3.  防灾难性遗忘: EWC (弹性权重巩固) — 阶段切换时计算 Fisher 信息矩阵
  4.  DevAgent 添加 target network (v2 缺失, 导致训练不稳定)
  5.  修复 Stage 0: 添加 goal (v2 中 Stage 0 无 goal, 评估永远 0%)
  6.  新增 Stage 5: 组合任务 (key + door barrier + goal, 真正需要多阶段技能)
  7.  3 实验条件: E2E / Dev-Naive / Dev-V3 (含消融)
  8.  全阶段评估: 训练结束后在所有阶段上评估 (检测保持度)
  9.  多维指标: 保持度 / 前向迁移 / 样本效率
  10. 命令行参数: --quick 快速测试 / --seeds N / --episodes N

运行:
  python experiments/run_v3_experiment.py                # 完整实验 (~1-3h GPU)
  python experiments/run_v3_experiment.py --quick        # 快速测试 (~10min)
  python experiments/run_v3_experiment.py --seeds 20     # 自定义 seeds
"""

import sys
import os
import time
import json
import copy
import random
import math
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional, Any
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:
    os.system(f"{sys.executable} -m pip install tqdm -q")
    from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from infant_ai.environments.grid_world import DevelopmentalGridWorld

# ═══════════════════════════════════════════════════════════════════
#  设备选择
# ═══════════════════════════════════════════════════════════════════

def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        mem = torch.cuda.get_device_properties(0).total_mem / 1e9
        print(f"[GPU] {name} ({mem:.1f} GB)")
        return dev
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[MPS] Apple Silicon GPU")
        return torch.device("mps")
    else:
        print("[CPU] 未检测到 GPU")
        return torch.device("cpu")

DEVICE = get_device()

# ═══════════════════════════════════════════════════════════════════
#  配置
# ═══════════════════════════════════════════════════════════════════

@dataclass
class ExperimentConfig:
    total_episodes: int = 3000
    num_seeds: int = 10
    max_steps_per_episode: int = 150

    grid_size: int = 8
    obs_dim: int = 300        # 5×5 视野 × 12 特征
    n_actions: int = 8
    hidden_dim: int = 256

    lr: float = 1e-3
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    epsilon_decay_fast: float = 0.99
    batch_size: int = 64
    replay_size: int = 30000
    target_update_freq: int = 50
    train_every: int = 2

    # 目标阶段 (5 = 组合任务, 4 = 兼容v2)
    target_stage: int = 5

    # 发展阶段 episode 分配 (仅 adaptive_staging=False 时使用)
    # 6 阶段 (S0-S5)
    dev_stage_episodes_6: List[int] = field(
        default_factory=lambda: [150, 150, 300, 300, 600, 1500]
    )
    # 5 阶段 (S0-S4)
    dev_stage_episodes_5: List[int] = field(
        default_factory=lambda: [225, 225, 375, 375, 1800]
    )

    epsilon_bump: float = 0.05
    no_bump_final_stage: bool = True
    curiosity_weight: float = 0.3

    # ── 防遗忘参数 ──
    reservoir_capacity: int = 8000   # Reservoir 缓冲区总容量
    reservoir_ratio: float = 0.3     # 每 batch 中 reservoir 样本比例
    ewc_lambda: float = 50.0         # EWC 惩罚系数 (v3.1: 500→50)
    ewc_fisher_samples: int = 50     # Fisher 信息矩阵计算的 batch 数

    # ── 自适应阶段切换 (v3.1 新增) ──
    adaptive_staging: bool = True         # 启用自适应阶段切换
    stage_promote_threshold: float = 0.6  # 成功率达到此阈值则晋级
    min_stage_episodes: int = 100         # 每阶段最少训练 episodes
    max_stage_episodes: int = 800         # 非末阶段最大 episodes (防卡住)

    eval_episodes: int = 50
    eval_epsilon: float = 0.02
    output_dir: str = "experiments/results"

    @property
    def dev_stage_episodes(self) -> List[int]:
        if self.target_stage >= 5:
            return self.dev_stage_episodes_6
        return self.dev_stage_episodes_5

    @property
    def n_stages(self) -> int:
        return len(self.dev_stage_episodes)

# ═══════════════════════════════════════════════════════════════════
#  观察编码 (与 v2 兼容)
# ═══════════════════════════════════════════════════════════════════

_ONEHOT = torch.zeros(9, 9, dtype=torch.float32)
for _i in range(9):
    _ONEHOT[_i, _i] = 1.0

_OFFSETS = [(dy, dx, dy / 2.0, dx / 2.0)
            for dy in range(-2, 3) for dx in range(-2, 3)]


def fast_obs(grid: np.ndarray, pos: Tuple[int, int]) -> torch.Tensor:
    h, w = grid.shape
    ay, ax = pos
    feat = torch.zeros(25, 12, dtype=torch.float32)
    idx = 0
    for dy, dx, ry, rx in _OFFSETS:
        y, x = int(ay + dy), int(ax + dx)
        if 0 <= y < h and 0 <= x < w:
            c = int(grid[y, x])
            if 0 <= c < 9:
                feat[idx, :9] = _ONEHOT[c]
            feat[idx, 9] = ry
            feat[idx, 10] = rx
            feat[idx, 11] = 1.0
        idx += 1
    return feat.view(-1).to(DEVICE)

# ═══════════════════════════════════════════════════════════════════
#  Replay Buffer (与 v2 相同)
# ═══════════════════════════════════════════════════════════════════

class ReplayBuffer:
    __slots__ = ["cap", "obs", "act", "rew", "nxt", "done", "pos", "full"]

    def __init__(self, capacity: int, obs_dim: int):
        self.cap = capacity
        self.obs = torch.zeros(capacity, obs_dim)
        self.nxt = torch.zeros(capacity, obs_dim)
        self.act = torch.zeros(capacity, dtype=torch.long)
        self.rew = torch.zeros(capacity)
        self.done = torch.zeros(capacity)
        self.pos = 0
        self.full = False

    def push(self, o, a, r, n, d):
        self.obs[self.pos] = o.cpu() if o.is_cuda else o
        self.nxt[self.pos] = n.cpu() if n.is_cuda else n
        self.act[self.pos] = a
        self.rew[self.pos] = r
        self.done[self.pos] = float(d)
        self.pos = (self.pos + 1) % self.cap
        if self.pos == 0:
            self.full = True

    def sample(self, bs):
        sz = self.cap if self.full else self.pos
        idx = torch.randint(0, sz, (bs,))
        return (self.obs[idx].to(DEVICE), self.act[idx].to(DEVICE),
                self.rew[idx].to(DEVICE), self.nxt[idx].to(DEVICE),
                self.done[idx].to(DEVICE))

    def __len__(self):
        return self.cap if self.full else self.pos

# ═══════════════════════════════════════════════════════════════════
#  Reservoir Buffer (新增: 防遗忘核心)
# ═══════════════════════════════════════════════════════════════════

class ReservoirBuffer:
    """
    Reservoir Sampling 缓冲区:
    固定容量, 从所有历史阶段中均匀采样保留, 用于持续混合训练。

    vs v2 的 replay_past(n=16): v2 每次阶段切换只注入 16 个旧样本到
    主 buffer, 几十个 episode 后就被冲刷。Reservoir 保证任何时刻都能
    从全部历史中采样。
    """
    def __init__(self, capacity: int, obs_dim: int):
        self.cap = capacity
        self.obs = torch.zeros(capacity, obs_dim)
        self.nxt = torch.zeros(capacity, obs_dim)
        self.act = torch.zeros(capacity, dtype=torch.long)
        self.rew = torch.zeros(capacity)
        self.done = torch.zeros(capacity)
        self.size = 0       # 当前存储量
        self.count = 0      # 总共见过的样本数

    def add(self, o, a, r, n, d):
        """Reservoir Sampling: 保证每个历史样本等概率被保留"""
        if self.size < self.cap:
            idx = self.size
            self.size += 1
        else:
            idx = random.randint(0, self.count)
            if idx >= self.cap:
                self.count += 1
                return  # 拒绝该样本
        self.obs[idx] = o.cpu() if isinstance(o, torch.Tensor) and o.is_cuda else o
        self.nxt[idx] = n.cpu() if isinstance(n, torch.Tensor) and n.is_cuda else n
        self.act[idx] = a
        self.rew[idx] = r
        self.done[idx] = float(d)
        self.count += 1

    def add_batch(self, buffer: ReplayBuffer, n_samples: int):
        """从 ReplayBuffer 批量采样添加到 Reservoir"""
        sz = buffer.cap if buffer.full else buffer.pos
        if sz == 0:
            return
        n_samples = min(n_samples, sz)
        indices = torch.randperm(sz)[:n_samples]
        for i in indices:
            self.add(buffer.obs[i], buffer.act[i].item(),
                     buffer.rew[i].item(), buffer.nxt[i],
                     buffer.done[i].item())

    def sample(self, bs):
        """随机采样"""
        if self.size == 0:
            return None
        bs = min(bs, self.size)
        idx = torch.randint(0, self.size, (bs,))
        return (self.obs[idx].to(DEVICE), self.act[idx].to(DEVICE),
                self.rew[idx].to(DEVICE), self.nxt[idx].to(DEVICE),
                self.done[idx].to(DEVICE))

    def __len__(self):
        return self.size

# ═══════════════════════════════════════════════════════════════════
#  Q-Network
# ═══════════════════════════════════════════════════════════════════

class QNet(nn.Module):
    def __init__(self, d_obs, n_act, h):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_obs, h), nn.ReLU(inplace=True),
            nn.Linear(h, h), nn.ReLU(inplace=True),
            nn.Linear(h, n_act),
        )

    def forward(self, x):
        return self.net(x)

# ═══════════════════════════════════════════════════════════════════
#  E2E DQN Agent (Baseline, 与 v2 相同)
# ═══════════════════════════════════════════════════════════════════

class DQNAgent:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.q = QNet(cfg.obs_dim, cfg.n_actions, cfg.hidden_dim).to(DEVICE)
        self.qt = QNet(cfg.obs_dim, cfg.n_actions, cfg.hidden_dim).to(DEVICE)
        self.qt.load_state_dict(self.q.state_dict())
        self.qt.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buf = ReplayBuffer(cfg.replay_size, cfg.obs_dim)
        self.epsilon = cfg.epsilon_start
        self.steps = 0
        self.current_stage = cfg.target_stage

    @torch.no_grad()
    def select_action(self, obs):
        if random.random() < self.epsilon:
            return random.randint(0, self.cfg.n_actions - 1)
        return self.q(obs.unsqueeze(0)).argmax(1).item()

    def train_step(self):
        if len(self.buf) < self.cfg.batch_size:
            return 0.0
        o, a, r, n, d = self.buf.sample(self.cfg.batch_size)
        qv = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            nq = self.qt(n).max(1).values
            tgt = r + self.cfg.gamma * nq * (1 - d)
        loss = F.smooth_l1_loss(qv, tgt)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 1.0)
        self.opt.step()
        self.steps += 1
        if self.steps % self.cfg.target_update_freq == 0:
            self.qt.load_state_dict(self.q.state_dict())
        return loss.item()

    def decay_epsilon(self):
        self.epsilon = max(self.cfg.epsilon_min,
                           self.epsilon * self.cfg.epsilon_decay)

    def compute_curiosity(self, obs, action, next_obs):
        return 0.0  # baseline 无好奇心

# ═══════════════════════════════════════════════════════════════════
#  Dev-Naive Agent (与 v2 相同, 用于对照)
# ═══════════════════════════════════════════════════════════════════

class DevAgentNaive:
    """
    v2 原始发展式智能体 (无 target network, 无 reservoir, 无 EWC)
    用于与 DevAgentV3 对照, 证明防遗忘机制的价值。
    """

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.current_stage = 0
        self.feat = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
        ).to(DEVICE)
        self.qh = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.hidden_dim, cfg.n_actions),
        ).to(DEVICE)
        self.fwd = nn.Sequential(
            nn.Linear(cfg.hidden_dim + cfg.n_actions, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        ).to(DEVICE)
        params = (list(self.feat.parameters()) +
                  list(self.qh.parameters()) +
                  list(self.fwd.parameters()))
        self.opt = torch.optim.Adam(params, lr=cfg.lr)
        self.buf = ReplayBuffer(cfg.replay_size, cfg.obs_dim)
        self.epsilon = cfg.epsilon_start
        self.steps = 0
        self.stage_exemplars: Dict[int, List] = {}

    @torch.no_grad()
    def select_action(self, obs):
        if random.random() < self.epsilon:
            return random.randint(0, self.cfg.n_actions - 1)
        f = self.feat(obs.unsqueeze(0))
        return self.qh(f).argmax(1).item()

    @torch.no_grad()
    def compute_curiosity(self, obs, action, next_obs):
        f = self.feat(obs.unsqueeze(0))
        nf = self.feat(next_obs.unsqueeze(0))
        ah = torch.zeros(1, self.cfg.n_actions, device=DEVICE)
        ah[0, action] = 1.0
        pred = self.fwd(torch.cat([f, ah], 1))
        return F.mse_loss(pred, nf).item()

    def train_step(self):
        if len(self.buf) < self.cfg.batch_size:
            return 0.0
        o, a, r, n, d = self.buf.sample(self.cfg.batch_size)
        f = self.feat(o)
        qv = self.qh(f).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            nq = self.qh(self.feat(n)).max(1).values  # 注意: 无 target net!
            tgt = r + self.cfg.gamma * nq * (1 - d)
        q_loss = F.smooth_l1_loss(qv, tgt)
        ah = F.one_hot(a, self.cfg.n_actions).float()
        pred = self.fwd(torch.cat([f.detach(), ah], 1))
        fwd_loss = F.mse_loss(pred, self.feat(n).detach())
        loss = q_loss + 0.5 * fwd_loss
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.feat.parameters()) +
            list(self.qh.parameters()) +
            list(self.fwd.parameters()), 1.0)
        self.opt.step()
        self.steps += 1
        return loss.item()

    def set_stage(self, stage: int):
        if stage == self.current_stage:
            return
        # v2 方式: 只保存 500 个 exemplar, 阶段切换时注入 16 个
        n_save = min(500, len(self.buf))
        if n_save > 0:
            sz = self.buf.cap if self.buf.full else self.buf.pos
            idx = torch.randperm(sz)[:n_save]
            self.stage_exemplars[self.current_stage] = [
                (self.buf.obs[i].clone(), self.buf.act[i].item(),
                 self.buf.rew[i].item(), self.buf.nxt[i].clone(),
                 self.buf.done[i].item()) for i in idx
            ]
        self.current_stage = stage
        if not (self.cfg.no_bump_final_stage and
                stage == self.cfg.n_stages - 1):
            self.epsilon = min(0.6, self.epsilon + self.cfg.epsilon_bump)

    def replay_past(self, n=16):
        for exemplars in self.stage_exemplars.values():
            if not exemplars:
                continue
            for _ in range(min(n, len(exemplars))):
                e = random.choice(exemplars)
                self.buf.push(e[0], e[1], e[2], e[3], bool(e[4]))

    def decay_epsilon(self):
        rate = (self.cfg.epsilon_decay_fast
                if self.current_stage == self.cfg.n_stages - 1
                else self.cfg.epsilon_decay)
        self.epsilon = max(self.cfg.epsilon_min, self.epsilon * rate)

# ═══════════════════════════════════════════════════════════════════
#  Dev-V3 Agent (核心改进)
# ═══════════════════════════════════════════════════════════════════

class DevAgentV3:
    """
    v3 发展式智能体 — 修复 v2 的全部问题:

    1. Target Network: v2 缺失 → 训练不稳定 (DQNAgent 有但 DevAgent 没有)
    2. Reservoir Replay: v2 每次阶段切换只注入 16 个旧样本 → 几十 ep 后被冲刷
       v3 持续混合: 每个 batch 中 30% 来自 Reservoir, 保证旧技能持续训练
    3. EWC (弹性权重巩固): 在阶段切换时计算 Fisher 信息矩阵, 惩罚偏离关键参数
    4. 阶段切换时 dump 1000 个样本到 Reservoir (vs v2 的 500 到 exemplar dict)
    """

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.current_stage = 0

        # ── 在线网络 ──
        self.feat = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
        ).to(DEVICE)
        self.qh = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.hidden_dim, cfg.n_actions),
        ).to(DEVICE)
        self.fwd = nn.Sequential(
            nn.Linear(cfg.hidden_dim + cfg.n_actions, cfg.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        ).to(DEVICE)

        # ── Target 网络 (fix #1: v2 缺失) ──
        self.feat_target = copy.deepcopy(self.feat)
        self.qh_target = copy.deepcopy(self.qh)
        for p in self.feat_target.parameters():
            p.requires_grad = False
        for p in self.qh_target.parameters():
            p.requires_grad = False

        # ── 优化器 ──
        self._train_params = (list(self.feat.parameters()) +
                              list(self.qh.parameters()) +
                              list(self.fwd.parameters()))
        self.opt = torch.optim.Adam(self._train_params, lr=cfg.lr)

        # ── 缓冲区 ──
        self.buf = ReplayBuffer(cfg.replay_size, cfg.obs_dim)
        self.reservoir = ReservoirBuffer(cfg.reservoir_capacity, cfg.obs_dim)

        # ── EWC (fix #3) ──
        self.ewc_snapshots: List[Tuple[Dict, Dict]] = []  # [(fisher, params), ...]

        # ── 探索 ──
        self.epsilon = cfg.epsilon_start
        self.steps = 0

    def _named_trainable_params(self) -> Dict[str, torch.Tensor]:
        params = {}
        for n, p in self.feat.named_parameters():
            params[f"feat.{n}"] = p
        for n, p in self.qh.named_parameters():
            params[f"qh.{n}"] = p
        for n, p in self.fwd.named_parameters():
            params[f"fwd.{n}"] = p
        return params

    def _update_targets(self):
        self.feat_target.load_state_dict(self.feat.state_dict())
        self.qh_target.load_state_dict(self.qh.state_dict())

    @torch.no_grad()
    def select_action(self, obs):
        if random.random() < self.epsilon:
            return random.randint(0, self.cfg.n_actions - 1)
        f = self.feat(obs.unsqueeze(0))
        return self.qh(f).argmax(1).item()

    @torch.no_grad()
    def compute_curiosity(self, obs, action, next_obs):
        f = self.feat(obs.unsqueeze(0))
        nf = self.feat(next_obs.unsqueeze(0))
        ah = torch.zeros(1, self.cfg.n_actions, device=DEVICE)
        ah[0, action] = 1.0
        pred = self.fwd(torch.cat([f, ah], 1))
        return F.mse_loss(pred, nf).item()

    def train_step(self):
        if len(self.buf) < self.cfg.batch_size:
            return 0.0

        # ── fix #2: 混合 batch (主 buffer + Reservoir) ──
        res_bs = 0
        if self.cfg.reservoir_ratio > 0 and len(self.reservoir) >= 32:
            res_bs = max(1, int(self.cfg.batch_size * self.cfg.reservoir_ratio))
        main_bs = self.cfg.batch_size - res_bs

        o, a, r, n, d = self.buf.sample(main_bs)

        if res_bs > 0:
            res = self.reservoir.sample(res_bs)
            if res is not None:
                o = torch.cat([o, res[0]])
                a = torch.cat([a, res[1]])
                r = torch.cat([r, res[2]])
                n = torch.cat([n, res[3]])
                d = torch.cat([d, res[4]])

        # ── Q-learning (使用 target network) ──
        f = self.feat(o)
        qv = self.qh(f).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            nf_t = self.feat_target(n)
            nq = self.qh_target(nf_t).max(1).values
            tgt = r + self.cfg.gamma * nq * (1 - d)
        q_loss = F.smooth_l1_loss(qv, tgt)

        # ── 前向预测模型 ──
        ah = F.one_hot(a, self.cfg.n_actions).float()
        with torch.no_grad():
            nf = self.feat(n)
        pred = self.fwd(torch.cat([f.detach(), ah], 1))
        fwd_loss = F.mse_loss(pred, nf)

        # ── EWC 惩罚 (fix #3) ──
        ewc_loss = self._ewc_penalty()

        loss = q_loss + 0.5 * fwd_loss + ewc_loss

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self._train_params, 1.0)
        self.opt.step()

        self.steps += 1
        if self.steps % self.cfg.target_update_freq == 0:
            self._update_targets()

        return loss.item()

    def _compute_ewc_fisher(self):
        """计算当前 buffer 上的对角 Fisher 信息矩阵"""
        if self.cfg.ewc_lambda <= 0 or len(self.buf) < self.cfg.batch_size:
            return

        params = self._named_trainable_params()
        fisher = {k: torch.zeros_like(p) for k, p in params.items()}

        n_batches = min(self.cfg.ewc_fisher_samples,
                        len(self.buf) // self.cfg.batch_size)
        if n_batches == 0:
            return

        for _ in range(n_batches):
            o, a, r, n_obs, d = self.buf.sample(self.cfg.batch_size)
            f = self.feat(o)
            qv = self.qh(f).gather(1, a.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                nf = self.feat_target(n_obs)
                nq = self.qh_target(nf).max(1).values
                tgt = r + self.cfg.gamma * nq * (1 - d)
            loss = F.smooth_l1_loss(qv, tgt)
            self.opt.zero_grad()
            loss.backward()

            for k, p in params.items():
                if p.grad is not None:
                    fisher[k] += p.grad.data ** 2

        for k in fisher:
            fisher[k] /= n_batches

        saved_params = {k: p.data.clone() for k, p in params.items()}
        self.ewc_snapshots.append((fisher, saved_params))

        # 只保留最近 3 个快照避免内存膨胀
        if len(self.ewc_snapshots) > 3:
            self.ewc_snapshots = self.ewc_snapshots[-3:]

    def _ewc_penalty(self) -> torch.Tensor:
        """累积 EWC 惩罚 (Progressive EWC)"""
        if not self.ewc_snapshots or self.cfg.ewc_lambda <= 0:
            return torch.tensor(0.0, device=DEVICE)

        params = self._named_trainable_params()
        penalty = torch.tensor(0.0, device=DEVICE)

        for fisher, saved in self.ewc_snapshots:
            for k, p in params.items():
                if k in fisher:
                    penalty = penalty + (fisher[k] * (p - saved[k]) ** 2).sum()

        return (self.cfg.ewc_lambda / len(self.ewc_snapshots)) * penalty

    def set_stage(self, stage: int):
        if stage == self.current_stage:
            return

        # 1. Dump 样本到 Reservoir (fix #2)
        self.reservoir.add_batch(self.buf, n_samples=1000)

        # 2. 计算 EWC Fisher (fix #3)
        self._compute_ewc_fisher()

        # 3. 更新 target network
        self._update_targets()

        self.current_stage = stage

        # 4. 温和的 epsilon bump
        if not (self.cfg.no_bump_final_stage and
                stage == self.cfg.n_stages - 1):
            self.epsilon = min(0.5, self.epsilon + self.cfg.epsilon_bump)

    def decay_epsilon(self):
        rate = (self.cfg.epsilon_decay_fast
                if self.current_stage == self.cfg.n_stages - 1
                else self.cfg.epsilon_decay)
        self.epsilon = max(self.cfg.epsilon_min, self.epsilon * rate)

# ═══════════════════════════════════════════════════════════════════
#  评估
# ═══════════════════════════════════════════════════════════════════

def evaluate_on_stage(agent, stage, cfg, seed, n_ep=None):
    n = n_ep or cfg.eval_episodes
    env = DevelopmentalGridWorld(cfg.grid_size, cfg.grid_size,
                                developmental_stage=stage,
                                max_steps=cfg.max_steps_per_episode,
                                seed=seed + 80000 + stage)
    old_eps = agent.epsilon
    agent.epsilon = cfg.eval_epsilon
    rewards, successes = [], []
    for _ in range(n):
        s = env.reset()
        obs = fast_obs(s.grid, s.agent_pos)
        ep_r, suc = 0.0, False
        for _ in range(cfg.max_steps_per_episode):
            a = agent.select_action(obs)
            ns, r, done, info = env.step(a)
            obs = fast_obs(ns.grid, ns.agent_pos)
            ep_r += r
            if info.get("reached_goal"):
                suc = True
            if done:
                break
        rewards.append(ep_r)
        successes.append(int(suc))
    agent.epsilon = old_eps
    return {"stage": stage,
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "success_rate": float(np.mean(successes))}

# ═══════════════════════════════════════════════════════════════════
#  训练循环
# ═══════════════════════════════════════════════════════════════════

def stage_for_ep(ep, stages):
    cum = 0
    for s, n_ep in enumerate(stages):
        cum += n_ep
        if ep < cum:
            return s
    return len(stages) - 1


def run_trial(mode: str, cfg: ExperimentConfig, seed: int, pbar):
    """
    mode: "e2e" | "dev_naive" | "dev_v3"
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    is_dev = mode.startswith("dev")

    # ── 创建 Agent ──
    if mode == "e2e":
        agent = DQNAgent(cfg)
        env = DevelopmentalGridWorld(cfg.grid_size, cfg.grid_size,
                                    cfg.target_stage,
                                    cfg.max_steps_per_episode, seed)
    elif mode == "dev_naive":
        agent = DevAgentNaive(cfg)
        env = DevelopmentalGridWorld(cfg.grid_size, cfg.grid_size, 0,
                                    cfg.max_steps_per_episode, seed)
    elif mode == "dev_v3":
        agent = DevAgentV3(cfg)
        env = DevelopmentalGridWorld(cfg.grid_size, cfg.grid_size, 0,
                                    cfg.max_steps_per_episode, seed)
    else:
        raise ValueError(f"未知模式: {mode}")

    hist_task_r, hist_cur_r, hist_suc = [], [], []
    stage_trans = []
    window = deque(maxlen=30)

    # 自适应阶段切换追踪
    stage_window = deque(maxlen=50)   # 当前阶段的成功率滑动窗口
    ep_in_stage = 0                    # 当前阶段已训练 episode 数

    for ep in range(cfg.total_episodes):
        if is_dev:
            if cfg.adaptive_staging:
                # ── 自适应: 当成功率达到阈值时自动晋级 ──
                if (agent.current_stage < cfg.target_stage and
                    ep_in_stage >= cfg.min_stage_episodes and
                    len(stage_window) >= 30):
                    recent_sr = float(np.mean(list(stage_window)[-30:]))
                    should_promote = (recent_sr >= cfg.stage_promote_threshold or
                                      ep_in_stage >= cfg.max_stage_episodes)
                    if should_promote:
                        next_stage = agent.current_stage + 1
                        agent.set_stage(next_stage)
                        env = DevelopmentalGridWorld(cfg.grid_size, cfg.grid_size,
                                                    next_stage, cfg.max_steps_per_episode,
                                                    seed + ep)
                        stage_trans.append((ep, next_stage))
                        if mode == "dev_naive":
                            agent.replay_past(16)
                        stage_window.clear()
                        ep_in_stage = 0
            else:
                # ── 固定分配 (回退模式) ──
                tgt = stage_for_ep(ep, cfg.dev_stage_episodes)
                if tgt != agent.current_stage:
                    agent.set_stage(tgt)
                    env = DevelopmentalGridWorld(cfg.grid_size, cfg.grid_size,
                                                tgt, cfg.max_steps_per_episode,
                                                seed + ep)
                    stage_trans.append((ep, tgt))
                    if mode == "dev_naive":
                        agent.replay_past(16)

        state = env.reset()
        obs = fast_obs(state.grid, state.agent_pos)
        task_r, cur_r = 0.0, 0.0
        success = False

        for step in range(cfg.max_steps_per_episode):
            action = agent.select_action(obs)
            ns, reward, done, info = env.step(action)
            next_obs = fast_obs(ns.grid, ns.agent_pos)
            task_r += reward

            c_bonus = 0.0
            if is_dev:
                c_bonus = agent.compute_curiosity(obs, action, next_obs)
                cur_r += c_bonus

            total_r = reward + cfg.curiosity_weight * c_bonus
            agent.buf.push(obs, action, total_r, next_obs, done)

            # Dev-V3: 同步写入 reservoir (持续填充)
            if mode == "dev_v3" and step % 5 == 0:
                agent.reservoir.add(obs, action, total_r, next_obs, done)

            if step % cfg.train_every == 0:
                agent.train_step()

            obs = next_obs
            if info.get("reached_goal"):
                success = True
            if done:
                break

        agent.decay_epsilon()
        hist_task_r.append(task_r)
        hist_cur_r.append(cur_r)
        hist_suc.append(int(success))
        window.append(task_r)

        # 更新自适应阶段追踪
        if is_dev:
            stage_window.append(int(success))
            ep_in_stage += 1

        avg = np.mean(window) if window else 0
        stg = f"S{agent.current_stage}" if is_dev else f"S{cfg.target_stage}"
        pbar.set_postfix({"R": f"{avg:.2f}", "ε": f"{agent.epsilon:.3f}",
                          "stg": stg}, refresh=True)
        pbar.update(1)

    # ── 全阶段评估 ──
    n_eval_stages = cfg.n_stages if is_dev else 1
    stage_evals = {}
    if is_dev:
        for s in range(cfg.n_stages):
            stage_evals[s] = evaluate_on_stage(agent, s, cfg, seed)
    # 所有 agent 都在目标阶段上评估
    stage_evals[cfg.target_stage] = evaluate_on_stage(
        agent, cfg.target_stage, cfg, seed)

    # ── 样本效率: 首次达到 80% 成功率的 episode ──
    sample_eff = cfg.total_episodes  # 默认: 从未达到
    window_size = 30
    for i in range(window_size, len(hist_suc)):
        wr = np.mean(hist_suc[i - window_size:i])
        if wr >= 0.8:
            sample_eff = i
            break

    return {
        "mode": mode, "seed": seed,
        "stage_evals": stage_evals,
        "final_eval": stage_evals[cfg.target_stage],
        "training": {
            "task_reward_last50": float(np.mean(hist_task_r[-50:])),
            "curiosity_reward_last50": float(np.mean(hist_cur_r[-50:])),
            "success_rate_last50": float(np.mean(hist_suc[-50:])),
            "total_episodes": cfg.total_episodes,
            "stage_transitions": stage_trans,
            "sample_efficiency_ep": sample_eff,
        },
        "curves": {
            "task_reward": hist_task_r,
            "success": hist_suc,
        },
    }

# ═══════════════════════════════════════════════════════════════════
#  统计分析
# ═══════════════════════════════════════════════════════════════════

def cohens_d(x, y):
    """计算 Cohen's d 效应量"""
    nx, ny = len(x), len(y)
    mx, my = np.mean(x), np.mean(y)
    sx, sy = np.std(x, ddof=1), np.std(y, ddof=1)
    pooled = np.sqrt(((nx - 1) * sx ** 2 + (ny - 1) * sy ** 2) / (nx + ny - 2))
    if pooled < 1e-10:
        return 0.0
    return (mx - my) / pooled


def bootstrap_ci(data, n_boot=10000, alpha=0.05):
    """Bootstrap 95% CI"""
    data = np.array(data)
    means = np.array([np.mean(np.random.choice(data, len(data), replace=True))
                      for _ in range(n_boot)])
    lo = np.percentile(means, 100 * alpha / 2)
    hi = np.percentile(means, 100 * (1 - alpha / 2))
    return float(lo), float(hi)


def compare_conditions(results_a, results_b, metric_fn, label_a, label_b):
    """统计比较两个条件"""
    vals_a = [metric_fn(r) for r in results_a]
    vals_b = [metric_fn(r) for r in results_b]

    stats = {
        f"{label_a}_mean": float(np.mean(vals_a)),
        f"{label_a}_std": float(np.std(vals_a)),
        f"{label_b}_mean": float(np.mean(vals_b)),
        f"{label_b}_std": float(np.std(vals_b)),
        "diff": float(np.mean(vals_b) - np.mean(vals_a)),
        "cohens_d": cohens_d(vals_b, vals_a),
    }

    # Welch's t-test
    try:
        from scipy.stats import ttest_ind
        t_stat, p_val = ttest_ind(vals_b, vals_a, equal_var=False)
        stats["t_stat"] = float(t_stat)
        stats["p_value"] = float(p_val)
        stats["significant"] = bool(p_val < 0.05)
    except ImportError:
        # 手工 Welch's t-test
        na, nb = len(vals_a), len(vals_b)
        ma, mb = np.mean(vals_a), np.mean(vals_b)
        sa, sb = np.var(vals_a, ddof=1), np.var(vals_b, ddof=1)
        se = np.sqrt(sa / na + sb / nb)
        if se > 1e-10:
            t_stat = (mb - ma) / se
            # 粗略 p 值估算 (使用正态近似)
            p_val = 2 * (1 - 0.5 * (1 + math.erf(abs(t_stat) / math.sqrt(2))))
        else:
            t_stat, p_val = 0.0, 1.0
        stats["t_stat"] = float(t_stat)
        stats["p_value"] = float(p_val)
        stats["significant"] = bool(p_val < 0.05)

    # Bootstrap CI for difference
    diff_vals = [b - a for a, b in zip(vals_a, vals_b)]
    if len(diff_vals) >= 3:
        ci_lo, ci_hi = bootstrap_ci(diff_vals)
        stats["diff_ci_95"] = [ci_lo, ci_hi]

    return stats

# ═══════════════════════════════════════════════════════════════════
#  学习曲线、保持度图
# ═══════════════════════════════════════════════════════════════════

def smooth(arr, w=20):
    if len(arr) < w:
        return arr
    return np.convolve(arr, np.ones(w) / w, mode='valid').tolist()


def plot_all(all_results, cfg, conditions):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [matplotlib 未安装, 跳过绘图]")
        return

    colors = {"e2e": "C0", "dev_naive": "C3", "dev_v3": "C2"}
    labels = {"e2e": "E2E DQN", "dev_naive": "Dev-Naive (v2)",
              "dev_v3": "Dev-V3 (ours)"}

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # ── 1. 任务奖励曲线 ──
    ax = axes[0, 0]
    for mode in conditions:
        if mode not in all_results:
            continue
        curves = [r["curves"]["task_reward"] for r in all_results[mode]]
        sm = [smooth(c, 30) for c in curves]
        ml = min(len(s) for s in sm)
        arr = np.array([s[:ml] for s in sm])
        m, s = arr.mean(0), arr.std(0) / max(np.sqrt(len(sm)), 1)
        x = np.arange(len(m))
        ax.plot(x, m, label=labels.get(mode, mode), color=colors.get(mode, "gray"))
        ax.fill_between(x, m - s, m + s, alpha=0.15, color=colors.get(mode, "gray"))
    ax.set_xlabel("Episode")
    ax.set_ylabel("Task Reward (smoothed, ±SE)")
    ax.set_title("Learning Curve: Task Reward")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── 2. 成功率曲线 ──
    ax = axes[0, 1]
    for mode in conditions:
        if mode not in all_results:
            continue
        curves = [r["curves"]["success"] for r in all_results[mode]]
        sm = [smooth(c, 30) for c in curves]
        ml = min(len(s) for s in sm)
        arr = np.array([s[:ml] for s in sm])
        m, s = arr.mean(0), arr.std(0) / max(np.sqrt(len(sm)), 1)
        x = np.arange(len(m))
        ax.plot(x, m, label=labels.get(mode, mode), color=colors.get(mode, "gray"))
        ax.fill_between(x, m - s, m + s, alpha=0.15, color=colors.get(mode, "gray"))
    ax.set_xlabel("Episode")
    ax.set_ylabel("Success Rate (smoothed, ±SE)")
    ax.set_title("Learning Curve: Success Rate")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── 3. 多阶段保持度 (关键图) ──
    ax = axes[1, 0]
    stage_labels = ["S0\nTrack", "S1\nPersist", "S2\nTool", "S3\nVocab",
                    "S4\nCausal", "S5\nComposite"]
    n_stages = cfg.n_stages
    bar_width = 0.25
    x_pos = np.arange(n_stages)

    for i, mode in enumerate(conditions):
        if mode not in all_results or mode == "e2e":
            continue
        results = all_results[mode]
        stage_sr = []
        for s in range(n_stages):
            rates = [r["stage_evals"][s]["success_rate"]
                     for r in results if s in r["stage_evals"]]
            stage_sr.append(np.mean(rates) if rates else 0)
        offset = (i - len(conditions) / 2 + 0.5) * bar_width
        ax.bar(x_pos + offset, stage_sr, bar_width,
               label=labels.get(mode, mode), color=colors.get(mode, "gray"))

    # E2E 只在目标阶段有评估
    if "e2e" in all_results:
        e2e_sr = np.mean([r["final_eval"]["success_rate"]
                          for r in all_results["e2e"]])
        ax.bar([cfg.target_stage + (len(conditions) / 2) * bar_width],
               [e2e_sr], bar_width, label=labels["e2e"], color=colors["e2e"])

    ax.set_xticks(range(n_stages))
    ax.set_xticklabels(stage_labels[:n_stages])
    ax.set_ylabel("Success Rate")
    ax.set_title("All-Stage Evaluation (Skill Retention)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    # ── 4. 样本效率对比 ──
    ax = axes[1, 1]
    eff_data = {}
    for mode in conditions:
        if mode not in all_results:
            continue
        effs = [r["training"]["sample_efficiency_ep"] for r in all_results[mode]]
        eff_data[mode] = effs
    if eff_data:
        positions = range(len(eff_data))
        bp = ax.boxplot(list(eff_data.values()), positions=list(positions),
                        widths=0.6, patch_artist=True)
        for i, (mode, patch) in enumerate(zip(eff_data.keys(), bp['boxes'])):
            patch.set_facecolor(colors.get(mode, "gray"))
            patch.set_alpha(0.6)
        ax.set_xticks(list(positions))
        ax.set_xticklabels([labels.get(m, m) for m in eff_data.keys()],
                           fontsize=9)
        ax.set_ylabel("Episodes to 80% success")
        ax.set_title("Sample Efficiency (lower is better)")
        ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    path = os.path.join(cfg.output_dir, "v3_results.png")
    fig.savefig(path, dpi=150)
    plt.close()
    print(f"\n  图表已保存到 {path}")

# ═══════════════════════════════════════════════════════════════════
#  主实验
# ═══════════════════════════════════════════════════════════════════

def run_experiment(cfg: ExperimentConfig, conditions: List[str]):
    seeds = list(range(42, 42 + cfg.num_seeds))

    cond_names = {"e2e": "端到端 DQN", "dev_naive": "Dev-Naive (v2)",
                  "dev_v3": "Dev-V3 (ours)"}

    print("=" * 70)
    print("  IAF 实验 v3: Developmental vs End-to-End")
    print("=" * 70)
    print(f"  设备:           {DEVICE}")
    print(f"  Episodes:       {cfg.total_episodes}")
    print(f"  Seeds:          {cfg.num_seeds}")
    print(f"  Grid:           {cfg.grid_size}×{cfg.grid_size}")
    print(f"  目标阶段:       Stage {cfg.target_stage}")
    print(f"  阶段分配:       {cfg.dev_stage_episodes}")
    print(f"  自适应阶段:     {'开启' if cfg.adaptive_staging else '关闭'} "
          f"(阈值={cfg.stage_promote_threshold}, 最小={cfg.min_stage_episodes}, "
          f"最大={cfg.max_stage_episodes})")
    print(f"  Hidden dim:     {cfg.hidden_dim}")
    print(f"  Reservoir:      {cfg.reservoir_capacity} (ratio={cfg.reservoir_ratio})")
    print(f"  EWC lambda:     {cfg.ewc_lambda}")
    print(f"  条件:           {[cond_names.get(c, c) for c in conditions]}")
    total_runs = len(conditions) * cfg.num_seeds
    total_eps = total_runs * cfg.total_episodes
    print(f"  总运行数:       {total_runs} ({total_eps:,} episodes)")
    est_hours = total_eps * 0.3 / 3600  # ~0.3s/ep on GPU
    print(f"  预估时间 (GPU): {est_hours:.1f}h")
    print("=" * 70)

    all_results: Dict[str, List] = {}
    start = time.time()

    for ci, cond in enumerate(conditions):
        cond_label = cond_names.get(cond, cond)
        print(f"\n[{ci + 1}/{len(conditions)}] {cond_label} "
              f"(target=S{cfg.target_stage}, {cfg.total_episodes} eps)")

        all_results[cond] = []
        for si, seed in enumerate(seeds):
            desc = f"  {cond} seed={seed} ({si + 1}/{len(seeds)})"
            pbar = tqdm(total=cfg.total_episodes, desc=desc, ncols=100,
                        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} "
                        "[{elapsed}<{remaining}] {postfix}")
            r = run_trial(cond, cfg, seed, pbar)
            pbar.close()
            all_results[cond].append(r)
            e = r["final_eval"]
            eff = r["training"]["sample_efficiency_ep"]
            print(f"    → S{cfg.target_stage}: success={e['success_rate']:.0%}, "
                  f"reward={e['mean_reward']:.3f}, "
                  f"eff={eff}ep")

    elapsed = time.time() - start

    # ═══ 结果分析 ═══
    print("\n" + "=" * 70)
    print("  实验结果 (v3)")
    print("=" * 70)

    for cond in conditions:
        results = all_results[cond]
        sucs = [r["final_eval"]["success_rate"] for r in results]
        rews = [r["final_eval"]["mean_reward"] for r in results]
        effs = [r["training"]["sample_efficiency_ep"] for r in results]
        ci_lo, ci_hi = bootstrap_ci(sucs) if len(sucs) >= 3 else (0, 0)
        label = cond_names.get(cond, cond)
        print(f"\n  {label} (Stage {cfg.target_stage}):")
        print(f"    成功率:   {np.mean(sucs):.1%} ± {np.std(sucs):.1%}  "
              f"[95% CI: {ci_lo:.1%}, {ci_hi:.1%}]")
        print(f"    奖励:     {np.mean(rews):.3f} ± {np.std(rews):.3f}")
        print(f"    样本效率: {np.mean(effs):.0f} ± {np.std(effs):.0f} eps")

    # ── 全阶段保持度 (仅 dev 条件) ──
    for cond in conditions:
        if not cond.startswith("dev"):
            continue
        results = all_results[cond]
        label = cond_names.get(cond, cond)
        print(f"\n  {label} 全阶段保持度:")
        for s in range(cfg.n_stages):
            rates = [r["stage_evals"][s]["success_rate"]
                     for r in results if s in r["stage_evals"]]
            if rates:
                print(f"    Stage {s}: {np.mean(rates):.1%} ± {np.std(rates):.1%}")

    # ── 统计检验 ──
    print(f"\n  ── 统计检验 ──")
    metric_fn = lambda r: r["final_eval"]["success_rate"]

    for cond in conditions:
        if cond == "e2e":
            continue
        label = cond_names.get(cond, cond)
        stats = compare_conditions(all_results["e2e"], all_results[cond],
                                   metric_fn, "E2E", cond)
        d = stats["cohens_d"]
        p = stats["p_value"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        d_label = ("negligible" if abs(d) < 0.2 else
                   "small" if abs(d) < 0.5 else
                   "medium" if abs(d) < 0.8 else "large")
        print(f"\n  {label} vs E2E:")
        print(f"    差值:     {stats['diff']:+.3f}")
        print(f"    Cohen's d: {d:.3f} ({d_label})")
        print(f"    t={stats['t_stat']:.3f}, p={p:.4f} {sig}")
        if "diff_ci_95" in stats:
            print(f"    差值 95% CI: [{stats['diff_ci_95'][0]:.3f}, "
                  f"{stats['diff_ci_95'][1]:.3f}]")

    # ── Dev-V3 vs Dev-Naive (如果两者都运行了) ──
    if "dev_v3" in all_results and "dev_naive" in all_results:
        print(f"\n  Dev-V3 vs Dev-Naive (防遗忘消融):")
        stats = compare_conditions(all_results["dev_naive"], all_results["dev_v3"],
                                   metric_fn, "Naive", "V3")
        d = stats["cohens_d"]
        p = stats["p_value"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"    差值:     {stats['diff']:+.3f}")
        print(f"    Cohen's d: {d:.3f}")
        print(f"    t={stats['t_stat']:.3f}, p={p:.4f} {sig}")

        # 保持度对比
        print(f"\n  保持度对比 (Stage 0-{cfg.n_stages - 2} 旧阶段均值):")
        for cond in ["dev_naive", "dev_v3"]:
            results = all_results[cond]
            old_stage_rates = []
            for s in range(cfg.n_stages - 1):  # 除了最后一个阶段
                rates = [r["stage_evals"][s]["success_rate"]
                         for r in results if s in r["stage_evals"]]
                if rates:
                    old_stage_rates.append(np.mean(rates))
            retention = np.mean(old_stage_rates) if old_stage_rates else 0
            label = cond_names.get(cond, cond)
            print(f"    {label}: {retention:.1%}")

    print(f"\n  总时间: {elapsed:.1f}s ({elapsed / 60:.1f}min)")
    print("=" * 70)

    # ── 绘图 ──
    plot_all(all_results, cfg, conditions)

    # ── 保存 ──
    os.makedirs(cfg.output_dir, exist_ok=True)
    out_file = os.path.join(cfg.output_dir, "v3_experiment_results.json")

    save = {
        "version": "v3",
        "config": {
            "total_episodes": cfg.total_episodes,
            "num_seeds": cfg.num_seeds,
            "grid_size": cfg.grid_size,
            "target_stage": cfg.target_stage,
            "max_steps": cfg.max_steps_per_episode,
            "hidden_dim": cfg.hidden_dim,
            "batch_size": cfg.batch_size,
            "dev_stage_episodes": cfg.dev_stage_episodes,
            "epsilon_bump": cfg.epsilon_bump,
            "epsilon_decay": cfg.epsilon_decay,
            "curiosity_weight": cfg.curiosity_weight,
            "replay_size": cfg.replay_size,
            "reservoir_capacity": cfg.reservoir_capacity,
            "reservoir_ratio": cfg.reservoir_ratio,
            "ewc_lambda": cfg.ewc_lambda,
            "adaptive_staging": cfg.adaptive_staging,
            "stage_promote_threshold": cfg.stage_promote_threshold,
            "min_stage_episodes": cfg.min_stage_episodes,
            "max_stage_episodes": cfg.max_stage_episodes,
            "device": str(DEVICE),
        },
        "conditions": conditions,
        "elapsed_seconds": elapsed,
        "results": {},
    }
    for mode in conditions:
        save["results"][mode] = []
        for r in all_results[mode]:
            entry = {
                "seed": r["seed"],
                "final_eval": r["final_eval"],
                "stage_evals": {str(k): v for k, v in r["stage_evals"].items()},
                "training": r["training"],
                "curves_sampled": {
                    "task_reward": r["curves"]["task_reward"][::10],
                    "success": r["curves"]["success"][::10],
                },
            }
            save["results"][mode].append(entry)

    # 统计检验结果
    save["statistics"] = {}
    for cond in conditions:
        if cond == "e2e":
            continue
        save["statistics"][f"{cond}_vs_e2e"] = compare_conditions(
            all_results["e2e"], all_results[cond], metric_fn, "E2E", cond)
    if "dev_v3" in all_results and "dev_naive" in all_results:
        save["statistics"]["dev_v3_vs_dev_naive"] = compare_conditions(
            all_results["dev_naive"], all_results["dev_v3"], metric_fn,
            "Naive", "V3")

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(save, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存到 {out_file}")

    return all_results

# ═══════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="IAF v3 实验")
    parser.add_argument("--seeds", type=int, default=10,
                        help="随机种子数 (默认 10)")
    parser.add_argument("--episodes", type=int, default=3000,
                        help="每次运行的 episodes 数 (默认 3000)")
    parser.add_argument("--grid", type=int, default=8,
                        help="Grid 大小 (默认 8)")
    parser.add_argument("--target", type=int, default=5,
                        help="目标阶段 (4=兼容v2, 5=组合任务)")
    parser.add_argument("--hidden", type=int, default=256,
                        help="隐层维度 (默认 256)")
    parser.add_argument("--reservoir", type=int, default=5000,
                        help="Reservoir 容量")
    parser.add_argument("--ewc", type=float, default=50.0,
                        help="EWC lambda")
    parser.add_argument("--conditions", nargs="+",
                        default=["e2e", "dev_naive", "dev_v3"],
                        help="实验条件")
    parser.add_argument("--no-adaptive", action="store_true",
                        help="禁用自适应阶段切换 (使用固定分配)")
    parser.add_argument("--promote-threshold", type=float, default=0.6,
                        help="阶段晋级成功率阈值 (默认 0.6)")
    parser.add_argument("--quick", action="store_true",
                        help="快速测试 (3 seeds, 500 eps, 2 条件)")
    parser.add_argument("--medium", action="store_true",
                        help="中等规模 (5 seeds, 1000 eps)")
    args = parser.parse_args()

    cfg = ExperimentConfig()

    if args.quick:
        cfg.num_seeds = args.seeds if args.seeds != 10 else 3
        cfg.total_episodes = args.episodes if args.episodes != 3000 else 500
        total = cfg.total_episodes
        cfg.dev_stage_episodes_6 = [
            int(total * r) for r in [0.05, 0.05, 0.10, 0.10, 0.20, 0.50]
        ]
        cfg.dev_stage_episodes_5 = [
            int(total * r) for r in [0.075, 0.075, 0.125, 0.125, 0.60]
        ]
        cfg.dev_stage_episodes_6[-1] = total - sum(cfg.dev_stage_episodes_6[:-1])
        cfg.dev_stage_episodes_5[-1] = total - sum(cfg.dev_stage_episodes_5[:-1])
        conditions = ["e2e", "dev_v3"]
    elif args.medium:
        cfg.num_seeds = 5
        cfg.total_episodes = 1000
        cfg.dev_stage_episodes_6 = [50, 50, 100, 100, 200, 500]
        cfg.dev_stage_episodes_5 = [75, 75, 125, 125, 600]
        conditions = args.conditions
    else:
        cfg.num_seeds = args.seeds
        cfg.total_episodes = args.episodes
        # 按比例缩放阶段分配
        total = args.episodes
        cfg.dev_stage_episodes_6 = [
            int(total * r) for r in [0.05, 0.05, 0.10, 0.10, 0.20, 0.50]
        ]
        cfg.dev_stage_episodes_5 = [
            int(total * r) for r in [0.075, 0.075, 0.125, 0.125, 0.60]
        ]
        # 修正舍入误差
        cfg.dev_stage_episodes_6[-1] = total - sum(cfg.dev_stage_episodes_6[:-1])
        cfg.dev_stage_episodes_5[-1] = total - sum(cfg.dev_stage_episodes_5[:-1])
        conditions = args.conditions

    cfg.grid_size = args.grid
    cfg.target_stage = args.target
    cfg.hidden_dim = args.hidden
    cfg.reservoir_capacity = args.reservoir
    cfg.ewc_lambda = args.ewc
    cfg.adaptive_staging = not args.no_adaptive
    cfg.stage_promote_threshold = args.promote_threshold

    run_experiment(cfg, conditions)
