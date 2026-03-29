"""
Paper-facing agent for:
Developmental Affordance Curriculum for Object-Centric Causal Transfer.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import random

from ..environments.grid_world import Action, CellType, DevelopmentalGridWorld, GridState
from ..learning.curriculum import CurriculumController, DevelopmentalStage


@dataclass
class AffordanceStat:
    uses: int = 0
    reward_sum: float = 0.0
    successes: int = 0

    @property
    def mean_reward(self) -> float:
        return 0.0 if self.uses == 0 else self.reward_sum / self.uses

    @property
    def success_rate(self) -> float:
        return 0.0 if self.uses == 0 else self.successes / self.uses


class DevelopmentalAffordanceAgent:
    """
    Lightweight agent used by the paper experiments.

    Important design choice:
    this class exposes toggles for curriculum, object-centric state, and
    affordance memory so the same code path can be reused in ablations.
    """

    supports_grid_state = True

    ACTION_TO_FORCE = {
        Action.UP: [-1.0, 0.0, 0.0],
        Action.DOWN: [1.0, 0.0, 0.0],
        Action.LEFT: [0.0, -1.0, 0.0],
        Action.RIGHT: [0.0, 1.0, 0.0],
        Action.PUSH: [0.0, 0.0, 1.0],
        Action.PICK: [0.0, 0.0, 0.5],
        Action.DROP: [0.0, 0.0, -0.5],
        Action.NOOP: [0.0, 0.0, 0.0],
    }

    DIRECTION_TO_ACTION = {
        (-1, 0): Action.UP,
        (1, 0): Action.DOWN,
        (0, -1): Action.LEFT,
        (0, 1): Action.RIGHT,
    }

    def __init__(
        self,
        exploration_rate: float = 0.20,
        exploration_decay: float = 0.995,
        min_exploration: float = 0.02,
        rng_seed: int = 0,
        curriculum_enabled: bool = True,
        curriculum_mode: str = "causal",
        object_centric_enabled: bool = True,
        affordance_memory_enabled: bool = True,
        fixed_stage: Optional[int] = None,
    ):
        self.curriculum = CurriculumController()
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration = min_exploration
        self.rng = random.Random(rng_seed)

        if not curriculum_enabled:
            curriculum_mode = "none"
        if curriculum_mode not in {"causal", "standard", "none"}:
            raise ValueError("curriculum_mode must be one of: causal, standard, none")

        self.curriculum_enabled = curriculum_enabled
        self.curriculum_mode = curriculum_mode
        self.object_centric_enabled = object_centric_enabled
        self.affordance_memory_enabled = affordance_memory_enabled
        self.fixed_stage = fixed_stage

        self.stage = fixed_stage if fixed_stage is not None else self.curriculum.current_stage.value
        self.last_observation: Optional[Dict] = None
        self.last_action: Optional[int] = None
        self.total_steps = 0
        self.total_episodes = 0
        self.goal_successes = 0

        self.object_memory: Dict[str, Tuple[int, int]] = {}
        self.affordance_memory: Dict[Tuple[int, int], AffordanceStat] = defaultdict(AffordanceStat)
        self._episode_flags = {
            "inspected_ball": False,
            "picked_key": False,
            "opened_door": False,
            "pushed_box": False,
        }

    @property
    def developmental_stage(self) -> DevelopmentalStage:
        return self._controller_stage(self.stage)

    def variant_name(self) -> str:
        parts = []
        parts.append(self.curriculum_mode)
        parts.append("object" if self.object_centric_enabled else "no-object")
        parts.append("affordance" if self.affordance_memory_enabled else "no-affordance")
        return "+".join(parts)

    def set_stage(self, stage: int, force: bool = False):
        if force:
            self.stage = int(stage)
            self.curriculum.current_stage = self._controller_stage(self.stage)
            return

        if self.curriculum_mode != "none":
            self.stage = int(stage)
            self.curriculum.current_stage = self._controller_stage(self.stage)
        elif self.fixed_stage is not None:
            self.stage = int(self.fixed_stage)

    def observe(self, state: GridState) -> Dict:
        if state.step_count == 0:
            self._episode_flags = {
                "inspected_ball": False,
                "picked_key": False,
                "opened_door": False,
                "pushed_box": False,
            }

        summary = self._summarize_state(state)
        self.last_observation = summary

        if self.object_centric_enabled:
            for obj in state.objects.values():
                if obj.position[0] >= 0 and obj.position[1] >= 0:
                    self.object_memory[obj.name] = obj.position

        self._update_flags_from_summary(summary)

        return {
            "stage": self.stage,
            "target": summary["target_name"],
            "inventory_has_key": summary["has_key"],
            "front_cell": summary["front_cell"].name,
            "visible_objects": sorted(summary["named_positions"].keys()),
        }

    def act(self, state: GridState) -> Dict:
        summary = self._summarize_state(state)
        allowed = self._allowed_actions(summary)

        action = self._planner_action(state, summary)
        if action not in allowed:
            action = self._best_affordance_action(summary, allowed)

        if self.rng.random() < self.exploration_rate:
            action = self.rng.choice(allowed)

        self.last_action = int(action)
        action_enum = Action(action)

        return {
            "type": "grid_action",
            "action_idx": int(action),
            "force": self.ACTION_TO_FORCE[action_enum],
            "target": summary["target_name"],
            "predicted_effect": self._describe_action(summary, action_enum),
        }

    def learn(
        self,
        state: GridState,
        action: int,
        next_state: GridState,
        reward: float = 0.0,
        done: bool = False,
        info: Optional[Dict] = None,
    ) -> Dict[str, float]:
        info = info or {}
        current = self._summarize_state(state)
        nxt = self._summarize_state(next_state)
        action_idx = int(action)
        learning_signal = reward + self._curriculum_bonus(current, nxt, info)

        if self.affordance_memory_enabled:
            front_cell = int(current["front_cell"])
            key = (front_cell, action_idx)
            stat = self.affordance_memory[key]
            stat.uses += 1
            stat.reward_sum += learning_signal

            if learning_signal > 0 or info.get("reached_goal") or any(
                event.get("type") in {"pick", "open_door", "push"} for event in info.get("events", [])
            ):
                stat.successes += 1

            affordance_mean_reward = stat.mean_reward
            affordance_success_rate = stat.success_rate
        else:
            affordance_mean_reward = 0.0
            affordance_success_rate = 0.0

        if info.get("reached_goal") or reward > 0.9:
            self.goal_successes += 1

        self.total_steps += 1
        self.exploration_rate = max(
            self.min_exploration,
            self.exploration_rate * self.exploration_decay,
        )

        return {
            "reward": float(reward),
            "learning_signal": float(learning_signal),
            "affordance_mean_reward": affordance_mean_reward,
            "affordance_success_rate": affordance_success_rate,
            "exploration_rate": self.exploration_rate,
            "target_changed": float(current["target_name"] != nxt["target_name"]),
        }

    def get_status(self) -> Dict:
        return {
            "stage": self.developmental_stage.name,
            "variant": self.variant_name(),
            "global_step": self.total_steps,
            "episodes": self.total_episodes,
            "goal_successes": self.goal_successes,
            "remembered_objects": len(self.object_memory),
            "affordances": len(self.affordance_memory),
            "exploration_rate": round(self.exploration_rate, 4),
        }

    def on_episode_end(self):
        self.total_episodes += 1

    def _summarize_state(self, state: GridState) -> Dict:
        named_positions = {
            obj.name: obj.position for obj in state.objects.values()
            if obj.position[0] >= 0 and obj.position[1] >= 0
        }

        positions_by_type: Dict[CellType, List[Tuple[int, int]]] = defaultdict(list)
        for obj in state.objects.values():
            if obj.position[0] >= 0 and obj.position[1] >= 0:
                positions_by_type[obj.cell_type].append(obj.position)

        has_key = any(
            state.objects[obj_id].cell_type == CellType.KEY
            for obj_id in state.inventory
            if obj_id in state.objects
        )

        front_pos = self._front_pos(state.agent_pos, state.agent_dir)
        front_cell = self._cell_at(state, front_pos)

        target_name, target_pos = self._select_target(state, positions_by_type, has_key)

        return {
            "agent_pos": state.agent_pos,
            "agent_dir": state.agent_dir,
            "front_pos": front_pos,
            "front_cell": front_cell,
            "has_key": has_key,
            "target_name": target_name,
            "target_pos": target_pos,
            "named_positions": named_positions,
            "positions_by_type": positions_by_type,
            "inventory": list(state.inventory),
        }

    def _select_target(
        self,
        state: GridState,
        positions_by_type: Dict[CellType, List[Tuple[int, int]]],
        has_key: bool,
    ) -> Tuple[str, Optional[Tuple[int, int]]]:
        goals = positions_by_type.get(CellType.GOAL, [])
        keys = positions_by_type.get(CellType.KEY, [])
        doors = positions_by_type.get(CellType.DOOR, [])
        balls = positions_by_type.get(CellType.BALL, [])
        boxes = positions_by_type.get(CellType.BOX, [])

        if self.object_centric_enabled:
            if self.curriculum_mode == "causal":
                if self.stage == 1 and balls and not self._episode_flags["inspected_ball"]:
                    return "ball", self._closest_position(state.agent_pos, balls)

                if self.stage == 4 and boxes and not self._episode_flags["pushed_box"]:
                    return "box", self._closest_position(state.agent_pos, boxes)

                if self.stage >= 2 and not has_key and keys:
                    return "key", self._closest_position(state.agent_pos, keys)

                if self.stage >= 2 and has_key and doors and not self._episode_flags["opened_door"]:
                    return "door", self._closest_position(state.agent_pos, doors)

                if goals:
                    return "goal", self._closest_position(state.agent_pos, goals)

                if boxes:
                    return "box", self._closest_position(state.agent_pos, boxes)
                if balls:
                    return "ball", self._closest_position(state.agent_pos, balls)

                return "explore", None

            visible_positions = goals + keys + doors + boxes + balls
            if visible_positions:
                target_pos = self._closest_position(state.agent_pos, visible_positions)
                if target_pos in goals:
                    return "goal", target_pos
                if target_pos in keys:
                    return "key", target_pos
                if target_pos in doors:
                    return "door", target_pos
                if target_pos in boxes:
                    return "box", target_pos
                return "ball", target_pos

        visible_positions = goals + keys + doors + boxes + balls
        if visible_positions:
            return "salient_object", self._closest_position(state.agent_pos, visible_positions)

        return "explore", None

    def _allowed_actions(self, summary: Dict) -> List[int]:
        actions = [
            int(Action.NOOP),
            int(Action.UP),
            int(Action.DOWN),
            int(Action.LEFT),
            int(Action.RIGHT),
        ]

        if self.stage >= 2:
            actions.append(int(Action.PICK))

        if self.stage >= 4 and summary["front_cell"] in {CellType.BALL, CellType.BOX}:
            actions.append(int(Action.PUSH))

        if summary["inventory"]:
            actions.append(int(Action.DROP))

        return actions

    def _planner_action(self, state: GridState, summary: Dict) -> int:
        target_pos = summary["target_pos"]
        front_cell = summary["front_cell"]

        if summary["target_name"] == "key" and (
            state.agent_pos == target_pos or front_cell == CellType.KEY
        ):
            return int(Action.PICK)

        if summary["target_name"] in {"ball", "box"} and front_cell in {CellType.BALL, CellType.BOX}:
            if self.affordance_memory_enabled:
                push_bias = self.affordance_memory[(int(front_cell), int(Action.PUSH))]
                if push_bias.uses == 0 or push_bias.success_rate >= 0.25 or push_bias.mean_reward > 0:
                    return int(Action.PUSH)

        if target_pos is None:
            return self._best_affordance_action(summary, self._allowed_actions(summary))

        path = self._shortest_path(
            state,
            start=state.agent_pos,
            goal=target_pos,
            can_open_door=summary["has_key"],
        )
        if len(path) < 2:
            return self._best_affordance_action(summary, self._allowed_actions(summary))

        next_pos = path[1]
        delta = (next_pos[0] - state.agent_pos[0], next_pos[1] - state.agent_pos[1])
        return int(self.DIRECTION_TO_ACTION.get(delta, Action.NOOP))

    def _best_affordance_action(self, summary: Dict, allowed_actions: List[int]) -> int:
        if not self.affordance_memory_enabled:
            if int(Action.PICK) in allowed_actions and summary["front_cell"] == CellType.KEY:
                return int(Action.PICK)
            return int(Action.NOOP)

        front_cell = int(summary["front_cell"])
        best_action = int(Action.NOOP)
        best_score = float("-inf")

        for action_idx in allowed_actions:
            stat = self.affordance_memory[(front_cell, action_idx)]
            score = stat.success_rate * 0.7 + stat.mean_reward * 0.3

            if action_idx == int(Action.PICK) and summary["front_cell"] == CellType.KEY:
                score += 1.0
            if action_idx == int(Action.PUSH) and summary["front_cell"] in {CellType.BALL, CellType.BOX}:
                score += 0.4

            if score > best_score:
                best_score = score
                best_action = action_idx

        return best_action

    def _shortest_path(
        self,
        state: GridState,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        can_open_door: bool,
    ) -> List[Tuple[int, int]]:
        if start == goal:
            return [start]

        queue: List[Tuple[int, int]] = [start]
        parents: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {start: None}

        while queue:
            current = queue.pop(0)
            for delta in DevelopmentalGridWorld.DIRECTION_DELTAS.values():
                nxt = (current[0] + delta[0], current[1] + delta[1])
                if nxt in parents or not self._is_traversable(state, nxt, goal, can_open_door):
                    continue

                parents[nxt] = current
                if nxt == goal:
                    return self._reconstruct_path(parents, goal)
                queue.append(nxt)

        return [start]

    def _is_traversable(
        self,
        state: GridState,
        pos: Tuple[int, int],
        goal: Tuple[int, int],
        can_open_door: bool,
    ) -> bool:
        r, c = pos
        if r < 0 or r >= state.grid.shape[0] or c < 0 or c >= state.grid.shape[1]:
            return False

        cell = CellType(int(state.grid[pos]))
        if pos == goal:
            if cell == CellType.DOOR and not can_open_door:
                return False
            return True

        if cell in {CellType.EMPTY, CellType.GOAL, CellType.KEY}:
            return True

        if cell == CellType.DOOR:
            return can_open_door

        return False

    def _reconstruct_path(
        self,
        parents: Dict[Tuple[int, int], Optional[Tuple[int, int]]],
        goal: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        path = [goal]
        current = goal
        while parents[current] is not None:
            current = parents[current]
            path.append(current)
        path.reverse()
        return path

    def _closest_position(
        self,
        origin: Tuple[int, int],
        positions: List[Tuple[int, int]],
    ) -> Tuple[int, int]:
        return min(positions, key=lambda pos: abs(pos[0] - origin[0]) + abs(pos[1] - origin[1]))

    def _front_pos(self, agent_pos: Tuple[int, int], agent_dir: int) -> Tuple[int, int]:
        dy, dx = DevelopmentalGridWorld.DIRECTION_DELTAS[agent_dir]
        return (agent_pos[0] + dy, agent_pos[1] + dx)

    def _cell_at(self, state: GridState, pos: Tuple[int, int]) -> CellType:
        r, c = pos
        if r < 0 or r >= state.grid.shape[0] or c < 0 or c >= state.grid.shape[1]:
            return CellType.WALL
        return CellType(int(state.grid[pos]))

    def _describe_action(self, summary: Dict, action: Action) -> str:
        target = summary["target_name"]
        if action == Action.PICK:
            return f"pick_{target}"
        if action == Action.PUSH:
            return f"push_{summary['front_cell'].name.lower()}"
        if action in {Action.UP, Action.DOWN, Action.LEFT, Action.RIGHT}:
            return f"move_toward_{target}"
        return "wait"

    def _curriculum_bonus(self, current: Dict, nxt: Dict, info: Dict) -> float:
        event_list = info.get("events", [])
        events = {event.get("type") for event in event_list}
        self._update_flags_from_events(event_list)
        self._update_flags_from_summary(nxt)

        if self.curriculum_mode == "none":
            return 0.0

        old_target = current["target_pos"]
        new_agent = nxt["agent_pos"]
        bonus = 0.0

        if old_target is not None:
            old_distance = self._manhattan(current["agent_pos"], old_target)
            new_distance = self._manhattan(new_agent, old_target)
            progress = max(0, old_distance - new_distance)
        else:
            progress = 0

        if self.curriculum_mode == "standard":
            bonus += 0.02 * progress
            if "reach_goal" in events:
                bonus += 0.12
            return bonus

        if self.stage == 0:
            bonus += 0.04 * progress
            if "reach_goal" in events:
                bonus += 0.10
            return bonus

        if self.stage == 1:
            bonus += 0.05 * progress
            if current["target_name"] == "ball" and self._episode_flags["inspected_ball"]:
                bonus += 0.35
            if "reach_goal" in events:
                bonus += 0.12
            return bonus

        if self.stage == 4:
            bonus += 0.05 * progress
            if "push" in events and "box" in {event.get("object") for event in event_list}:
                bonus += 0.60
            if "reach_goal" in events:
                bonus += 0.40
            return bonus

        if self.stage >= 2:
            bonus += 0.06 * progress
            if "pick" in events and "key" in {event.get("object") for event in event_list}:
                bonus += 0.80
            if "open_door" in events:
                bonus += 1.20
            if "reach_goal" in events:
                bonus += 0.40
            return bonus

        return bonus

    def _update_flags_from_summary(self, summary: Dict):
        ball_positions = summary["positions_by_type"].get(CellType.BALL, [])
        box_positions = summary["positions_by_type"].get(CellType.BOX, [])
        if ball_positions:
            nearest_ball = self._closest_position(summary["agent_pos"], ball_positions)
            if self._manhattan(summary["agent_pos"], nearest_ball) <= 1:
                self._episode_flags["inspected_ball"] = True

        if self.stage == 4 and box_positions and (4, 4) not in box_positions:
            self._episode_flags["pushed_box"] = True

        if summary["has_key"]:
            self._episode_flags["picked_key"] = True

    def _update_flags_from_events(self, events: List[Dict]):
        event_types = {event.get("type") for event in events}
        event_objects = {event.get("object") for event in events}
        if "open_door" in event_types:
            self._episode_flags["opened_door"] = True
        if "push" in event_types and "box" in event_objects:
            self._episode_flags["pushed_box"] = True

    def _manhattan(self, a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _controller_stage(self, stage: int) -> DevelopmentalStage:
        max_stage = max(item.value for item in DevelopmentalStage)
        return DevelopmentalStage(min(int(stage), max_stage))
