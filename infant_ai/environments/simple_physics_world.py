"""
简化物理世界环境 (Simple Physics World)
========================================
用于训练和测试幼儿AI的简化 3D 物理模拟环境。
支持: 对象创建/操纵、物理模拟、遮挡、感知接口。
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import random
import math


@dataclass
class PhysicsObject:
    """环境中的物理对象"""
    name: str
    object_type: str              # ball, box, barrier, stick, ...
    position: np.ndarray          # (3,) xyz
    velocity: np.ndarray          # (3,) xyz
    mass: float = 1.0
    radius: float = 0.5
    color: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.5, 0.5]))
    is_static: bool = False
    is_visible: bool = True
    is_occluded: bool = False
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EnvironmentState:
    """环境的完整状态"""
    objects: List[PhysicsObject]
    time_step: int = 0
    agent_position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    agent_reach: float = 2.0

    def to_tensor(self) -> torch.Tensor:
        """将状态转化为张量 (用于模型输入)"""
        features = []
        for obj in self.objects:
            if obj.is_visible and not obj.is_occluded:
                obj_feat = np.concatenate([
                    obj.position,          # 3
                    obj.velocity,          # 3
                    obj.color,             # 3
                    [obj.mass, obj.radius], # 2
                    [float(obj.is_static)], # 1
                ])
                features.append(obj_feat)

        if not features:
            return torch.zeros(1, 12)
        return torch.tensor(np.stack(features), dtype=torch.float32)


class SimplePhysicsWorld:
    """
    简化的 3D 物理世界。
    用自带的简易物理引擎模拟基本物理。
    """

    OBJECT_TEMPLATES = {
        "ball": {"radius": 0.3, "mass": 0.5, "color": [1.0, 0.0, 0.0]},
        "box": {"radius": 0.5, "mass": 2.0, "color": [0.0, 0.0, 1.0]},
        "barrier": {"radius": 1.0, "mass": 100.0, "color": [0.5, 0.5, 0.5], "is_static": True},
        "stick": {"radius": 0.1, "mass": 0.3, "color": [0.6, 0.3, 0.1]},
        "cup": {"radius": 0.3, "mass": 0.4, "color": [1.0, 1.0, 0.0]},
    }

    def __init__(
        self,
        world_size: Tuple[float, float, float] = (10.0, 10.0, 10.0),
        gravity: float = -9.81,
        dt: float = 0.02,
        ground_level: float = 0.0,
    ):
        self.world_size = np.array(world_size)
        self.gravity = gravity
        self.dt = dt
        self.ground_level = ground_level

        self.objects: Dict[str, PhysicsObject] = {}
        self.time_step = 0
        self.agent_position = np.array([5.0, 5.0, 1.0])
        self.agent_reach = 2.0
        self.event_log: List[dict] = []

    def reset(self):
        """重置环境"""
        self.objects.clear()
        self.time_step = 0
        self.event_log.clear()

    def create_object(
        self,
        name: str,
        object_type: str = "ball",
        position: Optional[np.ndarray] = None,
        velocity: Optional[np.ndarray] = None,
        **kwargs,
    ) -> PhysicsObject:
        """创建一个物理对象"""
        template = self.OBJECT_TEMPLATES.get(object_type, self.OBJECT_TEMPLATES["ball"])

        if position is None:
            position = np.array([
                random.uniform(1, self.world_size[0] - 1),
                random.uniform(1, self.world_size[1] - 1),
                template["radius"] + self.ground_level,
            ])
        if velocity is None:
            velocity = np.zeros(3)

        obj = PhysicsObject(
            name=name,
            object_type=object_type,
            position=position.copy(),
            velocity=velocity.copy(),
            mass=kwargs.get("mass", template["mass"]),
            radius=kwargs.get("radius", template["radius"]),
            color=np.array(kwargs.get("color", template["color"])),
            is_static=kwargs.get("is_static", template.get("is_static", False)),
        )
        self.objects[name] = obj
        return obj

    def create_scene(self, objects: List[str]) -> Dict[str, PhysicsObject]:
        """快速创建包含指定类型对象的场景"""
        self.reset()
        for i, obj_type in enumerate(objects):
            name = f"{obj_type}_{i}"
            pos = np.array([2.0 + i * 2.0, 5.0, 0.5])
            self.create_object(name, obj_type, position=pos)
        return self.objects

    def create_novel_object(self) -> PhysicsObject:
        """创建新奇对象 (用于 fast mapping 测试)"""
        novel = PhysicsObject(
            name="novel_object",
            object_type="novel",
            position=np.array([5.0, 5.0, 0.5]),
            velocity=np.zeros(3),
            mass=0.5,
            radius=0.3,
            color=np.array([random.random(), random.random(), random.random()]),
            properties={"novel": True},
        )
        self.objects["novel_object"] = novel
        return novel

    def get_familiar_object(self, name: str) -> PhysicsObject:
        """获取已存在的对象, 不存在则创建"""
        if name not in self.objects:
            self.create_object(name, name)
        return self.objects[name]

    def occlude_object(self, name: str):
        """遮挡对象"""
        if name in self.objects:
            self.objects[name].is_occluded = True
            self.event_log.append({"type": "occlude", "object": name, "time": self.time_step})

    def reveal_object(self, name: str):
        """揭露对象"""
        if name in self.objects:
            self.objects[name].is_occluded = False

    def apply_force(self, name: str, force: np.ndarray):
        """对对象施加力"""
        if name in self.objects and not self.objects[name].is_static:
            obj = self.objects[name]
            acceleration = force / obj.mass
            obj.velocity += acceleration * self.dt

    def physics_step(self):
        """执行一步物理模拟"""
        for obj in self.objects.values():
            if obj.is_static:
                continue

            # 重力
            obj.velocity[2] += self.gravity * self.dt

            # 更新位置
            obj.position += obj.velocity * self.dt

            # 地面碰撞
            if obj.position[2] < self.ground_level + obj.radius:
                obj.position[2] = self.ground_level + obj.radius
                obj.velocity[2] = -obj.velocity[2] * 0.5  # 弹性系数
                if abs(obj.velocity[2]) < 0.1:
                    obj.velocity[2] = 0.0

            # 边界约束
            for i in range(3):
                if obj.position[i] < obj.radius:
                    obj.position[i] = obj.radius
                    obj.velocity[i] = -obj.velocity[i] * 0.3
                elif obj.position[i] > self.world_size[i] - obj.radius:
                    obj.position[i] = self.world_size[i] - obj.radius
                    obj.velocity[i] = -obj.velocity[i] * 0.3

        # 对象间碰撞
        obj_list = [o for o in self.objects.values() if not o.is_static]
        for i, a in enumerate(obj_list):
            for b in obj_list[i + 1:]:
                self._resolve_collision(a, b)

        self.time_step += 1

    def _resolve_collision(self, a: PhysicsObject, b: PhysicsObject):
        """处理两个对象间的碰撞"""
        diff = a.position - b.position
        dist = np.linalg.norm(diff)
        min_dist = a.radius + b.radius

        if dist < min_dist and dist > 1e-6:
            normal = diff / dist
            overlap = min_dist - dist

            # 分离
            total_mass = a.mass + b.mass
            a.position += normal * overlap * b.mass / total_mass
            b.position -= normal * overlap * a.mass / total_mass

            # 速度更新 (弹性碰撞)
            rel_vel = a.velocity - b.velocity
            vn = np.dot(rel_vel, normal)
            if vn < 0:
                restitution = 0.5
                j = -(1 + restitution) * vn / (1 / a.mass + 1 / b.mass)
                a.velocity += j / a.mass * normal
                b.velocity -= j / b.mass * normal

            self.event_log.append({
                "type": "collision",
                "objects": [a.name, b.name],
                "time": self.time_step,
            })

    def step(self, action: Optional[dict] = None) -> dict:
        """
        环境推进一步。

        Args:
            action: {"type": "push", "target": "ball_0", "force": [1,0,0]} 等
        Returns:
            info: 步骤结果
        """
        result = {"used_tool": False, "reached_goal": False}

        if action:
            action_type = action.get("type", "noop")
            if action_type == "push":
                target = action.get("target", "")
                force = np.array(action.get("force", [0, 0, 0]))
                self.apply_force(target, force)
            elif action_type == "grab":
                target = action.get("target", "")
                if target in self.objects:
                    obj = self.objects[target]
                    dist = np.linalg.norm(obj.position - self.agent_position)
                    if dist <= self.agent_reach:
                        obj.position = self.agent_position.copy()
                        result["used_tool"] = True

        self.physics_step()
        return result

    def get_state(self) -> EnvironmentState:
        """获取当前环境状态"""
        return EnvironmentState(
            objects=list(self.objects.values()),
            time_step=self.time_step,
            agent_position=self.agent_position.copy(),
            agent_reach=self.agent_reach,
        )

    def setup_scene(self, scene_config: dict):
        """根据配置设置场景"""
        self.reset()
        if "goal_object" in scene_config:
            goal_pos = np.array([8.0, 5.0, 0.5])
            self.create_object("goal", scene_config["goal_object"], position=goal_pos)
        if "tool" in scene_config:
            tool_pos = np.array([4.0, 5.0, 0.5])
            self.create_object("tool", scene_config["tool"], position=tool_pos)

    def simulate_event(self, event_type: str) -> dict:
        """模拟预定义的物理事件"""
        if event_type == "ball_hits_box_stops":
            self.reset()
            self.create_object("ball", "ball", position=np.array([2.0, 5.0, 0.5]),
                               velocity=np.array([3.0, 0.0, 0.0]))
            self.create_object("box", "box", position=np.array([6.0, 5.0, 0.5]))
            states = []
            for _ in range(100):
                self.physics_step()
                states.append(self.get_state())
            return {"type": event_type, "states": states, "physically_valid": True}

        elif event_type == "ball_passes_through_box":
            self.reset()
            self.create_object("ball", "ball", position=np.array([2.0, 5.0, 0.5]),
                               velocity=np.array([3.0, 0.0, 0.0]))
            # 不创建盒子 (模拟穿透)
            states = []
            for _ in range(100):
                self.physics_step()
                states.append(self.get_state())
            return {"type": event_type, "states": states, "physically_valid": False}

        return {"type": event_type, "states": [], "physically_valid": True}
