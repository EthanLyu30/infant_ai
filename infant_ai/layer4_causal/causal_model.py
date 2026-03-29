"""
因果模型层 (Causal Model)
=========================
构建世界的因果结构:
  - 因果图发现与维护
  - 干预推理 (do-calculus)
  - 反事实推理
  - 因果规划
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field
import math


@dataclass
class CausalEdge:
    """因果关系边"""
    cause: str
    effect: str
    strength: float = 0.0         # 因果关系强度
    evidence_count: int = 0       # 观察到的证据次数
    from_intervention: bool = False  # 是否来自主动干预


class CausalGraph:
    """
    因果图: 有向无环图, 表示变量间的因果关系。
    支持从观察和干预中学习因果结构。
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self.edges: Dict[Tuple[str, str], CausalEdge] = {}
        self.intervention_log: List[dict] = []

    def add_variable(self, name: str, is_controllable: bool = False):
        """添加变量节点"""
        self.graph.add_node(name, controllable=is_controllable)

    def add_causal_edge(
        self,
        cause: str,
        effect: str,
        strength: float = 0.5,
        from_intervention: bool = False,
    ):
        """添加或更新因果关系边"""
        key = (cause, effect)
        if key in self.edges:
            edge = self.edges[key]
            edge.evidence_count += 1
            # 干预证据权重更大
            weight = 2.0 if from_intervention else 1.0
            alpha = weight / (edge.evidence_count + weight)
            edge.strength = (1 - alpha) * edge.strength + alpha * strength
            if from_intervention:
                edge.from_intervention = True
        else:
            edge = CausalEdge(
                cause=cause,
                effect=effect,
                strength=strength,
                evidence_count=1,
                from_intervention=from_intervention,
            )
            self.edges[key] = edge
            self.graph.add_edge(cause, effect, weight=strength)

    def remove_edge(self, cause: str, effect: str):
        """移除因果关系"""
        key = (cause, effect)
        if key in self.edges:
            del self.edges[key]
        if self.graph.has_edge(cause, effect):
            self.graph.remove_edge(cause, effect)

    def get_parents(self, node: str) -> List[str]:
        """获取节点的因果前驱"""
        return list(self.graph.predecessors(node))

    def get_children(self, node: str) -> List[str]:
        """获取节点的因果后继"""
        return list(self.graph.successors(node))

    def get_ancestors(self, node: str) -> Set[str]:
        """获取所有祖先节点"""
        return nx.ancestors(self.graph, node)

    def get_descendants(self, node: str) -> Set[str]:
        """获取所有后代节点"""
        return nx.descendants(self.graph, node)

    def is_dag(self) -> bool:
        """检查是否为有向无环图"""
        return nx.is_directed_acyclic_graph(self.graph)

    def topological_sort(self) -> List[str]:
        """拓扑排序"""
        return list(nx.topological_sort(self.graph))


class CausalDiscovery(nn.Module):
    """
    因果发现: 从数据中学习因果结构。
    结合观察学习和干预学习。
    """

    def __init__(
        self,
        num_variables: int = 10,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.num_vars = num_variables

        # 可学习的因果邻接矩阵 (NOTEARS 风格)
        # W[i,j] > 0 表示 i → j 的因果关系
        self.adjacency_logits = nn.Parameter(
            torch.zeros(num_variables, num_variables)
        )

        # 条件独立性测试网络
        self.ci_tester = nn.Sequential(
            nn.Linear(num_variables * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def get_adjacency_matrix(self) -> torch.Tensor:
        """获取因果邻接矩阵"""
        W = torch.sigmoid(self.adjacency_logits)
        # 零对角线 (不允许自环)
        W = W * (1 - torch.eye(self.num_vars, device=W.device))
        return W

    def dag_constraint(self) -> torch.Tensor:
        """
        DAG 约束 (NOTEARS):
        h(W) = tr(e^{W ◦ W}) - d = 0 保证无环
        """
        W = self.get_adjacency_matrix()
        W_sq = W * W
        d = self.num_vars
        # 矩阵指数的迹
        matrix_exp = torch.matrix_exp(W_sq)
        h = torch.trace(matrix_exp) - d
        return h

    def structure_learning_loss(
        self,
        data: torch.Tensor,
        lambda_dag: float = 1.0,
        lambda_sparse: float = 0.1,
    ) -> torch.Tensor:
        """
        结构学习损失:
          L = 重构损失 + λ_dag * DAG约束 + λ_sparse * 稀疏正则
        """
        W = self.get_adjacency_matrix()

        # 重构: X_j ≈ Σ_i W[i,j] * X_i
        predicted = torch.mm(data, W)
        reconstruction_loss = F.mse_loss(predicted, data)

        # DAG 约束
        dag_loss = self.dag_constraint()

        # 稀疏性
        sparsity_loss = W.abs().sum()

        total = reconstruction_loss + lambda_dag * dag_loss + lambda_sparse * sparsity_loss
        return total

    def learn_from_intervention(
        self,
        variable_idx: int,
        pre_intervention: torch.Tensor,
        post_intervention: torch.Tensor,
        causal_graph: CausalGraph,
        var_names: List[str],
    ):
        """
        从干预实验中学习因果关系。
        do(X_i = x) 后观察其他变量的变化 → 直接因果证据。
        """
        # 比较干预前后的变化
        changes = (post_intervention - pre_intervention).abs()

        for j in range(len(var_names)):
            if j == variable_idx:
                continue
            if changes[j].item() > 0.1:  # 显著变化
                causal_graph.add_causal_edge(
                    cause=var_names[variable_idx],
                    effect=var_names[j],
                    strength=min(1.0, changes[j].item()),
                    from_intervention=True,
                )


class InterventionalReasoner:
    """
    干预推理: 实现 Pearl's do-calculus。
    预测 "如果我做 X, Y 会怎样?"
    """

    def __init__(self, causal_graph: CausalGraph):
        self.graph = causal_graph

    def do(
        self,
        intervention_var: str,
        intervention_value: float,
        variable_values: Dict[str, float],
    ) -> Dict[str, float]:
        """
        do-intervention: 设定 X = x, 切断 X 的所有原因。

        Args:
            intervention_var:   被干预的变量
            intervention_value: 干预后的值
            variable_values:    当前各变量的值
        Returns:
            predicted_values: 干预后的预期值
        """
        result = dict(variable_values)
        result[intervention_var] = intervention_value

        # 拓扑排序后按顺序传播
        try:
            order = self.graph.topological_sort()
        except Exception:
            return result

        for var in order:
            if var == intervention_var:
                continue
            parents = self.graph.get_parents(var)
            if not parents:
                continue

            # 跳过被干预变量作为中间节点的"反向"路径
            # (do-calculus: 切断干预变量的父边, 保留子边)

            # 简化: 线性加权
            parent_contribution = 0.0
            for p in parents:
                edge_key = (p, var)
                if edge_key in self.graph.edges:
                    strength = self.graph.edges[edge_key].strength
                    parent_contribution += result.get(p, 0.0) * strength
            result[var] = parent_contribution

        return result


class CounterfactualReasoner:
    """
    反事实推理: "如果当初没有推杯子, 杯子还会掉吗?"
    三步法: (1) 观测 → 更新; (2) 干预; (3) 预测
    """

    def __init__(self, causal_graph: CausalGraph):
        self.graph = causal_graph
        self.interventional = InterventionalReasoner(causal_graph)

    def counterfactual(
        self,
        actual_world: Dict[str, float],
        counterfactual_intervention: str,
        counterfactual_value: float,
        query_variable: str,
    ) -> float:
        """
        反事实查询:
          "在实际世界 U 下, 如果 X 是 x', Y 会是多少?"

        Args:
            actual_world: 实际观察到的变量值
            counterfactual_intervention: 反事实干预的变量
            counterfactual_value: 反事实值
            query_variable: 要查询的变量
        Returns:
            counterfactual_result: 反事实推断的结果
        """
        # 1. 用实际世界更新外生变量 (abduction)
        exogenous = self._abduction(actual_world)

        # 2. 在反事实世界中干预 (action)
        cf_world = dict(exogenous)
        cf_world[counterfactual_intervention] = counterfactual_value

        # 3. 预测 (prediction)
        cf_result = self.interventional.do(
            counterfactual_intervention,
            counterfactual_value,
            cf_world,
        )

        return cf_result.get(query_variable, 0.0)

    def _abduction(self, observations: Dict[str, float]) -> Dict[str, float]:
        """反推外生变量 (简化版: 残差法)"""
        exogenous = {}
        try:
            order = self.graph.topological_sort()
        except Exception:
            return dict(observations)

        for var in order:
            parents = self.graph.get_parents(var)
            if not parents:
                # 根节点: 外生变量 = 观察值
                exogenous[var] = observations.get(var, 0.0)
            else:
                # 计算结构方程预测值
                predicted = 0.0
                for p in parents:
                    edge_key = (p, var)
                    if edge_key in self.graph.edges:
                        predicted += observations.get(p, 0.0) * self.graph.edges[edge_key].strength
                # 外生噪声 = 观察值 - 预测值
                exogenous[var] = observations.get(var, 0.0) - predicted
        return exogenous


class ActionableWorldModel(nn.Module):
    """
    可操作的世界模型: 不只是预测, 还理解"如何改变世界"。
    结合因果图和物理模拟进行规划。
    """

    def __init__(
        self,
        state_dim: int = 64,
        action_dim: int = 32,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.causal_graph = CausalGraph()
        self.discovery = CausalDiscovery(num_variables=10, hidden_dim=hidden_dim)
        self.interventional = InterventionalReasoner(self.causal_graph)
        self.counterfactual = CounterfactualReasoner(self.causal_graph)

        # 神经网络世界模型 (补充因果图)
        self.neural_simulator = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, state_dim),
        )

    def mental_simulation(
        self,
        state: torch.Tensor,
        imagined_action: torch.Tensor,
    ) -> torch.Tensor:
        """
        心理模拟: "如果我这样做会怎样?"
        不用真正执行, 在内部模拟。
        """
        return self.neural_simulator(
            torch.cat([state, imagined_action], dim=-1)
        )

    def plan_to_goal(
        self,
        current_values: Dict[str, float],
        goal_variable: str,
        goal_value: float,
    ) -> Optional[Tuple[str, float]]:
        """
        因果规划: 找到能达到目标的干预。

        Returns:
            (variable_to_intervene, value_to_set) or None
        """
        # 找到目标变量的因果前驱中可控的变量
        ancestors = self.causal_graph.get_ancestors(goal_variable)
        controllable = [
            v for v in ancestors
            if self.causal_graph.graph.nodes.get(v, {}).get("controllable", False)
        ]

        if not controllable:
            return None

        # 对每个可控变量, 模拟干预效果
        best_action = None
        best_distance = float("inf")

        for var in controllable:
            # 尝试不同的干预值
            for trial_value in [goal_value * 0.5, goal_value, goal_value * 1.5]:
                result = self.interventional.do(var, trial_value, current_values)
                predicted = result.get(goal_variable, 0.0)
                distance = abs(predicted - goal_value)
                if distance < best_distance:
                    best_distance = distance
                    best_action = (var, trial_value)

        return best_action
