from __future__ import annotations
import math
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PackedGroupAttention(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.gate = nn.Sequential(
            nn.Linear(dim * 2 + 1, dim), nn.GELU(), nn.Linear(dim, dim), nn.Sigmoid()
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        factor_ids: torch.Tensor,
        batch_ids: torch.Tensor,
        max_group_size: int | None = None,
        item_priority: torch.Tensor | None = None,
        priority_scale: torch.Tensor | None = None,
        group_layout: tuple[torch.Tensor, ...] | None = None,
        item_density: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError("x must have shape [n_actions, hidden_dim]")
        if factor_ids.ndim != 1 or factor_ids.shape[0] != x.shape[0]:
            raise ValueError("factor_ids must have shape [n_actions]")
        if x.shape[0] == 0:
            return x
        if group_layout is None:
            _unique, compact_ids = torch.unique(
                factor_ids.long(), sorted=True, return_inverse=True
            )
            n_groups = _unique.numel()
            counts_long = torch.bincount(compact_ids, minlength=n_groups)
            order = torch.argsort(compact_ids, stable=True)
            sorted_groups = compact_ids.index_select(0, order)
            starts = torch.cumsum(counts_long, dim=0) - counts_long
            sorted_local = torch.arange(
                x.shape[0], device=x.device
            ) - starts.index_select(0, sorted_groups)
            local_positions = torch.empty_like(sorted_local)
            local_positions.scatter_(0, order, sorted_local)
        else:
            if len(group_layout) not in (3, 4):
                raise ValueError("group layout must contain 3 or 4 tensors")
            compact_ids, local_positions, counts_long = group_layout[:3]
            capacity_long = group_layout[3] if len(group_layout) == 4 else None
            compact_ids = compact_ids.long()
            local_positions = local_positions.long()
            counts_long = counts_long.long()
            if (
                compact_ids.shape != factor_ids.shape
                or local_positions.shape != factor_ids.shape
                or counts_long.ndim != 1
            ):
                raise ValueError("invalid precomputed group layout")
            n_groups = counts_long.numel()
        counts = counts_long.to(x.dtype)
        item_counts = counts.index_select(0, compact_ids).unsqueeze(-1)
        if item_density is None or item_density.shape != factor_ids.shape:
            raise ValueError("cached item_density is required for invariant density")
        occupancy = item_density.to(x.dtype).unsqueeze(-1)
        normalized_priority = None
        if item_priority is not None:
            if priority_scale is None:
                raise ValueError("priority_scale is required with item_priority")
            if item_priority.ndim != 1 or item_priority.shape[0] != x.shape[0]:
                raise ValueError("item_priority must have shape [n_actions]")
            priority = item_priority.to(x.dtype)
            priority_sums = priority.new_zeros(n_groups)
            priority_sums.index_add_(0, compact_ids, priority)
            priority_means = priority_sums / counts.clamp_min(1.0)
            centered_priority = priority - priority_means.index_select(0, compact_ids)
            priority_square_sums = priority.new_zeros(n_groups)
            priority_square_sums.index_add_(0, compact_ids, centered_priority.square())
            priority_inv_std = torch.rsqrt(
                priority_square_sums / counts.clamp_min(1.0) + 1e-06
            )
            normalized_priority = (
                centered_priority * priority_inv_std.index_select(0, compact_ids)
            ).clamp(-5.0, 5.0)
        if max_group_size is None:
            max_group_size = int(counts_long.max().item())
        elif max_group_size <= 0:
            raise ValueError("max_group_size must be positive")
        qkv = self.qkv(x)
        packed = qkv.new_zeros((n_groups, max_group_size, qkv.shape[-1]))
        packed[compact_ids, local_positions] = qkv
        valid = torch.zeros(
            (n_groups, max_group_size), dtype=torch.bool, device=x.device
        )
        valid[compact_ids, local_positions] = True
        q, k, v = packed.chunk(3, dim=-1)
        attention_mask: torch.Tensor = valid.unsqueeze(1)
        if normalized_priority is not None:
            packed_priority = x.new_zeros((n_groups, max_group_size))
            packed_priority[compact_ids, local_positions] = normalized_priority
            pairwise_priority = torch.tanh(
                packed_priority.unsqueeze(1) - packed_priority.unsqueeze(2)
            )
            attention_mask = (
                priority_scale.to(x.dtype) * pairwise_priority
            ).masked_fill(~valid.unsqueeze(1), torch.finfo(x.dtype).min)
        attended = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask
        )
        attended = attended[compact_ids, local_positions]
        update = self.out_proj(attended)
        gate = self.gate(torch.cat([x, update, occupancy], dim=-1))
        return self.norm(x + gate * update)


class LatentFactorSetEncoder(nn.Module):
    def __init__(self, action_feature_dim: int, hidden_dim: int, message_dim: int = 32):
        super().__init__()
        self.operation_message = nn.Sequential(
            nn.Linear(action_feature_dim, message_dim),
            nn.GELU(),
            nn.Linear(message_dim, message_dim),
        )
        self.operation_factor = nn.Sequential(
            nn.Linear(message_dim * 3 + 1, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.machine_message = nn.Sequential(
            nn.Linear(action_feature_dim, message_dim),
            nn.GELU(),
            nn.Linear(message_dim, message_dim),
        )
        self.machine_factor = nn.Sequential(
            nn.Linear(message_dim * 3 + 1, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

    @staticmethod
    def _cardinality_stable_pool(
        messages: torch.Tensor,
        factor_ids: torch.Tensor,
        n_factors: int,
        capacities: torch.Tensor,
        factor_batch: torch.Tensor | None = None,
        n_graphs: int | None = None,
        active_factors_only: bool = False,
        factor_density: torch.Tensor | None = None,
    ) -> torch.Tensor:
        sums = messages.new_zeros((n_factors, messages.shape[-1]))
        sums.index_add_(0, factor_ids, messages)
        counts_long = torch.bincount(factor_ids, minlength=n_factors)
        counts = counts_long.clamp_min(1).to(messages.dtype).unsqueeze(-1)
        means = sums / counts
        capacity = capacities.to(messages.dtype).clamp_min(1.0).unsqueeze(-1)
        capacity_normalized_sums = sums / capacity
        square_sums = messages.new_zeros((n_factors, messages.shape[-1]))
        square_sums.index_add_(0, factor_ids, messages.square())
        variances = (square_sums / counts - means.square()).clamp_min(0.0)
        standard_deviations = torch.sqrt(variances + 1e-06)
        standard_deviations = torch.where(
            counts_long.unsqueeze(-1) > 0,
            standard_deviations,
            torch.zeros_like(standard_deviations),
        )
        relative_count = (
            counts_long.to(messages.dtype)
            / capacities.to(messages.dtype).clamp_min(1.0)
        ).unsqueeze(-1)
        if factor_density is None or factor_density.shape != counts_long.shape:
            raise ValueError("cached factor_density is required for relative density")
        absolute_sums = messages.new_zeros((n_factors, messages.shape[-1]))
        absolute_sums.index_add_(0, factor_ids, messages.abs())
        third_statistic = absolute_sums / counts
        relative_count = factor_density.to(messages.dtype).unsqueeze(-1)
        return torch.cat(
            [third_statistic, means, standard_deviations, relative_count], dim=-1
        )

    def forward(
        self,
        action_features: torch.Tensor,
        action_ops: torch.Tensor,
        action_machines: torch.Tensor,
        n_ops: int,
        n_machines: int,
        hidden_dim: int,
        operation_capacities: torch.Tensor,
        machine_capacities: torch.Tensor,
        op_batch: torch.Tensor,
        machine_batch: torch.Tensor,
        n_graphs: int,
        operation_density: torch.Tensor,
        machine_density: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        operation_states = action_features.new_zeros((n_ops, hidden_dim))
        operation_messages = self.operation_message(action_features)
        operation_states = self.operation_factor(
            self._cardinality_stable_pool(
                operation_messages,
                action_ops,
                n_ops,
                operation_capacities,
                op_batch,
                n_graphs,
                True,
                operation_density,
            )
        )
        machine_states = action_features.new_zeros((n_machines, hidden_dim))
        machine_messages = self.machine_message(action_features)
        machine_states = self.machine_factor(
            self._cardinality_stable_pool(
                machine_messages,
                action_machines,
                n_machines,
                machine_capacities,
                machine_batch,
                n_graphs,
                False,
                machine_density,
            )
        )
        return (operation_states, machine_states)


class RelationUpdate(nn.Module):
    def __init__(
        self,
        action_feature_dim: int,
        hidden_dim: int,
        resource_initial_scale: float = 0.05,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.factor_encoder = LatentFactorSetEncoder(
            action_feature_dim=action_feature_dim, hidden_dim=hidden_dim
        )
        self.operation_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid()
        )
        self.operation_scale = nn.Parameter(torch.tensor(math.atanh(1.0 / 3.0)))
        self.machine_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, 16), nn.GELU(), nn.Linear(16, 1), nn.Sigmoid()
        )
        self.machine_scale = nn.Parameter(torch.tensor(0.0))
        self.induction_norm = nn.LayerNorm(hidden_dim)
        self.operation_factor_norm = nn.LayerNorm(hidden_dim)
        self.machine_factor_norm = nn.LayerNorm(hidden_dim)
        initial_factor_blend = torch.logit(torch.tensor(0.1))
        self.factor_blend_logits = nn.Parameter(initial_factor_blend.repeat(2))
        if not 0.0 < resource_initial_scale < 1.0:
            raise ValueError("resource_initial_scale must be in (0, 1)")
        self.operation_resource_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        self.machine_resource_encoder = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        self.action_resource_encoder = nn.Sequential(
            nn.Linear(5, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim)
        )
        self.resource_adaptive_gate = nn.Sequential(
            nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 3), nn.Sigmoid()
        )
        nn.init.zeros_(self.resource_adaptive_gate[2].weight)
        nn.init.zeros_(self.resource_adaptive_gate[2].bias)
        self.resource_scale_logits = nn.Parameter(
            torch.logit(torch.full((3,), float(resource_initial_scale)))
        )

    def forward(
        self,
        action_h: torch.Tensor,
        action_features: torch.Tensor,
        op_h: torch.Tensor,
        machine_h: torch.Tensor,
        action_ops: torch.Tensor,
        action_machines: torch.Tensor,
        op_batch: torch.Tensor,
        machine_batch: torch.Tensor,
        operation_density: torch.Tensor,
        machine_density: torch.Tensor,
        operation_resource_features: torch.Tensor,
        machine_resource_features: torch.Tensor,
        action_resource_features: torch.Tensor,
        resource_gate_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_graphs = int(op_batch.max().item()) + 1
        graph_machine_counts = torch.bincount(
            machine_batch, minlength=n_graphs
        ).clamp_min(1)
        operation_capacities = graph_machine_counts.index_select(0, op_batch)
        ready_ops = torch.unique(action_ops)
        graph_ready_counts = torch.bincount(
            op_batch.index_select(0, ready_ops), minlength=n_graphs
        ).clamp_min(1)
        machine_capacities = graph_ready_counts.index_select(0, machine_batch)
        operation_states, machine_states = self.factor_encoder(
            action_features,
            action_ops,
            action_machines,
            op_h.shape[0],
            machine_h.shape[0],
            self.hidden_dim,
            operation_capacities,
            machine_capacities,
            op_batch,
            machine_batch,
            n_graphs,
            operation_density,
            machine_density,
        )
        if operation_resource_features.shape != (op_h.shape[0], 3):
            raise ValueError("operation_resource_features must have shape [n_ops, 3]")
        if machine_resource_features.shape != (machine_h.shape[0], 3):
            raise ValueError(
                "machine_resource_features must have shape [n_machines, 3]"
            )
        if action_resource_features.shape != (action_h.shape[0], 5):
            raise ValueError("action_resource_features must have shape [n_actions, 5]")
        if resource_gate_features.shape != (n_graphs, 3):
            raise ValueError("resource_gate_features must have shape [n_graphs, 3]")
        base_scales = torch.sigmoid(self.resource_scale_logits)
        adaptive_multipliers = 2.0 * self.resource_adaptive_gate(
            resource_gate_features.to(action_h.dtype)
        )
        graph_resource_scales = base_scales.unsqueeze(0) * adaptive_multipliers
        operation_scales = (
            graph_resource_scales[:, 0].index_select(0, op_batch).unsqueeze(-1)
        )
        machine_scales = (
            graph_resource_scales[:, 1].index_select(0, machine_batch).unsqueeze(-1)
        )
        action_batch = op_batch.index_select(0, action_ops)
        action_scales = (
            graph_resource_scales[:, 2].index_select(0, action_batch).unsqueeze(-1)
        )
        operation_states = (
            operation_states
            + operation_scales
            * self.operation_resource_encoder(
                operation_resource_features.to(action_h.dtype)
            )
        )
        machine_states = (
            machine_states
            + machine_scales
            * self.machine_resource_encoder(
                machine_resource_features.to(action_h.dtype)
            )
        )
        action_resource_h = self.action_resource_encoder(
            action_resource_features.to(action_h.dtype)
        )
        delta = torch.zeros_like(action_h)
        operation_context = operation_states.index_select(0, action_ops)
        operation_gate = self.operation_gate(
            torch.cat([action_h, operation_context], dim=-1)
        )
        delta = (
            delta
            + 0.3
            * torch.tanh(self.operation_scale)
            * operation_gate
            * operation_context
        )
        machine_context = machine_states.index_select(0, action_machines)
        machine_gate = self.machine_gate(torch.cat([action_h, machine_context], dim=-1))
        delta = (
            delta
            + 0.3 * torch.tanh(self.machine_scale) * machine_gate * machine_context
        )
        induced_h = self.induction_norm(action_h + delta)
        induced_h = induced_h + action_scales * action_resource_h
        blends = torch.sigmoid(self.factor_blend_logits)
        op_h = self.operation_factor_norm(op_h + blends[0] * operation_states)
        machine_h = self.machine_factor_norm(machine_h + blends[1] * machine_states)
        return (induced_h, op_h, machine_h)


class CandidateContext(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        dropout: float = 0.0,
        priority_initial_scale: float = 0.05,
    ):
        super().__init__()
        self.so_relation = PackedGroupAttention(hidden_dim, dropout)
        self.sm_relation = PackedGroupAttention(hidden_dim, dropout)
        if not -0.5 < priority_initial_scale < 0.5:
            raise ValueError("priority_initial_scale must be in (-0.5, 0.5)")
        self.machine_priority_scale_raw = nn.Parameter(
            torch.tensor(math.atanh(float(priority_initial_scale) / 0.5))
        )
        self.competition_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.competition_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        induced_h: torch.Tensor,
        competition_priority: torch.Tensor,
        action_ops: torch.Tensor,
        action_machines: torch.Tensor,
        action_batch: torch.Tensor,
        max_so_group: int,
        max_sm_group: int,
        so_group_layout: tuple[torch.Tensor, ...] | None = None,
        sm_group_layout: tuple[torch.Tensor, ...] | None = None,
        so_density: torch.Tensor | None = None,
        sm_density: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            competition_priority.ndim != 1
            or competition_priority.shape[0] != induced_h.shape[0]
        ):
            raise ValueError("competition_priority must have shape [n_actions]")
        parts = [induced_h]
        parts.append(
            self.so_relation(
                induced_h,
                action_ops,
                action_batch,
                max_group_size=max_so_group,
                group_layout=so_group_layout,
                item_density=so_density,
            )
        )
        parts.append(
            self.sm_relation(
                induced_h,
                action_machines,
                action_batch,
                max_group_size=max_sm_group,
                item_priority=competition_priority,
                priority_scale=0.5 * torch.tanh(self.machine_priority_scale_raw),
                group_layout=sm_group_layout,
                item_density=sm_density,
            )
        )
        action_h = self.competition_norm(
            induced_h + self.competition_fusion(torch.cat(parts, dim=-1))
        )
        return action_h


class DispatchHead(nn.Module):
    def __init__(
        self, hidden_dim: int, dropout: float = 0.0, factor_initial_scale: float = 0.05
    ):
        super().__init__()
        if not 0.0 < factor_initial_scale < 2.0:
            raise ValueError("factor_initial_scale must be in (0, 2)")
        self.operation_energy = MLP(hidden_dim, hidden_dim, 1, dropout)
        self.machine_energy = MLP(hidden_dim, hidden_dim, 1, dropout)
        self.match_proj = nn.Linear(hidden_dim, hidden_dim)
        self.match_activation = nn.GELU()
        self.match_dropout = nn.Dropout(dropout)
        self.match_out = nn.Linear(hidden_dim, 1)
        factor_logit = torch.logit(torch.tensor(float(factor_initial_scale) / 2.0))
        self.energy_scale_logits = nn.Parameter(
            torch.stack([factor_logit, factor_logit, torch.zeros_like(factor_logit)])
        )

    @staticmethod
    def _center(
        values: torch.Tensor, batch_ids: torch.Tensor, n_graphs: int
    ) -> torch.Tensor:
        sums = values.new_zeros((n_graphs,))
        sums.index_add_(0, batch_ids, values)
        counts = (
            torch.bincount(batch_ids, minlength=n_graphs).clamp_min(1).to(values.dtype)
        )
        return values - (sums / counts).index_select(0, batch_ids)

    @staticmethod
    def _segment_log_softmax(
        values: torch.Tensor, group_ids: torch.Tensor, n_groups: int
    ) -> torch.Tensor:
        if values.ndim != 1 or group_ids.shape != values.shape:
            raise ValueError("values and group_ids must be one-dimensional")
        if values.numel() == 0:
            return values
        maxima = values.new_full((n_groups,), float("-inf"))
        maxima.scatter_reduce_(
            0, group_ids.long(), values, reduce="amax", include_self=True
        )
        shifted = values - maxima.index_select(0, group_ids.long())
        normalizers = values.new_zeros((n_groups,))
        normalizers.index_add_(0, group_ids.long(), shifted.exp())
        return (
            shifted
            - normalizers.index_select(0, group_ids.long()).clamp_min(1e-12).log()
        )

    def forward(
        self,
        action_h: torch.Tensor,
        op_h: torch.Tensor,
        machine_h: torch.Tensor,
        action_ops: torch.Tensor,
        action_machines: torch.Tensor,
        op_batch: torch.Tensor,
        machine_batch: torch.Tensor,
        action_batch: torch.Tensor,
        n_graphs: int,
        operation_group_layout: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        op_energy = self._center(
            self.operation_energy(op_h).squeeze(-1), op_batch, n_graphs
        )
        machine_energy = self._center(
            self.machine_energy(machine_h).squeeze(-1), machine_batch, n_graphs
        )
        nonlinear = self.match_dropout(self.match_activation(self.match_proj(action_h)))
        match_energy = self.match_out(action_h + nonlinear).squeeze(-1)
        match_energy = self._center(match_energy, action_batch, n_graphs)
        scales = 2.0 * torch.sigmoid(self.energy_scale_logits)
        operation_action_energy = torch.zeros_like(match_energy)
        operation_action_energy = scales[0] * op_energy.index_select(0, action_ops)
        conditional_energy = torch.zeros_like(match_energy)
        conditional_energy = conditional_energy + scales[
            1
        ] * machine_energy.index_select(0, action_machines)
        conditional_energy = conditional_energy + scales[2] * match_energy
        if operation_group_layout is None:
            _ready_ops, operation_group_ids = torch.unique(
                action_ops.long(), sorted=True, return_inverse=True
            )
            operation_local_positions = None
            n_ready_operations = int(_ready_ops.numel())
        else:
            operation_group_ids = operation_group_layout[0].long()
            operation_local_positions = operation_group_layout[1].long()
            n_ready_operations = int(operation_group_layout[2].numel())
        machine_given_operation = self._segment_log_softmax(
            conditional_energy, operation_group_ids, n_ready_operations
        )
        if operation_local_positions is None:
            operation_score_sums = operation_action_energy.new_zeros(
                (n_ready_operations,)
            )
            operation_score_sums.index_add_(
                0, operation_group_ids, operation_action_energy
            )
            operation_counts = torch.bincount(
                operation_group_ids, minlength=n_ready_operations
            ).to(operation_action_energy.dtype)
            ready_operation_energy = operation_score_sums / operation_counts
            batch_sums = operation_action_energy.new_zeros((n_ready_operations,))
            batch_sums.index_add_(
                0, operation_group_ids, action_batch.to(batch_sums.dtype)
            )
            ready_operation_batch = (batch_sums / operation_counts).round().long()
        else:
            representatives = operation_local_positions == 0
            representative_groups = operation_group_ids[representatives]
            ready_operation_energy = operation_action_energy.new_zeros(
                (n_ready_operations,)
            ).scatter(
                0, representative_groups, operation_action_energy[representatives]
            )
            ready_operation_batch = action_batch.new_zeros(
                (n_ready_operations,)
            ).scatter(0, representative_groups, action_batch[representatives])
        operation_log_probability = self._segment_log_softmax(
            ready_operation_energy, ready_operation_batch, n_graphs
        )
        logits = (
            operation_log_probability.index_select(0, operation_group_ids)
            + machine_given_operation
        )
        return (logits, op_energy, machine_energy, match_energy)
