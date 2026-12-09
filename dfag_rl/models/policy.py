from __future__ import annotations

from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn

from .layers import (
    RelationUpdate,
    CandidateContext,
    MLP,
    DispatchHead,
)


class DFAGPolicyValueNet(nn.Module):
    def __init__(
        self,
        op_feature_dim: int = 3,
        machine_feature_dim: int = 2,
        action_feature_dim: int = 2,
        hidden_dim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.op_encoder = nn.Sequential(
            nn.Linear(op_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        self.machine_encoder = nn.Sequential(
            nn.Linear(machine_feature_dim + 1, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(action_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.relative_op_encoder = nn.Sequential(
            nn.Linear(op_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.relative_machine_encoder = nn.Sequential(
            nn.Linear(machine_feature_dim + 1, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.relative_action_encoder = nn.Sequential(
            nn.Linear(action_feature_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.relative_input_scale_logits = nn.Parameter(
            torch.logit(torch.full((3,), 0.08))
        )
        self.relative_input_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(3)]
        )

        self.precedence_update = MLP(hidden_dim * 3, hidden_dim, hidden_dim, dropout)
        self.precedence_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.precedence_norm = nn.LayerNorm(hidden_dim)

        self.hetero_edge_gate = nn.Linear(6, 1)
        self.hetero_op_update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.hetero_machine_update = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.hetero_scale_logit = nn.Parameter(torch.logit(torch.tensor(0.08)))

        self.action_init = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(hidden_dim),
        )

        self.context_update = RelationUpdate(
            action_feature_dim=action_feature_dim,
            hidden_dim=hidden_dim,
            resource_initial_scale=0.3,
        )
        self.candidate_context = CandidateContext(
            hidden_dim=hidden_dim,
            dropout=dropout,
            priority_initial_scale=0.18,
        )
        self.dispatch_scores = DispatchHead(hidden_dim=hidden_dim, dropout=dropout)
        self.q_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def _as_numpy(value, dtype):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=dtype)

    def _batch_states(
        self, states: List[Dict], device: torch.device
    ) -> Dict[str, object]:
        op_features = []
        machine_features = []
        action_features = []
        operation_resource_features = []
        machine_resource_features = []
        action_resource_features = []
        resource_gate_features = []
        competition_priorities = []
        operation_relation_densities = []
        machine_relation_densities = []
        so_competition_densities = []
        sm_competition_densities = []
        prev_op = []
        next_op = []
        action_ops = []
        action_machines = []
        op_batch = []
        machine_batch = []
        action_batch = []
        action_offsets = []
        so_compact_ids = []
        so_local_positions = []
        so_group_counts = []
        so_group_capacities = []
        sm_compact_ids = []
        sm_local_positions = []
        sm_group_counts = []
        sm_group_capacities = []
        op_offset = machine_offset = action_offset = 0
        so_group_offset = sm_group_offset = 0
        max_actions = 0
        max_so_group = 0
        max_sm_group = 0

        for graph_id, state in enumerate(states):
            op_x = self._as_numpy(state["op_features"], np.float32)
            machine_x = self._as_numpy(state["machine_features"], np.float32)
            action_x = self._as_numpy(state["action_features"], np.float32)
            operation_resource_x = self._as_numpy(
                state["operation_resource_features"], np.float32
            )
            machine_resource_x = self._as_numpy(
                state["machine_resource_features"], np.float32
            )
            action_resource_x = self._as_numpy(
                state["action_resource_features"], np.float32
            )
            resource_gate_x = self._as_numpy(
                state["resource_gate_features"], np.float32
            )
            competition_priority = self._as_numpy(
                state["competition_priority"], np.float32
            )
            operation_relation_density = self._as_numpy(
                state["operation_relation_density"], np.float32
            )
            machine_relation_density = self._as_numpy(
                state["machine_relation_density"], np.float32
            )
            so_competition_density = self._as_numpy(
                state["so_competition_density"], np.float32
            )
            sm_competition_density = self._as_numpy(
                state["sm_competition_density"], np.float32
            )
            local_action_ops = self._as_numpy(state["action_ops"], np.int64)
            local_action_machines = self._as_numpy(state["action_machines"], np.int64)
            local_prev = self._as_numpy(state["prev_op"], np.int64)
            local_next = self._as_numpy(state["next_op"], np.int64)
            local_so_layout = tuple(
                self._as_numpy(item, np.int64) for item in state["so_group_layout"]
            )
            local_sm_layout = tuple(
                self._as_numpy(item, np.int64) for item in state["sm_group_layout"]
            )
            (
                local_so_compact,
                local_so_positions,
                local_so_counts,
                local_so_capacities,
            ) = local_so_layout
            (
                local_sm_compact,
                local_sm_positions,
                local_sm_counts,
                local_sm_capacities,
            ) = local_sm_layout

            n_ops = int(op_x.shape[0])
            n_machines = int(machine_x.shape[0])
            n_actions = int(action_x.shape[0])
            if n_actions == 0:
                raise RuntimeError("terminal state with zero actions")
            max_actions = max(max_actions, n_actions)
            max_so_group = max(max_so_group, int(local_so_counts.max()))
            max_sm_group = max(max_sm_group, int(local_sm_counts.max()))

            op_features.append(op_x)
            machine_features.append(machine_x)
            action_features.append(action_x)
            operation_resource_features.append(operation_resource_x)
            machine_resource_features.append(machine_resource_x)
            action_resource_features.append(action_resource_x)
            resource_gate_features.append(resource_gate_x)
            competition_priorities.append(competition_priority)
            operation_relation_densities.append(operation_relation_density)
            machine_relation_densities.append(machine_relation_density)
            so_competition_densities.append(so_competition_density)
            sm_competition_densities.append(sm_competition_density)
            prev_op.append(
                np.where(local_prev >= 0, local_prev + op_offset, local_prev)
            )
            next_op.append(
                np.where(local_next >= 0, local_next + op_offset, local_next)
            )
            action_ops.append(local_action_ops + op_offset)
            action_machines.append(local_action_machines + machine_offset)
            op_batch.append(np.full(n_ops, graph_id, dtype=np.int64))
            machine_batch.append(np.full(n_machines, graph_id, dtype=np.int64))
            action_batch.append(np.full(n_actions, graph_id, dtype=np.int64))
            action_offsets.append(action_offset)
            so_compact_ids.append(local_so_compact + so_group_offset)
            so_local_positions.append(local_so_positions)
            so_group_counts.append(local_so_counts)
            so_group_capacities.append(local_so_capacities)
            sm_compact_ids.append(local_sm_compact + sm_group_offset)
            sm_local_positions.append(local_sm_positions)
            sm_group_counts.append(local_sm_counts)
            sm_group_capacities.append(local_sm_capacities)
            op_offset += n_ops
            machine_offset += n_machines
            action_offset += n_actions
            so_group_offset += int(local_so_counts.shape[0])
            sm_group_offset += int(local_sm_counts.shape[0])

        op_array = np.concatenate(op_features, axis=0)
        machine_array = np.concatenate(machine_features, axis=0)
        action_array = np.concatenate(action_features, axis=0)
        operation_resource_array = np.concatenate(operation_resource_features, axis=0)
        machine_resource_array = np.concatenate(machine_resource_features, axis=0)
        action_resource_array = np.concatenate(action_resource_features, axis=0)
        resource_gate_array = np.stack(resource_gate_features, axis=0)
        priority_array = np.concatenate(competition_priorities, axis=0)
        operation_density_array = np.concatenate(operation_relation_densities, axis=0)
        machine_density_array = np.concatenate(machine_relation_densities, axis=0)
        so_density_array = np.concatenate(so_competition_densities, axis=0)
        sm_density_array = np.concatenate(sm_competition_densities, axis=0)
        float_arrays = (
            op_array,
            machine_array,
            action_array,
            priority_array,
            operation_density_array,
            machine_density_array,
            so_density_array,
            sm_density_array,
            operation_resource_array,
            machine_resource_array,
            action_resource_array,
            resource_gate_array,
        )
        packed_float = torch.from_numpy(
            np.concatenate([array.reshape(-1) for array in float_arrays])
        ).to(device=device)
        float_tensors = []
        cursor = 0
        for array in float_arrays:
            size = array.size
            float_tensors.append(packed_float[cursor : cursor + size].view(array.shape))
            cursor += size

        long_arrays = (
            np.concatenate(prev_op, axis=0),
            np.concatenate(next_op, axis=0),
            np.concatenate(action_ops, axis=0),
            np.concatenate(action_machines, axis=0),
            np.concatenate(op_batch, axis=0),
            np.concatenate(machine_batch, axis=0),
            np.concatenate(action_batch, axis=0),
            np.asarray(action_offsets, dtype=np.int64),
            np.concatenate(so_compact_ids, axis=0),
            np.concatenate(so_local_positions, axis=0),
            np.concatenate(so_group_counts, axis=0),
            np.concatenate(so_group_capacities, axis=0),
            np.concatenate(sm_compact_ids, axis=0),
            np.concatenate(sm_local_positions, axis=0),
            np.concatenate(sm_group_counts, axis=0),
            np.concatenate(sm_group_capacities, axis=0),
        )
        packed_long = torch.from_numpy(
            np.concatenate([array.reshape(-1) for array in long_arrays])
        ).to(device=device)
        long_tensors = []
        cursor = 0
        for array in long_arrays:
            size = array.size
            long_tensors.append(packed_long[cursor : cursor + size].view(array.shape))
            cursor += size

        return {
            "op_features": float_tensors[0],
            "machine_features": float_tensors[1],
            "action_features": float_tensors[2],
            "competition_priority": float_tensors[3],
            "operation_relation_density": float_tensors[4],
            "machine_relation_density": float_tensors[5],
            "so_competition_density": float_tensors[6],
            "sm_competition_density": float_tensors[7],
            "operation_resource_features": float_tensors[8],
            "machine_resource_features": float_tensors[9],
            "action_resource_features": float_tensors[10],
            "resource_gate_features": float_tensors[11],
            "prev_op": long_tensors[0],
            "next_op": long_tensors[1],
            "action_ops": long_tensors[2],
            "action_machines": long_tensors[3],
            "op_batch": long_tensors[4],
            "machine_batch": long_tensors[5],
            "action_batch": long_tensors[6],
            "action_offsets": long_tensors[7],
            "so_group_layout": (
                long_tensors[8],
                long_tensors[9],
                long_tensors[10],
                long_tensors[11],
            ),
            "sm_group_layout": (
                long_tensors[12],
                long_tensors[13],
                long_tensors[14],
                long_tensors[15],
            ),
            "n_graphs": len(states),
            "max_actions": max_actions,
            "max_so_group": max_so_group,
            "max_sm_group": max_sm_group,
        }

    @staticmethod
    def _weighted_edge_mean(
        source_h: torch.Tensor,
        source_index: torch.Tensor,
        target_index: torch.Tensor,
        edge_weight: torch.Tensor,
        n_targets: int,
    ) -> torch.Tensor:
        edge_weight = edge_weight.to(source_h.dtype)
        result = source_h.new_zeros((n_targets, source_h.shape[-1]))
        result.index_add_(0, target_index, source_h[source_index] * edge_weight)
        weight_sum = source_h.new_zeros((n_targets, 1))
        weight_sum.index_add_(0, target_index, edge_weight)
        return result / weight_sum.clamp_min(1.0e-6)

    def _apply_hetero_graph(
        self,
        op_h: torch.Tensor,
        machine_h: torch.Tensor,
        action_ops: torch.Tensor,
        action_machines: torch.Tensor,
        action_features: torch.Tensor,
        op_batch: torch.Tensor,
        machine_batch: torch.Tensor,
        action_batch: torch.Tensor,
        n_graphs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        processing = action_features[:, :1]
        starts = action_features[:, 1:2]
        op_counts_long = torch.bincount(action_ops, minlength=op_h.shape[0])
        op_counts = op_counts_long.clamp_min(1).to(op_h.dtype)
        ready_mask = op_counts_long > 0
        graph_ready_counts = (
            torch.bincount(op_batch[ready_mask], minlength=n_graphs)
            .clamp_min(1)
            .to(op_h.dtype)
        )
        graph_action_counts = torch.bincount(action_batch, minlength=n_graphs).to(
            op_h.dtype
        )
        graph_mean_options = graph_action_counts / graph_ready_counts
        option_ratio = op_counts.index_select(0, action_ops).unsqueeze(
            -1
        ) / graph_mean_options.index_select(0, action_batch).unsqueeze(-1).clamp_min(
            1.0e-6
        )
        compatibility = option_ratio / (1.0 + option_ratio)
        busy = machine_h[action_machines, :1].sigmoid()
        edge_input = torch.cat(
            [
                processing,
                starts,
                processing * starts,
                processing / (starts + 1.0e-8),
                compatibility,
                busy,
            ],
            dim=-1,
        )
        edge_weight = torch.sigmoid(self.hetero_edge_gate(edge_input))
        op_context = self._weighted_edge_mean(
            machine_h,
            action_machines,
            action_ops,
            edge_weight,
            op_h.shape[0],
        )
        machine_context = self._weighted_edge_mean(
            op_h,
            action_ops,
            action_machines,
            edge_weight,
            machine_h.shape[0],
        )
        op_delta = self.hetero_op_update(torch.cat([op_h, op_context], dim=-1))
        machine_delta = self.hetero_machine_update(
            torch.cat([machine_h, machine_context], dim=-1)
        )
        scale = torch.sigmoid(self.hetero_scale_logit)
        return op_h + scale * op_delta, machine_h + scale * machine_delta

    @staticmethod
    def _pool_mean_by_batch(
        x: torch.Tensor, batch: torch.Tensor, n_graphs: int
    ) -> torch.Tensor:
        sums = x.new_zeros((n_graphs, x.shape[-1]))
        sums.index_add_(0, batch, x)
        counts = (
            torch.bincount(batch, minlength=n_graphs)
            .clamp_min(1)
            .to(x.dtype)
            .unsqueeze(-1)
        )
        return sums / counts

    @staticmethod
    def _standardize_by_graph(
        x: torch.Tensor,
        batch: torch.Tensor,
        n_graphs: int,
    ) -> torch.Tensor:
        counts = (
            torch.bincount(batch, minlength=n_graphs)
            .clamp_min(1)
            .to(x.dtype)
            .unsqueeze(-1)
        )
        sums = x.new_zeros((n_graphs, x.shape[-1]))
        sums.index_add_(0, batch, x)
        means = sums / counts
        centered = x - means.index_select(0, batch)
        square_sums = x.new_zeros((n_graphs, x.shape[-1]))
        square_sums.index_add_(0, batch, centered.square())
        inv_std = torch.rsqrt(square_sums / counts + 1.0e-6)
        return (centered * inv_std.index_select(0, batch)).clamp(-5.0, 5.0)

    def _encode_batched_state_actions(
        self, states: List[Dict]
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        tuple[torch.Tensor, ...],
    ]:
        device = next(self.parameters()).device
        state = self._batch_states(states, device)
        n_graphs = int(state["n_graphs"])
        relative_op = self._standardize_by_graph(
            state["op_features"], state["op_batch"], n_graphs
        )
        relative_machine = self._standardize_by_graph(
            state["machine_features"], state["machine_batch"], n_graphs
        )
        relative_action = self._standardize_by_graph(
            state["action_features"], state["action_batch"], n_graphs
        )
        relative_scales = torch.sigmoid(self.relative_input_scale_logits)
        op_h = self.relative_input_norms[0](
            self.op_encoder(state["op_features"])
            + relative_scales[0] * self.relative_op_encoder(relative_op)
        )
        machine_h = self.relative_input_norms[1](
            self.machine_encoder(state["machine_features"])
            + relative_scales[1] * self.relative_machine_encoder(relative_machine)
        )
        action_feature_h = self.relative_input_norms[2](
            self.action_encoder(state["action_features"])
            + relative_scales[2] * self.relative_action_encoder(relative_action)
        )

        prev_op = state["prev_op"]
        next_op = state["next_op"]
        prev_mask = (prev_op >= 0).unsqueeze(-1)
        next_mask = (next_op >= 0).unsqueeze(-1)
        prev_h = op_h[prev_op.clamp_min(0)] * prev_mask
        next_h = op_h[next_op.clamp_min(0)] * next_mask
        precedence_input = torch.cat([op_h, prev_h, next_h], dim=-1)
        op_h = self.precedence_norm(
            op_h
            + self.precedence_gate(precedence_input)
            * self.precedence_update(precedence_input)
        )

        op_h, machine_h = self._apply_hetero_graph(
            op_h,
            machine_h,
            state["action_ops"],
            state["action_machines"],
            state["action_features"],
            state["op_batch"],
            state["machine_batch"],
            state["action_batch"],
            n_graphs,
        )
        action_h = self.action_init(
            torch.cat(
                [
                    op_h[state["action_ops"]],
                    machine_h[state["action_machines"]],
                    action_feature_h,
                ],
                dim=-1,
            )
        )

        action_h, op_h, machine_h = self.context_update(
            action_h,
            relative_action,
            op_h,
            machine_h,
            state["action_ops"],
            state["action_machines"],
            state["op_batch"],
            state["machine_batch"],
            state["operation_relation_density"],
            state["machine_relation_density"],
            state["operation_resource_features"],
            state["machine_resource_features"],
            state["action_resource_features"],
            state["resource_gate_features"],
        )
        action_h = self.candidate_context(
            action_h,
            state["competition_priority"],
            state["action_ops"],
            state["action_machines"],
            state["action_batch"],
            int(state["max_so_group"]),
            int(state["max_sm_group"]),
            state["so_group_layout"],
            state["sm_group_layout"],
            state["so_competition_density"],
            state["sm_competition_density"],
        )
        return (
            op_h,
            machine_h,
            action_h,
            state["op_batch"],
            state["machine_batch"],
            state["action_batch"],
            state["action_ops"],
            state["action_machines"],
            state["action_offsets"],
            int(state["max_actions"]),
            state["so_group_layout"],
        )

    def load_state_dict(self, state_dict, strict: bool = True, assign=False):
        legacy_prefixes = {
            "dual_relation_encoder": "context_update",
            "dual_competition": "candidate_context",
            "factor_energy_head": "dispatch_scores",
        }
        state_dict = self._translate_checkpoint_keys(state_dict, legacy_prefixes)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @staticmethod
    def _translate_checkpoint_keys(state_dict, prefixes):
        def translate(key):
            prefix, separator, suffix = key.partition(".")
            return prefixes.get(prefix, prefix) + separator + suffix

        if not any(key.partition(".")[0] in prefixes for key in state_dict):
            return state_dict

        translated = OrderedDict()
        for key, value in state_dict.items():
            target = translate(key)
            if target in translated:
                raise ValueError(f"Duplicate checkpoint parameter: {target}")
            translated[target] = value
        if hasattr(state_dict, "_metadata"):
            translated._metadata = {
                translate(key): value for key, value in state_dict._metadata.items()
            }
        return translated

    def _policy_logits(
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
        operation_group_layout: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        # Combine the operation and machine factors for action scoring.
        logits, _op_energy, _machine_energy, _match_energy = self.dispatch_scores(
            action_h,
            op_h,
            machine_h,
            action_ops,
            action_machines,
            op_batch,
            machine_batch,
            action_batch,
            n_graphs,
            operation_group_layout,
        )
        return logits

    def forward_batch_with_q(
        self, states: List[Dict]
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
    ]:
        (
            op_h,
            machine_h,
            action_h,
            op_batch,
            machine_batch,
            action_batch,
            action_ops,
            action_machines,
            action_offsets,
            max_actions,
            operation_group_layout,
        ) = self._encode_batched_state_actions(states)
        n_graphs = len(states)
        logits = self._policy_logits(
            action_h,
            op_h,
            machine_h,
            action_ops,
            action_machines,
            op_batch,
            machine_batch,
            action_batch,
            n_graphs,
            operation_group_layout,
        )
        q_values = self.q_head(action_h).squeeze(-1)
        value_input = torch.cat(
            [
                self._pool_mean_by_batch(op_h, op_batch, n_graphs),
                self._pool_mean_by_batch(machine_h, machine_batch, n_graphs),
                self._pool_mean_by_batch(action_h, action_batch, n_graphs),
            ],
            dim=-1,
        )
        values = self.value_head(value_input).squeeze(-1)
        return (
            logits,
            values,
            q_values,
            action_batch,
            action_offsets,
            max_actions,
        )

    def forward_batch(
        self, states: List[Dict]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int,]:
        (
            op_h,
            machine_h,
            action_h,
            op_batch,
            machine_batch,
            action_batch,
            action_ops,
            action_machines,
            action_offsets,
            max_actions,
            operation_group_layout,
        ) = self._encode_batched_state_actions(states)
        n_graphs = len(states)
        logits = self._policy_logits(
            action_h,
            op_h,
            machine_h,
            action_ops,
            action_machines,
            op_batch,
            machine_batch,
            action_batch,
            n_graphs,
            operation_group_layout,
        )
        value_input = torch.cat(
            [
                self._pool_mean_by_batch(op_h, op_batch, n_graphs),
                self._pool_mean_by_batch(machine_h, machine_batch, n_graphs),
                self._pool_mean_by_batch(action_h, action_batch, n_graphs),
            ],
            dim=-1,
        )
        values = self.value_head(value_input).squeeze(-1)
        return logits, values, action_batch, action_offsets, max_actions

    def forward(self, state: Dict) -> Tuple[torch.Tensor, torch.Tensor]:
        logits, values, _batch, _offsets, _max_actions = self.forward_batch([state])
        return logits, values[0]

    def forward_with_q(
        self, state: Dict
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (
            logits,
            values,
            q_values,
            _batch,
            _offsets,
            _max_actions,
        ) = self.forward_batch_with_q([state])
        return logits, values[0], q_values

    @torch.no_grad()
    def act(
        self, state: Dict, greedy: bool = False
    ) -> Tuple[int, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(state)
        dist = torch.distributions.Categorical(logits=logits)
        action = torch.argmax(logits) if greedy else dist.sample()
        return (
            int(action.item()),
            dist.log_prob(action).detach(),
            value.detach(),
        )

    def evaluate_action(
        self, state: Dict, action_index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logprob, entropy, value, q_value = self.evaluate_actions(
            [state], [action_index]
        )
        return logprob[0], entropy[0], value[0], q_value[0]

    def evaluate_actions(
        self, states: List[Dict], action_indices: List[int]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        (
            logits,
            values,
            q_values,
            action_batch,
            action_offsets,
            max_actions,
        ) = self.forward_batch_with_q(states)
        local_index = (
            torch.arange(logits.shape[0], device=logits.device)
            - action_offsets[action_batch]
        )
        padded_logits = logits.new_full((len(states), max_actions), float("-inf"))
        padded_logits[action_batch, local_index] = logits
        dist = torch.distributions.Categorical(logits=padded_logits)
        actions = torch.as_tensor(
            action_indices, dtype=torch.long, device=logits.device
        )
        q_selected = q_values[action_offsets + actions]
        return (
            dist.log_prob(actions),
            dist.entropy(),
            values,
            q_selected,
        )

    @torch.no_grad()
    def act_batch(
        self, states: List[Dict], greedy: bool = False
    ) -> Tuple[List[int], torch.Tensor, torch.Tensor]:
        if greedy:
            (
                logits,
                _values,
                action_batch,
                action_offsets,
                max_actions,
            ) = self.forward_batch(states)
            local_index = (
                torch.arange(logits.shape[0], device=logits.device)
                - action_offsets[action_batch]
            )
            padded_logits = logits.new_full((len(states), max_actions), float("-inf"))
            padded_logits[action_batch, local_index] = logits
            actions = torch.argmax(padded_logits, dim=-1)
            unused = logits.new_empty((0,))
            return actions.cpu().tolist(), unused, unused

        logits, values, action_batch, action_offsets, max_actions = self.forward_batch(
            states
        )
        local_index = (
            torch.arange(logits.shape[0], device=logits.device)
            - action_offsets[action_batch]
        )
        padded_logits = logits.new_full((len(states), max_actions), float("-inf"))
        padded_logits[action_batch, local_index] = logits
        dist = torch.distributions.Categorical(logits=padded_logits)
        actions = dist.sample()
        sampled = (
            torch.stack(
                [
                    actions.to(values.dtype),
                    dist.log_prob(actions),
                    values,
                ]
            )
            .detach()
            .cpu()
        )
        return (
            sampled[0].long().tolist(),
            sampled[1],
            sampled[2],
        )
