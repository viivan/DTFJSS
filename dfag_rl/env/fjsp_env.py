from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from .instance import FJSPInstance


@dataclass
class ScheduledOp:
    job: int
    pos: int
    op_id: int
    machine: int
    start: float
    finish: float
    proc_time: float


class FJSPEnv:
    ACTION_FEATURE_NAMES = ("processing_time_norm", "earliest_start_norm")

    def __init__(self, instance: FJSPInstance):
        self.instance = instance
        self.n_jobs = instance.n_jobs
        self.n_machines = instance.n_machines
        self._build_operation_index()
        self.reset()

    def _build_operation_index(self) -> None:
        self.op_job: List[int] = []
        self.op_pos: List[int] = []
        self.job_pos_to_op: Dict[Tuple[int, int], int] = {}
        for j, job in enumerate(self.instance.jobs):
            for k, _ in enumerate(job):
                op_id = len(self.op_job)
                self.op_job.append(j)
                self.op_pos.append(k)
                self.job_pos_to_op[j, k] = op_id
        self.n_ops = len(self.op_job)
        self.op_job_array = np.asarray(self.op_job, dtype=np.int64)
        self.op_pos_array = np.asarray(self.op_pos, dtype=np.int64)
        self.job_lengths = np.asarray(
            [len(job) for job in self.instance.jobs], dtype=np.int64
        )
        self.job_start_ops = np.concatenate(
            (
                np.zeros(1, dtype=np.int64),
                np.cumsum(self.job_lengths[:-1], dtype=np.int64),
            )
        )
        self.op_job_lengths = self.job_lengths[self.op_job_array]
        self.proc_times = np.full((self.n_ops, self.n_machines), -1.0, dtype=np.float32)
        self.min_proc = np.zeros(self.n_ops, dtype=np.float32)
        for j, job in enumerate(self.instance.jobs):
            for k, op in enumerate(job):
                op_id = self.job_pos_to_op[j, k]
                for m, p in op.items():
                    self.proc_times[op_id, m] = float(p)
                self.min_proc[op_id] = min(op.values())
        compatible = self.proc_times > 0
        self.option_counts = compatible.sum(axis=1, dtype=np.int64)
        if np.any(self.option_counts == 0):
            raise ValueError("Every operation must have at least one machine")
        self.mean_proc = (
            np.where(compatible, self.proc_times, 0.0).sum(axis=1, dtype=np.float32)
            / self.option_counts
        )
        max_job_length = int(self.job_lengths.max(initial=0))
        self.tail_machine_demand = np.zeros(
            (self.n_jobs, max_job_length + 1, self.n_machines), dtype=np.float32
        )
        self.tail_machine_mass = np.zeros_like(self.tail_machine_demand)
        self.tail_machine_scarce_demand = np.zeros_like(self.tail_machine_demand)
        for job, job_ops in enumerate(self.instance.jobs):
            for pos in range(len(job_ops) - 1, -1, -1):
                op_id = self.job_pos_to_op[job, pos]
                feasible = compatible[op_id]
                degree = float(self.option_counts[op_id])
                demand = np.where(
                    feasible, self.proc_times[op_id] / degree, 0.0
                ).astype(np.float32, copy=False)
                scarce_demand = np.where(
                    feasible, self.proc_times[op_id] / (degree * degree), 0.0
                ).astype(np.float32, copy=False)
                mass = feasible.astype(np.float32) / degree
                self.tail_machine_demand[job, pos] = (
                    self.tail_machine_demand[job, pos + 1] + demand
                )
                self.tail_machine_mass[job, pos] = (
                    self.tail_machine_mass[job, pos + 1] + mass
                )
                self.tail_machine_scarce_demand[job, pos] = (
                    self.tail_machine_scarce_demand[job, pos + 1] + scarce_demand
                )
        self.tail_min_by_job_pos: List[np.ndarray] = []
        for j, job in enumerate(self.instance.jobs):
            tails = np.zeros(len(job) + 1, dtype=np.float32)
            for pos in range(len(job)):
                total = 0.0
                for k in range(pos, len(job)):
                    total += float(self.min_proc[self.job_pos_to_op[j, k]])
                tails[pos] = total
            self.tail_min_by_job_pos.append(tails)
        self.tail_min_matrix = np.zeros(
            (self.n_jobs, max_job_length + 1), dtype=np.float32
        )
        for job, tails in enumerate(self.tail_min_by_job_pos):
            self.tail_min_matrix[job, : tails.size] = tails
        self.job_indices = np.arange(self.n_jobs, dtype=np.int64)
        prev = np.full(self.n_ops, -1, dtype=np.int64)
        nxt = np.full(self.n_ops, -1, dtype=np.int64)
        for j, job in enumerate(self.instance.jobs):
            for k in range(len(job)):
                op = self.job_pos_to_op[j, k]
                if k > 0:
                    prev[op] = self.job_pos_to_op[j, k - 1]
                if k + 1 < len(job):
                    nxt[op] = self.job_pos_to_op[j, k + 1]
        self.prev_op = prev
        self.next_op = nxt
        self.duration_scale = float(max(1.0, np.median(self.min_proc)))
        total_min_work = float(np.sum(self.min_proc, dtype=np.float64))
        longest_min_chain = float(
            max((tails[0] for tails in self.tail_min_by_job_pos), default=0.0)
        )
        self.horizon_scale = float(
            max(1.0, longest_min_chain, total_min_work / max(1, self.n_machines))
        )
        self.scale = float(max(1.0, total_min_work))

    def reset(self) -> dict:
        self.next_pos = np.zeros(self.n_jobs, dtype=np.int64)
        self.job_ready = np.zeros(self.n_jobs, dtype=np.float32)
        self.machine_available = np.zeros(self.n_machines, dtype=np.float32)
        self.machine_load = np.zeros(self.n_machines, dtype=np.float32)
        self.remaining_min_work = self.tail_min_matrix[:, 0].copy()
        self.current_job_future_demand = self.tail_machine_demand[:, 0].copy()
        self.current_job_future_mass = self.tail_machine_mass[:, 0].copy()
        self.current_job_scarce_demand = self.tail_machine_scarce_demand[:, 0].copy()
        self.current_future_demand = self.current_job_future_demand.sum(
            axis=0, dtype=np.float32
        )
        self.current_future_mass = self.current_job_future_mass.sum(
            axis=0, dtype=np.float32
        )
        self.current_scarce_demand = self.current_job_scarce_demand.sum(
            axis=0, dtype=np.float32
        )
        self.scheduled = np.zeros(self.n_ops, dtype=bool)
        self.schedule: List[ScheduledOp] = []
        self.done = False
        self._cached_actions: List[Tuple[int, int]] | None = None
        self._cached_action_arrays: Tuple[np.ndarray, np.ndarray] | None = None
        self._cached_group_layout = None
        return self.get_state()

    def _ready_ops(self) -> np.ndarray:
        active = self.next_pos < self.job_lengths
        return (self.job_start_ops[active] + self.next_pos[active]).astype(
            np.int64, copy=False
        )

    def _tail_min_from(self, job: int, pos: int) -> float:
        pos = min(max(0, int(pos)), int(self.job_lengths[job]))
        return float(self.tail_min_by_job_pos[job][pos])

    def _simple_lower_bound(
        self,
        next_pos: np.ndarray | None = None,
        job_ready: np.ndarray | None = None,
        machine_available: np.ndarray | None = None,
    ) -> float:
        next_pos = self.next_pos if next_pos is None else next_pos
        job_ready = self.job_ready if job_ready is None else job_ready
        machine_available = (
            self.machine_available if machine_available is None else machine_available
        )
        positions = np.clip(next_pos, 0, self.job_lengths)
        tails = self.tail_min_matrix[self.job_indices, positions].astype(
            np.float64, copy=False
        )
        ready = np.asarray(job_ready, dtype=np.float64)
        rem_total = float(tails.sum(dtype=np.float64))
        job_lb = float(np.max(ready + tails, initial=0.0))
        machine_lb = float(np.max(machine_available)) if len(machine_available) else 0.0
        average_lb = float(
            np.mean(machine_available) + rem_total / max(1, self.n_machines)
        )
        return max(job_lb, machine_lb, average_lb)

    # Enumerate feasible operation-machine pairs.
    def get_candidate_actions(self) -> List[Tuple[int, int]]:
        if self._cached_actions is not None:
            return self._cached_actions
        ready_ops = self._ready_ops()
        compatible = self.proc_times[ready_ops] > 0
        operation_group_ids, action_machines = np.nonzero(compatible)
        operation_group_ids = operation_group_ids.astype(np.int64, copy=False)
        action_machines = action_machines.astype(np.int64, copy=False)
        action_ops = ready_ops[operation_group_ids]
        operation_counts = compatible.sum(axis=1, dtype=np.int64)
        operation_starts = np.cumsum(operation_counts) - operation_counts
        operation_positions = (
            np.arange(action_ops.size, dtype=np.int64)
            - operation_starts[operation_group_ids]
        )
        machine_counts = np.bincount(action_machines, minlength=self.n_machines).astype(
            np.int64, copy=False
        )
        machine_order = np.argsort(action_machines, kind="stable")
        machine_starts = np.cumsum(machine_counts) - machine_counts
        sorted_machines = action_machines[machine_order]
        sorted_machine_positions = (
            np.arange(action_machines.size, dtype=np.int64)
            - machine_starts[sorted_machines]
        )
        machine_positions = np.empty_like(sorted_machine_positions)
        machine_positions[machine_order] = sorted_machine_positions
        actions = list(zip(action_ops.tolist(), action_machines.tolist()))
        self._cached_actions = actions
        self._cached_action_arrays = (action_ops, action_machines)
        self._cached_group_layout = (
            (
                operation_group_ids,
                operation_positions,
                operation_counts,
                np.full(operation_counts.shape, self.n_machines, dtype=np.int64),
            ),
            (
                action_machines,
                machine_positions,
                machine_counts,
                np.full(machine_counts.shape, ready_ops.size, dtype=np.int64),
            ),
        )
        return self._cached_actions

    def _candidate_arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._cached_action_arrays is None:
            self.get_candidate_actions()
        assert self._cached_action_arrays is not None
        return self._cached_action_arrays

    def _candidate_group_layout(self):
        if self._cached_group_layout is None:
            self.get_candidate_actions()
        assert self._cached_group_layout is not None
        return self._cached_group_layout

    @staticmethod
    def _group_percentile_rank(
        values: np.ndarray,
        compact_ids: np.ndarray,
        local_positions: np.ndarray,
        counts: np.ndarray,
    ) -> np.ndarray:
        if values.size == 0:
            return np.empty_like(values, dtype=np.float32)
        squeeze = values.ndim == 1
        values_2d = values[:, None] if squeeze else values
        max_count = int(counts.max(initial=1))
        packed = np.full(
            (counts.size, max_count, values_2d.shape[1]), np.nan, dtype=np.float32
        )
        packed[compact_ids, local_positions] = values_2d
        valid = np.isfinite(packed)
        queries = packed[:, :, None, :]
        keys = packed[:, None, :, :]
        valid_keys = valid[:, None, :, :]
        lower = np.sum((keys < queries) & valid_keys, axis=2)
        equal = np.sum((keys == queries) & valid_keys, axis=2)
        average_rank = lower + 0.5 * np.maximum(equal - 1, 0)
        denominator = np.maximum(counts - 1, 1)[:, None, None]
        percentiles = average_rank / denominator
        percentiles[counts <= 1] = 0.0
        result = percentiles[compact_ids, local_positions].astype(
            np.float32, copy=False
        )
        return result[:, 0] if squeeze else result

    def get_state(self) -> dict:
        actions = self.get_candidate_actions()
        if not actions and (not self.done):
            raise RuntimeError("No candidate actions before terminal state")
        remaining_by_job = np.maximum(0, self.job_lengths - self.next_pos)
        remaining_min_work = self.remaining_min_work
        active = remaining_min_work > 0
        active_mean_work = float(
            remaining_min_work[active].mean() if np.any(active) else 1.0
        )
        relative_remaining_work = np.log1p(
            remaining_min_work / max(active_mean_work, 1e-06)
        )
        job_future_demand = self.current_job_future_demand
        job_scarce_demand = self.current_job_scarce_demand
        future_demand = self.current_future_demand
        future_mass = self.current_future_mass
        scarce_demand = self.current_scarce_demand
        active_machines = future_mass > 0
        mean_demand = float(
            future_demand[active_machines].mean() if np.any(active_machines) else 1.0
        )
        mean_mass = float(
            future_mass[active_machines].mean() if np.any(active_machines) else 1.0
        )
        mean_scarce = float(
            scarce_demand[active_machines].mean() if np.any(active_machines) else 1.0
        )
        machine_demand_relation = np.log(
            (future_demand + 1e-06) / max(mean_demand, 1e-06)
        ).clip(-4.0, 4.0)
        machine_mass_relation = np.log(
            (future_mass + 1e-06) / max(mean_mass, 1e-06)
        ).clip(-4.0, 4.0)
        machine_scarcity_relation = np.log(
            (scarce_demand + 1e-06) / max(mean_scarce, 1e-06)
        ).clip(-4.0, 4.0)
        combined_pressure = 0.5 * (machine_demand_relation + machine_scarcity_relation)
        machine_resource_features = np.stack(
            [machine_demand_relation, machine_scarcity_relation, machine_mass_relation],
            axis=-1,
        ).astype(np.float32, copy=False)
        job_total_demand = job_future_demand.sum(axis=1, dtype=np.float32)
        job_bottleneck_exposure = (
            job_future_demand
            @ combined_pressure.astype(np.float32)
            / np.maximum(job_total_demand, 1e-06)
        )
        job_scarcity_share = job_scarce_demand.sum(
            axis=1, dtype=np.float32
        ) / np.maximum(job_total_demand, 1e-06)
        remaining_work_relation = np.log(
            (remaining_min_work + 1e-06) / max(active_mean_work, 1e-06)
        ).clip(-4.0, 4.0)
        operation_resource_features = np.stack(
            [
                remaining_work_relation[self.op_job_array],
                job_bottleneck_exposure[self.op_job_array],
                job_scarcity_share[self.op_job_array],
            ],
            axis=-1,
        ).astype(np.float32, copy=False)
        op_features = np.empty((self.n_ops, 3), dtype=np.float32)
        op_features[:, 0] = self.job_ready[self.op_job_array] / self.horizon_scale
        op_features[:, 1] = self.min_proc / self.duration_scale
        op_features[:, 2] = remaining_by_job[self.op_job_array] / self.op_job_lengths
        machine_features = np.empty((self.n_machines, 3), dtype=np.float32)
        total_load = float(np.sum(self.machine_load))
        machine_features[:, 0] = self.machine_available / self.horizon_scale
        mean_load = total_load / max(1, self.n_machines)
        machine_features[:, 1] = np.log1p(self.machine_load / max(mean_load, 1e-06))
        machine_features[:, 2] = 0.0
        action_ops, action_machines = self._candidate_arrays()
        so_group_layout, sm_group_layout = self._candidate_group_layout()
        so_compact, so_positions, so_counts, _so_capacities = so_group_layout
        _sm_compact, _sm_positions, sm_counts, _sm_capacities = sm_group_layout
        so_log_counts = np.log(np.maximum(so_counts, 1)).astype(np.float32)
        so_group_density = so_log_counts - float(so_log_counts.mean())
        operation_relation_density = np.zeros(self.n_ops, dtype=np.float32)
        operation_relation_density[self._ready_ops()] = so_group_density
        machine_log_counts = np.log(np.maximum(sm_counts, 1)).astype(np.float32)
        machine_relation_density = (
            machine_log_counts - float(machine_log_counts.mean())
        ).astype(np.float32, copy=False)
        active_machine_groups = sm_counts > 0
        sm_group_density = np.zeros(self.n_machines, dtype=np.float32)
        if np.any(active_machine_groups):
            active_logs = machine_log_counts[active_machine_groups]
            sm_group_density[active_machine_groups] = active_logs - float(
                active_logs.mean()
            )
        so_competition_density = so_group_density[so_compact]
        sm_competition_density = sm_group_density[action_machines]
        action_jobs = self.op_job_array[action_ops]
        competition_priority = relative_remaining_work[action_jobs].astype(
            np.float32, copy=False
        )
        processing = self.proc_times[action_ops, action_machines]
        starts = np.maximum(
            self.job_ready[action_jobs], self.machine_available[action_machines]
        )
        action_features = np.empty((len(actions), 2), dtype=np.float32)
        action_features[:, 0] = processing / self.duration_scale
        action_features[:, 1] = starts / self.horizon_scale
        ready_option_counts = self.option_counts[action_ops].astype(
            np.float32, copy=False
        )
        ect = starts + processing
        group_ect_sum = np.zeros(so_counts.size, dtype=np.float32)
        group_ect_min = np.full(so_counts.size, np.inf, dtype=np.float32)
        np.add.at(group_ect_sum, so_compact, ect)
        np.minimum.at(group_ect_min, so_compact, ect)
        group_ect_mean = group_ect_sum / np.maximum(so_counts, 1)
        ect_regret = (ect - group_ect_min[so_compact]) / np.maximum(
            group_ect_mean[so_compact], 1e-06
        )
        candidate_percentiles = self._group_percentile_rank(
            np.stack(
                [
                    ect,
                    combined_pressure[action_machines],
                    self.machine_available[action_machines],
                ],
                axis=-1,
            ),
            so_compact,
            so_positions,
            so_counts,
        )
        action_resource_features = np.stack(
            [
                ect_regret.clip(0.0, 4.0),
                candidate_percentiles[:, 0],
                candidate_percentiles[:, 1],
                candidate_percentiles[:, 2],
                1.0 / ready_option_counts,
            ],
            axis=-1,
        ).astype(np.float32, copy=False)
        mean_option_count = float(so_counts.mean())
        resource_gate_features = np.asarray(
            [
                mean_option_count / max(1, self.n_machines),
                float(np.std(combined_pressure[active_machines]))
                if np.any(active_machines)
                else 0.0,
                np.log1p(mean_option_count)
                / max(np.log1p(float(self.n_machines)), 1e-06),
            ],
            dtype=np.float32,
        )
        resource_gate_features[1] = np.clip(resource_gate_features[1], 0.0, 4.0)
        return {
            "op_features": op_features,
            "machine_features": machine_features,
            "action_ops": action_ops,
            "action_machines": action_machines,
            "action_features": action_features,
            "operation_resource_features": operation_resource_features,
            "machine_resource_features": machine_resource_features,
            "action_resource_features": action_resource_features,
            "resource_gate_features": resource_gate_features,
            "competition_priority": competition_priority,
            "operation_relation_density": operation_relation_density,
            "machine_relation_density": machine_relation_density,
            "so_competition_density": so_competition_density,
            "sm_competition_density": sm_competition_density,
            "so_group_layout": so_group_layout,
            "sm_group_layout": sm_group_layout,
            "prev_op": self.prev_op,
            "next_op": self.next_op,
        }

    def step(self, action_index: int) -> Tuple[dict | None, float, bool, dict]:
        if self.done:
            raise RuntimeError("step() called after done=True")
        actions = self.get_candidate_actions()
        if action_index < 0 or action_index >= len(actions):
            raise IndexError(
                f"Invalid action index {action_index}; candidate count={len(actions)}"
            )
        current_lb = self._simple_lower_bound()
        op, m = actions[action_index]
        j = self.op_job[op]
        pos = self.op_pos[op]
        p = float(self.proc_times[op, m])
        start = max(float(self.job_ready[j]), float(self.machine_available[m]))
        finish = start + p
        self.job_ready[j] = finish
        self.machine_available[m] = finish
        self.machine_load[m] += p
        self.next_pos[j] += 1
        next_pos = int(self.next_pos[j])
        next_demand = self.tail_machine_demand[j, next_pos]
        next_mass = self.tail_machine_mass[j, next_pos]
        next_scarce = self.tail_machine_scarce_demand[j, next_pos]
        self.current_future_demand += next_demand - self.current_job_future_demand[j]
        self.current_future_mass += next_mass - self.current_job_future_mass[j]
        self.current_scarce_demand += next_scarce - self.current_job_scarce_demand[j]
        np.maximum(self.current_future_demand, 0.0, out=self.current_future_demand)
        np.maximum(self.current_future_mass, 0.0, out=self.current_future_mass)
        np.maximum(self.current_scarce_demand, 0.0, out=self.current_scarce_demand)
        self.current_job_future_demand[j] = next_demand
        self.current_job_future_mass[j] = next_mass
        self.current_job_scarce_demand[j] = next_scarce
        self.remaining_min_work[j] = self.tail_min_by_job_pos[j][next_pos]
        self.scheduled[op] = True
        self.schedule.append(ScheduledOp(j, pos, op, m, start, finish, p))
        self._cached_actions = None
        self._cached_action_arrays = None
        self._cached_group_layout = None
        self.done = bool(np.all(self.next_pos >= self.job_lengths))
        next_lb = self._simple_lower_bound()
        reward = (current_lb - next_lb) / self.scale
        info = {
            "makespan": self.makespan(),
            "scheduled_op": op,
            "machine": m,
            "start": start,
            "finish": finish,
        }
        if self.done:
            reward += -self.makespan() / self.scale
            return (None, float(reward), True, info)
        return (self.get_state(), float(reward), False, info)

    def makespan(self) -> float:
        if not self.schedule:
            return 0.0
        return float(max((x.finish for x in self.schedule)))
