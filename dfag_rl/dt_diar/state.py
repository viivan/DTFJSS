from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict

from dfag_rl.env.instance import FJSPInstance


OperationKey = tuple[int, int]


class OperationStatus(str, Enum):
    WAITING = "WAITING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"


class MachineStatus(str, Enum):
    IDLE = "IDLE"
    BUSY = "BUSY"
    DOWN = "DOWN"


@dataclass
class OperationRuntime:
    key: OperationKey
    processing_times: Dict[int, float]
    release_time: float = 0.0
    status: OperationStatus = OperationStatus.WAITING
    assigned_machine: int | None = None
    start_time: float | None = None
    finish_time: float | None = None
    run_token: int = 0
    is_rush: bool = False
    paused: bool = False
    remaining_processing: float = 0.0
    segment_start: float | None = None
    processing_segments: list[list[float]] = field(default_factory=list)


@dataclass
class MachineRuntime:
    machine: int
    status: MachineStatus = MachineStatus.IDLE
    current_operation: OperationKey | None = None
    recovery_time: float | None = None
    outage_start: float | None = None
    planning_defer_until: float | None = None
    outages: list[tuple[float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class PlanEntry:
    operation: OperationKey
    machine: int
    start: float
    finish: float


@dataclass
class SchedulePlan:
    entries: Dict[OperationKey, PlanEntry]
    state_version: int
    plan_version: int
    source: str
    validated: bool = False

    @property
    def makespan(self) -> float:
        return max((entry.finish for entry in self.entries.values()), default=0.0)


@dataclass
class TwinState:
    n_machines: int
    now: float = 0.0
    state_version: int = 0
    operations: Dict[OperationKey, OperationRuntime] = field(default_factory=dict)
    machines: Dict[int, MachineRuntime] = field(default_factory=dict)
    job_lengths: Dict[int, int] = field(default_factory=dict)

    @classmethod
    def from_instance(cls, instance: FJSPInstance) -> "TwinState":
        state = cls(n_machines=instance.n_machines)
        state.machines = {
            machine: MachineRuntime(machine) for machine in range(instance.n_machines)
        }
        for job, route in enumerate(instance.jobs):
            state.job_lengths[job] = len(route)
            for position, processing_times in enumerate(route):
                key = (job, position)
                state.operations[key] = OperationRuntime(
                    key=key,
                    processing_times={
                        int(machine): float(duration)
                        for machine, duration in processing_times.items()
                    },
                )
        return state

    def add_rush_job(
        self,
        operations: list[dict[int, int]],
        release_time: float,
    ) -> int:
        job = max(self.job_lengths, default=-1) + 1
        self.job_lengths[job] = len(operations)
        for position, processing_times in enumerate(operations):
            key = (job, position)
            self.operations[key] = OperationRuntime(
                key=key,
                processing_times={
                    int(machine): float(duration)
                    for machine, duration in processing_times.items()
                },
                release_time=float(release_time),
                is_rush=True,
            )
        self.state_version += 1
        return job

    def unfinished(self) -> list[OperationRuntime]:
        return [
            operation
            for operation in self.operations.values()
            if operation.status != OperationStatus.COMPLETED
        ]

    def waiting(self) -> list[OperationRuntime]:
        return [
            operation
            for operation in self.operations.values()
            if operation.status == OperationStatus.WAITING
        ]

    def running(self) -> list[OperationRuntime]:
        return [
            operation
            for operation in self.operations.values()
            if operation.status == OperationStatus.RUNNING
        ]

    def completed(self) -> bool:
        return bool(self.operations) and not self.unfinished()

    def predecessor(self, key: OperationKey) -> OperationRuntime | None:
        job, position = key
        if position == 0:
            return None
        return self.operations[(job, position - 1)]

    def predecessor_ready_time(self, key: OperationKey) -> float:
        predecessor = self.predecessor(key)
        if predecessor is None:
            return max(self.now, self.operations[key].release_time)
        if predecessor.status == OperationStatus.COMPLETED:
            return max(self.now, float(predecessor.finish_time or self.now))
        if predecessor.status == OperationStatus.RUNNING:
            return max(self.now, float(predecessor.finish_time or self.now))
        return self.now

    def refresh_paused_predictions(self) -> None:
        for operation in self.running():
            if operation.paused:
                resource = self.machines[int(operation.assigned_machine)]
                ready = max(
                    self.now,
                    float(
                        resource.recovery_time
                        or resource.planning_defer_until
                        or self.now
                    ),
                )
                operation.finish_time = ready + operation.remaining_processing

    def operation_ready(self, key: OperationKey) -> bool:
        operation = self.operations[key]
        if operation.status != OperationStatus.WAITING:
            return False
        if operation.release_time > self.now:
            return False
        predecessor = self.predecessor(key)
        return predecessor is None or predecessor.status == OperationStatus.COMPLETED

    def snapshot(self, plan: SchedulePlan, event: dict | None = None) -> dict:
        waiting = self.waiting()
        active_machines = {
            machine
            for machine, resource in self.machines.items()
            if resource.status != MachineStatus.DOWN
        }
        m2o_edges = sum(
            machine in active_machines
            for operation in waiting
            for machine in operation.processing_times
        )
        o2o_edges = sum(
            (operation.key[0], operation.key[1] - 1) in self.operations
            and self.operations[(operation.key[0], operation.key[1] - 1)].status
            != OperationStatus.COMPLETED
            for operation in waiting
        )
        actions = [
            (operation.key, machine)
            for operation in waiting
            for machine in operation.processing_times
            if machine in active_machines
        ]
        by_operation: dict[OperationKey, int] = {}
        by_machine: dict[int, int] = {}
        for key, machine in actions:
            by_operation[key] = by_operation.get(key, 0) + 1
            by_machine[machine] = by_machine.get(machine, 0) + 1
        so_edges = sum(count * (count - 1) // 2 for count in by_operation.values())
        sm_edges = sum(count * (count - 1) // 2 for count in by_machine.values())
        a2a_edges = so_edges + sm_edges
        return {
            "timestamp": self.now,
            "state_version": self.state_version,
            "plan_version": plan.plan_version,
            "completed_operations": [
                list(operation.key)
                for operation in self.operations.values()
                if operation.status == OperationStatus.COMPLETED
            ],
            "running_operations": [list(operation.key) for operation in self.running()],
            "waiting_operations": [list(operation.key) for operation in waiting],
            "machine_states": {
                str(machine): resource.status.value
                for machine, resource in self.machines.items()
            },
            "event": event,
            "residual_graph": {
                "M2O_edges": int(m2o_edges),
                "O2O_edges": int(o2o_edges),
                "A2A_edges": int(a2a_edges),
                "A2A_SO_edges": int(so_edges),
                "A2A_SM_edges": int(sm_edges),
                "candidate_actions": len(actions),
            },
        }
