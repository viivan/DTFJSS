from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Sequence
import numpy as np
import torch
from dfag_rl.env.fjsp_env import FJSPEnv
from dfag_rl.env.instance import FJSPInstance
from dfag_rl.checkpoint import load_checkpoint
from .state import (
    MachineStatus,
    OperationKey,
    OperationStatus,
    PlanEntry,
    SchedulePlan,
    TwinState,
)


@dataclass
class ResidualProblem:
    instance: FJSPInstance
    operation_map: Dict[OperationKey, OperationKey]
    job_ready: list[float]
    machine_ready: list[float]


class ResidualBuilder:
    def build(self, state: TwinState) -> ResidualProblem:
        jobs: list[list[dict[int, int]]] = []
        operation_map: Dict[OperationKey, OperationKey] = {}
        job_ready: list[float] = []
        for job in sorted(state.job_lengths):
            route: list[dict[int, int]] = []
            original_keys: list[OperationKey] = []
            for position in range(state.job_lengths[job]):
                operation = state.operations[job, position]
                if operation.status != OperationStatus.WAITING:
                    continue
                original_compatible = {
                    machine: int(duration)
                    for machine, duration in operation.processing_times.items()
                }
                currently_available = {
                    machine: duration
                    for machine, duration in original_compatible.items()
                    if not (
                        state.machines[machine].status == MachineStatus.DOWN
                        and state.machines[machine].recovery_time is None
                    )
                }
                compatible = (
                    currently_available if currently_available else original_compatible
                )
                if not compatible:
                    raise ValueError(f"No compatible machine for {operation.key}")
                route.append(compatible)
                original_keys.append(operation.key)
            if not route:
                continue
            residual_job = len(jobs)
            jobs.append(route)
            job_ready.append(state.predecessor_ready_time(original_keys[0]))
            for position, original in enumerate(original_keys):
                operation_map[residual_job, position] = original
        machine_ready: list[float] = []
        for machine in range(state.n_machines):
            resource = state.machines[machine]
            ready = state.now
            if resource.current_operation is not None:
                running = state.operations[resource.current_operation]
                ready = max(ready, float(running.finish_time or state.now))
            if resource.status == MachineStatus.DOWN:
                ready = max(
                    ready,
                    float(
                        resource.recovery_time
                        or resource.planning_defer_until
                        or state.now
                    ),
                )
            machine_ready.append(ready)
        return ResidualProblem(
            instance=FJSPInstance(
                jobs=jobs,
                n_machines=state.n_machines,
                name=f"residual_v{state.state_version}",
            ),
            operation_map=operation_map,
            job_ready=job_ready,
            machine_ready=machine_ready,
        )


# Use the same trained policy for initial and residual scheduling.
class DFAGSolver:
    def __init__(self, checkpoint: str, device: torch.device) -> None:
        self.model, _ = load_checkpoint(checkpoint, device)
        self.model.eval()
        self.device = device
        self.builder = ResidualBuilder()

    @torch.no_grad()
    def solve_initial(
        self, instance: FJSPInstance, plan_version: int = 1
    ) -> SchedulePlan:
        env = FJSPEnv(instance)
        state = env.reset()
        while True:
            action, _logprob, _value = self.model.act(state, greedy=True)
            state, _reward, done, _info = env.step(action)
            if done:
                break
        entries = {
            (operation.job, operation.pos): PlanEntry(
                operation=(operation.job, operation.pos),
                machine=operation.machine,
                start=float(operation.start),
                finish=float(operation.finish),
            )
            for operation in env.schedule
        }
        return SchedulePlan(
            entries=entries,
            state_version=0,
            plan_version=plan_version,
            source="INITIAL_DFAG_RL",
            validated=True,
        )

    @torch.no_grad()
    def solve_residual(self, state: TwinState, plan_version: int) -> SchedulePlan:
        residual = self.builder.build(state)
        if not residual.instance.jobs:
            return SchedulePlan(
                entries={},
                state_version=state.state_version,
                plan_version=plan_version,
                source="DFAG_RL_RESIDUAL",
                validated=True,
            )
        env = FJSPEnv(residual.instance)
        env.reset()
        env.job_ready = np.asarray(residual.job_ready, dtype=np.float64)
        env.machine_available = np.asarray(residual.machine_ready, dtype=np.float64)
        model_state = env.get_state()
        while True:
            action, _logprob, _value = self.model.act(model_state, greedy=True)
            model_state, _reward, done, _info = env.step(action)
            if done:
                break
        entries: Dict[OperationKey, PlanEntry] = {}
        for scheduled in env.schedule:
            original = residual.operation_map[scheduled.job, scheduled.pos]
            entries[original] = PlanEntry(
                operation=original,
                machine=scheduled.machine,
                start=float(scheduled.start),
                finish=float(scheduled.finish),
            )
        return SchedulePlan(
            entries=entries,
            state_version=state.state_version,
            plan_version=plan_version,
            source="DFAG_RL_RESIDUAL",
        )

    @torch.no_grad()
    def solve_residual_batch(
        self, states: Sequence[TwinState], plan_versions: Sequence[int]
    ) -> list[SchedulePlan]:
        if len(states) != len(plan_versions):
            raise ValueError("states and plan_versions must have equal length")
        if not states:
            return []
        residuals = [self.builder.build(state) for state in states]
        results: list[SchedulePlan | None] = [None] * len(states)
        active: list[tuple[int, FJSPEnv]] = []
        for index, (state, residual, plan_version) in enumerate(
            zip(states, residuals, plan_versions)
        ):
            if not residual.instance.jobs:
                results[index] = SchedulePlan(
                    entries={},
                    state_version=state.state_version,
                    plan_version=plan_version,
                    source="DFAG_RL_RESIDUAL",
                    validated=True,
                )
                continue
            env = FJSPEnv(residual.instance)
            env.reset()
            env.job_ready = np.asarray(residual.job_ready, dtype=np.float64)
            env.machine_available = np.asarray(residual.machine_ready, dtype=np.float64)
            active.append((index, env))
        while active:
            model_states = [env.get_state() for _index, env in active]
            actions, _logprobs, _values = self.model.act_batch(
                model_states, greedy=True
            )
            remaining: list[tuple[int, FJSPEnv]] = []
            for (index, env), action in zip(active, actions):
                _state, _reward, done, _info = env.step(action)
                if not done:
                    remaining.append((index, env))
                    continue
                residual = residuals[index]
                entries: Dict[OperationKey, PlanEntry] = {}
                for scheduled in env.schedule:
                    original = residual.operation_map[scheduled.job, scheduled.pos]
                    entries[original] = PlanEntry(
                        operation=original,
                        machine=scheduled.machine,
                        start=float(scheduled.start),
                        finish=float(scheduled.finish),
                    )
                results[index] = SchedulePlan(
                    entries=entries,
                    state_version=states[index].state_version,
                    plan_version=plan_versions[index],
                    source="DFAG_RL_RESIDUAL",
                )
            active = remaining
        if any((plan is None for plan in results)):
            raise RuntimeError("Batched residual solver left an unfinished plan")
        return [plan for plan in results if plan is not None]
