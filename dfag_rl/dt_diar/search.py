from __future__ import annotations
import copy
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable
from .solver import DFAGSolver
from .state import (
    MachineStatus,
    OperationKey,
    OperationStatus,
    PlanEntry,
    SchedulePlan,
    TwinState,
)


@dataclass
class ReschedulingCandidate:
    level: str
    release_fraction: float
    delta: float
    released_operations: set[OperationKey]
    captured_influence: float
    plan: SchedulePlan
    makespan: float
    start_deviation: float
    machine_reassignment: float
    feasible: bool
    errors: list[str] = field(default_factory=list)


@dataclass
class ReschedulingSearchResult:
    plan: SchedulePlan
    selected_level: str
    selected_release_fraction: float
    search_time_ms: float
    state_version: int
    candidates: list[ReschedulingCandidate]
    influence: dict[OperationKey, dict[str, float]]
    release_path: list[tuple[str, float, set[OperationKey]]]
    metadata: dict


@dataclass
class ProjectedState:
    state: TwinState
    prefix_entries: dict[OperationKey, PlanEntry]


class ReschedulingSearch:
    SEGMENT_COUNT = 4
    O2O_DECAY = 0.6
    SEGMENT_TIE_BREAK = "earliest"

    @staticmethod
    def _common_metrics(
        active: SchedulePlan, candidate: SchedulePlan, initial_makespan: float
    ) -> tuple[float, float]:
        common = set(active.entries) & set(candidate.entries)
        start_deviation = (
            sum(
                (
                    abs(active.entries[key].start - candidate.entries[key].start)
                    for key in common
                )
            )
            / max(1, len(common))
            / max(1.0, initial_makespan)
        )
        reassignment = sum(
            (
                active.entries[key].machine != candidate.entries[key].machine
                for key in common
            )
        ) / max(1, len(common))
        return (start_deviation, reassignment)

    @staticmethod
    def _serial_plan(
        state: TwinState,
        active: SchedulePlan,
        guidance: SchedulePlan,
        released: set[OperationKey],
        plan_version: int,
    ) -> SchedulePlan:
        assigned: dict[OperationKey, int] = {}
        priority: dict[OperationKey, float] = {}
        for operation in state.waiting():
            key = operation.key
            source = (
                guidance.entries[key]
                if key in released or key not in active.entries
                else active.entries[key]
            )
            assigned[key] = source.machine
            priority[key] = source.start
        machine_ready: dict[int, float] = {}
        for machine, resource in state.machines.items():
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
            machine_ready[machine] = ready
        routes = {
            job: [
                (job, position)
                for position in range(state.job_lengths[job])
                if state.operations[job, position].status == OperationStatus.WAITING
            ]
            for job in state.job_lengths
        }
        routes = {job: route for job, route in routes.items() if route}
        indices = {job: 0 for job in routes}
        job_ready = {
            job: state.predecessor_ready_time(route[0]) for job, route in routes.items()
        }
        entries: dict[OperationKey, PlanEntry] = {}
        while len(entries) < len(assigned):
            eligible = [
                route[indices[job]]
                for job, route in routes.items()
                if indices[job] < len(route)
            ]
            key = min(eligible, key=lambda operation: (priority[operation], operation))
            job = key[0]
            operation = state.operations[key]
            machine = assigned[key]
            start = max(
                machine_ready[machine],
                job_ready[job],
                operation.release_time,
                state.now,
            )
            finish = start + operation.processing_times[machine]
            entries[key] = PlanEntry(key, machine, start, finish)
            machine_ready[machine] = finish
            job_ready[job] = finish
            indices[job] += 1
        return SchedulePlan(
            entries=entries,
            state_version=state.state_version,
            plan_version=plan_version,
            source="DT_DIAR",
        )

    @staticmethod
    def _plan_sequence(
        state: TwinState, plan: SchedulePlan, machine: int
    ) -> list[PlanEntry]:
        return sorted(
            (
                entry
                for key, entry in plan.entries.items()
                if key in state.operations
                and state.operations[key].status == OperationStatus.WAITING
                and (entry.machine == machine)
            ),
            key=lambda entry: (entry.start, entry.operation),
        )

    @classmethod
    def _dispatch_projected(cls, state: TwinState, plan: SchedulePlan) -> None:
        while True:
            started = False
            for machine, resource in state.machines.items():
                if resource.status != MachineStatus.IDLE:
                    continue
                sequence = cls._plan_sequence(state, plan, machine)
                if not sequence:
                    continue
                entry = sequence[0]
                if entry.start > state.now + 1e-08 or not state.operation_ready(
                    entry.operation
                ):
                    continue
                operation = state.operations[entry.operation]
                operation.status = OperationStatus.RUNNING
                operation.assigned_machine = machine
                operation.start_time = state.now
                operation.finish_time = state.now + operation.processing_times[machine]
                resource.status = MachineStatus.BUSY
                resource.current_operation = operation.key
                started = True
            if not started:
                return

    @staticmethod
    def _finish_due_operations(state: TwinState) -> None:
        for operation in state.operations.values():
            if (
                operation.status == OperationStatus.RUNNING
                and (not operation.paused)
                and (operation.finish_time is not None)
                and (operation.finish_time <= state.now + 1e-08)
            ):
                operation.status = OperationStatus.COMPLETED
                resource = state.machines[int(operation.assigned_machine)]
                resource.current_operation = None
                resource.status = (
                    MachineStatus.DOWN
                    if resource.recovery_time is not None
                    and state.now < resource.recovery_time
                    else MachineStatus.IDLE
                )
                state.state_version += 1

    @classmethod
    def _advance(
        cls, state: TwinState, plan: SchedulePlan, target: float
    ) -> ProjectedState:
        projected = copy.deepcopy(state)
        originally_waiting = {operation.key for operation in projected.waiting()}
        while projected.now < target - 1e-08:
            cls._finish_due_operations(projected)
            cls._dispatch_projected(projected, plan)
            next_times = [target]
            next_times.extend(
                (
                    float(operation.finish_time)
                    for operation in projected.running()
                    if operation.finish_time is not None
                    and operation.finish_time > projected.now + 1e-08
                )
            )
            for machine, resource in projected.machines.items():
                if resource.status != MachineStatus.IDLE:
                    continue
                sequence = cls._plan_sequence(projected, plan, machine)
                if (
                    sequence
                    and projected.operation_ready(sequence[0].operation)
                    and (sequence[0].start > projected.now + 1e-08)
                ):
                    next_times.append(sequence[0].start)
            next_time = min(next_times)
            if next_time <= projected.now + 1e-08:
                break
            projected.now = min(target, next_time)
        cls._finish_due_operations(projected)
        cls._dispatch_projected(projected, plan)
        prefix: dict[OperationKey, PlanEntry] = {}
        for key in originally_waiting:
            operation = projected.operations[key]
            if operation.status == OperationStatus.WAITING:
                continue
            prefix[key] = PlanEntry(
                operation=key,
                machine=int(operation.assigned_machine),
                start=float(operation.start_time or state.now),
                finish=float(operation.finish_time or projected.now),
            )
        return ProjectedState(projected, prefix)

    @staticmethod
    def _combine_plan(
        original: TwinState,
        prefix: dict[OperationKey, PlanEntry],
        future: SchedulePlan,
        plan_version: int,
        source: str,
    ) -> SchedulePlan:
        return SchedulePlan(
            entries={**prefix, **future.entries},
            state_version=original.state_version,
            plan_version=plan_version,
            source=source,
        )

    @staticmethod
    def _events(event: dict) -> list[dict]:
        if event.get("type") == "COMPOSITE_EVENT":
            return [dict(item) for item in event.get("events", [])]
        return [event]

    @staticmethod
    def _available_machines(state: TwinState, key: OperationKey) -> set[int]:
        return {
            machine
            for machine in state.operations[key].processing_times
            if state.machines[machine].status != MachineStatus.DOWN
        }

    @staticmethod
    def _directly_affected(
        state: TwinState, active: SchedulePlan, event: dict
    ) -> set[OperationKey]:
        direct = {
            operation.key
            for operation in state.waiting()
            if operation.key not in active.entries
        }
        for atomic in ReschedulingSearch._events(event):
            if atomic["type"] == "MACHINE_FAILED_TEMP":
                failed = int(atomic["machine"])
                direct.update(
                    (
                        operation.key
                        for operation in state.waiting()
                        if operation.key in active.entries
                        and active.entries[operation.key].machine == failed
                    )
                )
        return direct

    @classmethod
    def _raw_influence_scores(
        cls, state: TwinState, active: SchedulePlan, event: dict
    ) -> dict[OperationKey, dict[str, float]]:
        waiting = sorted((operation.key for operation in state.waiting()))
        direct_set = cls._directly_affected(state, active, event)
        atomic_events = cls._events(event)
        direct = {key: float(key in direct_set) for key in waiting}
        so: dict[OperationKey, float] = {}
        for key in waiting:
            compatible = set(state.operations[key].processing_times)
            if not compatible:
                so[key] = 0.0
            else:
                contributions = [
                    1.0 / len(compatible)
                    for atomic in atomic_events
                    if atomic["type"] in {"MACHINE_FAILED_TEMP", "MACHINE_RECOVERED"}
                    and int(atomic["machine"]) in compatible
                ]
                if (
                    any(
                        (atomic["type"] == "ORDER_RELEASED" for atomic in atomic_events)
                    )
                    and key in direct_set
                ):
                    contributions.append(1.0)
                so[key] = max(contributions, default=0.0)
        base_load = {machine: 0.0 for machine in state.machines}
        for key, entry in active.entries.items():
            if (
                key in state.operations
                and state.operations[key].status == OperationStatus.WAITING
            ):
                base_load[entry.machine] += max(0.0, entry.finish - entry.start)
        transferred = {machine: 0.0 for machine in state.machines}
        transfer_seeds = set(direct_set)
        recovered = {
            int(atomic["machine"])
            for atomic in atomic_events
            if atomic["type"] == "MACHINE_RECOVERED"
        }
        if recovered:
            transfer_seeds.update(
                (
                    key
                    for key in waiting
                    if recovered & set(state.operations[key].processing_times)
                )
            )
        for key in transfer_seeds:
            available = cls._available_machines(state, key)
            if not available:
                continue
            operation = state.operations[key]
            share = 1.0 / len(available)
            for machine in available:
                transferred[machine] += operation.processing_times[machine] * share
        pressure = {
            machine: transferred[machine]
            / max(1.0, base_load[machine] + transferred[machine])
            for machine in state.machines
        }
        sm: dict[OperationKey, float] = {}
        for key in waiting:
            available = cls._available_machines(state, key)
            sm[key] = (
                sum((pressure[machine] for machine in available)) / len(available)
                if available
                else 1.0
            )
        propagation: dict[OperationKey, float] = {}
        for key in waiting:
            predecessor = (key[0], key[1] - 1)
            if predecessor not in propagation:
                propagation[key] = 0.0
                continue
            predecessor_base = max(
                direct[predecessor],
                so[predecessor],
                sm[predecessor],
                propagation[predecessor],
            )
            propagation[key] = cls.O2O_DECAY * predecessor_base
        result: dict[OperationKey, dict[str, float]] = {}
        for key in waiting:
            total = direct[key] + so[key] + sm[key] + propagation[key]
            result[key] = {
                "direct": direct[key],
                "so": so[key],
                "sm": sm[key],
                "o2o": propagation[key],
                "total": total,
            }
        return result

    @classmethod
    def influence_scores(cls, state, active, event):
        waiting = sorted((o.key for o in state.waiting()))
        raw = cls._raw_influence_scores(state, active, event)
        result = {}
        for key in waiting:
            direct = raw[key]["direct"]
            so = raw[key]["so"]
            sm = raw[key]["sm"]
            predecessor = (key[0], key[1] - 1)
            o2o = (
                cls.O2O_DECAY
                * max((result[predecessor][r] for r in ["direct", "so", "sm", "o2o"]))
                if predecessor in result
                else 0.0
            )
            result[key] = {
                "direct": direct,
                "so": so,
                "sm": sm,
                "o2o": o2o,
                "total": direct + so + sm + o2o,
                "raw_so": raw[key]["so"],
                "raw_sm": raw[key]["sm"],
            }
        return result

    @classmethod
    def _choose_candidate(cls, feasible):
        original_key = lambda c: (
            c.makespan,
            c.machine_reassignment,
            c.start_deviation,
            len(c.released_operations),
            c.level,
        )
        return min(feasible, key=original_key)

    @classmethod
    def release_path(
        cls, state: TwinState, active: SchedulePlan, event: dict
    ) -> tuple[
        dict[OperationKey, dict[str, float]], list[tuple[str, float, set[OperationKey]]]
    ]:
        scores = cls.influence_scores(state, active, event)
        waiting = set(scores)
        # Release directly affected operations before expanding the search.
        mandatory = cls._directly_affected(state, active, event)
        ranked = sorted(
            waiting - mandatory, key=lambda key: (-scores[key]["total"], key)
        )
        path: list[tuple[str, float, set[OperationKey]]] = [
            ("SAFE", 0.0, set(mandatory))
        ]
        previous = set(mandatory)
        impacts = [scores[key]["total"] for key in ranked]
        # Divide ranked influence scores into adaptive groups.
        boundaries = cls._optimal_segment_boundaries(impacts, cls.SEGMENT_COUNT)
        for index, boundary in enumerate(boundaries, start=1):
            released = set(mandatory)
            released.update(ranked[:boundary])
            released.update(previous)
            release_fraction = boundary / max(1, len(ranked))
            if released != previous:
                path.append((f"ADAPTIVE_{index}", release_fraction, released))
                previous = set(released)
        full = set(waiting)
        if full != previous or len(path) == 1:
            path.append(("FULL", 1.0, full))
        return (scores, path)

    @classmethod
    def _optimal_segment_boundaries(
        cls, impacts: list[float], segment_count: int
    ) -> list[int]:
        n_items = len(impacts)
        n_segments = min(max(1, int(segment_count)), n_items)
        if n_items <= 1:
            return []
        transformed = [math.sqrt(max(0.0, float(value))) for value in impacts]
        prefix = [0.0]
        prefix_sq = [0.0]
        for numeric in transformed:
            prefix.append(prefix[-1] + numeric)
            prefix_sq.append(prefix_sq[-1] + numeric * numeric)

        def squared_error(start: int, end: int) -> float:
            count = end - start
            total = prefix[end] - prefix[start]
            total_sq = prefix_sq[end] - prefix_sq[start]
            return max(0.0, total_sq - total * total / count)

        target_length = n_items / n_segments
        previous: dict[int, tuple[float, float, tuple[int, ...]]] = {0: (0.0, 0.0, ())}

        def ordering(option: tuple[float, float, tuple[int, ...]]) -> tuple:
            cost, balance, boundaries = option
            if cls.SEGMENT_TIE_BREAK == "earliest":
                return (cost, boundaries)
            if cls.SEGMENT_TIE_BREAK == "balanced":
                return (cost, balance, boundaries)
            if cls.SEGMENT_TIE_BREAK == "latest":
                return (cost, tuple((-value for value in boundaries)))
            raise ValueError("SEGMENT_TIE_BREAK must be earliest, balanced, or latest")

        for group in range(1, n_segments + 1):
            current: dict[int, tuple[float, float, tuple[int, ...]]] = {}
            for end in range(group, n_items + 1):
                options = []
                for start in range(group - 1, end):
                    if start not in previous:
                        continue
                    cost, balance, boundaries = previous[start]
                    segment_length = end - start
                    options.append(
                        (
                            cost + squared_error(start, end),
                            balance + (segment_length - target_length) ** 2,
                            boundaries + (end,),
                        )
                    )
                current[end] = min(options, key=ordering)
            previous = current
        return list(previous[n_items][2][:-1])

    @staticmethod
    def _observable_state(state: TwinState, defer_until: float) -> TwinState:
        observable = copy.deepcopy(state)
        observable.refresh_paused_predictions()
        down = {
            machine
            for machine, resource in observable.machines.items()
            if resource.status == MachineStatus.DOWN
        }
        for operation in observable.waiting():
            available = {
                machine: duration
                for machine, duration in operation.processing_times.items()
                if machine not in down
            }
            if available:
                operation.processing_times = available
                continue
            for machine in operation.processing_times:
                if machine in down:
                    observable.machines[machine].recovery_time = max(
                        float(
                            observable.machines[machine].recovery_time or defer_until
                        ),
                        defer_until,
                    )
        return observable

    @staticmethod
    def _constrained_state(
        observable: TwinState, active: SchedulePlan, released: set[OperationKey]
    ) -> TwinState:
        constrained = copy.deepcopy(observable)
        for operation in constrained.waiting():
            if operation.key in released:
                continue
            entry = active.entries.get(operation.key)
            if entry is None or entry.machine not in operation.processing_times:
                continue
            operation.processing_times = {
                entry.machine: operation.processing_times[entry.machine]
            }
        return constrained

    def search(
        self,
        state: TwinState,
        active: SchedulePlan,
        solver: DFAGSolver,
        event: dict,
        initial_makespan: float,
        plan_version: int,
        validate: Callable[[SchedulePlan, TwinState], list[str]],
        planning_window: float,
    ) -> ReschedulingSearchResult:
        started = time.perf_counter()
        captured_version = state.state_version
        defer_until = state.now + planning_window
        scores, path = self.release_path(state, active, event)
        observable = self._observable_state(state, defer_until)
        specifications: list[
            tuple[
                str,
                float,
                float,
                set[OperationKey],
                TwinState,
                dict[OperationKey, object],
            ]
        ] = [
            (level, release_fraction, 0.0, released, observable, {})
            for level, release_fraction, released in path
        ]
        with ThreadPoolExecutor(max_workers=min(5, len(specifications))) as pool:
            states = list(
                pool.map(
                    lambda item: self._constrained_state(item[4], active, item[3]),
                    specifications,
                )
            )
        # Solve all residual candidates in one batch.
        guidance = solver.solve_residual_batch(states, [plan_version] * len(states))
        total_mass = sum((values["total"] for values in scores.values()))
        candidates: list[ReschedulingCandidate] = []
        for (
            level,
            release_fraction,
            delta,
            released,
            candidate_state,
            prefix,
        ), dfag in zip(specifications, guidance):
            try:
                future = self._serial_plan(
                    candidate_state, active, dfag, released, plan_version
                )

                def complete_plan(suffix):
                    if not prefix:
                        return suffix
                    return self._combine_plan(
                        observable, prefix, suffix, plan_version, f"DT_DIAR_{level}"
                    )

                plan = complete_plan(future)
                plan = self._refine_candidate(
                    candidate_state,
                    active,
                    future,
                    released,
                    plan_version,
                    complete_plan,
                    lambda candidate: validate(candidate, observable),
                    initial_makespan,
                )
                plan.source = f"DT_DIAR_{level}"
                errors = validate(plan, observable)
                deviation, reassignment = self._common_metrics(
                    active, plan, initial_makespan
                )
                captured_mass = sum((scores[key]["total"] for key in released))
                candidates.append(
                    ReschedulingCandidate(
                        level=level,
                        release_fraction=release_fraction,
                        delta=delta,
                        released_operations=set(released),
                        captured_influence=captured_mass / total_mass
                        if total_mass > 0.0
                        else float(len(released) == len(scores)),
                        plan=plan,
                        makespan=plan.makespan,
                        start_deviation=deviation,
                        machine_reassignment=reassignment,
                        feasible=not errors,
                        errors=errors,
                    )
                )
            except (KeyError, ValueError) as exc:
                candidates.append(
                    ReschedulingCandidate(
                        level=level,
                        release_fraction=release_fraction,
                        delta=delta,
                        released_operations=set(released),
                        captured_influence=0.0,
                        plan=SchedulePlan(
                            {},
                            captured_version,
                            plan_version,
                            f"DT_DIAR_{level}_FAILED",
                        ),
                        makespan=float("inf"),
                        start_deviation=float("inf"),
                        machine_reassignment=float("inf"),
                        feasible=False,
                        errors=[str(exc)],
                    )
                )
        feasible = [candidate for candidate in candidates if candidate.feasible]
        if not feasible:
            raise ValueError("DT-DIAR produced no feasible candidate")
        chosen = self._choose_candidate(feasible)
        minimum_cmax = min((c.makespan for c in feasible))
        return ReschedulingSearchResult(
            plan=chosen.plan,
            selected_level=chosen.level,
            selected_release_fraction=chosen.release_fraction,
            search_time_ms=1000.0 * (time.perf_counter() - started),
            state_version=captured_version,
            candidates=candidates,
            influence=scores,
            release_path=[
                (level, release_fraction, released)
                for level, release_fraction, _delta, released, _state, _prefix in specifications
            ],
            metadata={
                "method": "DT-DIAR",
                "candidate_optimality": "exact_on_discrete_release_path",
                "release_boundary_method": "sqrt_influence_four_segment_least_squares",
                "o2o_propagation_decay": self.O2O_DECAY,
                "candidate_selection": "minimum_predicted_makespan",
                "minimum_candidate_cmax": minimum_cmax,
                "selected_candidate_relative_regret": chosen.makespan
                / max(1e-12, minimum_cmax)
                - 1.0,
                "candidate_tie_break": [
                    "machine_reassignment_rate",
                    "start_time_deviation",
                    "released_operation_count",
                    "level",
                ],
                "batch_decoding": True,
                "fault_response": "immediate",
                "non_fault_commit_timing": "immediate",
                "running_operations_at_decision": len(state.running()),
                "planning_execution_semantics": "running_operations_locked_and_continue",
            },
        )
