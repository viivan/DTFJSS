from __future__ import annotations

import copy
import heapq
from dataclasses import dataclass

from dfag_rl.env.instance import FJSPInstance

from .search import ReschedulingSearch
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
class ExperimentResult:
    scenario: str
    policy: str
    final_status: str
    initial_makespan: float
    dynamic_makespan: float
    reschedule_count: int
    total_solve_time_ms: float
    mean_solve_time_ms: float
    start_time_deviation: float
    mean_start_time_deviation: float
    machine_reassignment_rate: float
    mean_machine_reassignment_rate: float
    violation_count: int
    violations: list[str]
    trigger_evaluations: int
    snapshots: list[dict]
    audit: list[dict]
    actual_schedule: list[dict]


class PlanValidator:
    EPS = 1e-4

    def validate(self, candidate: SchedulePlan, state: TwinState) -> list[str]:
        errors: list[str] = []
        expected = {operation.key for operation in state.waiting()}
        if set(candidate.entries) != expected:
            missing = expected - set(candidate.entries)
            extra = set(candidate.entries) - expected
            if missing:
                errors.append(f"missing operations: {sorted(missing)}")
            if extra:
                errors.append(f"extra operations: {sorted(extra)}")
        by_machine: dict[int, list[PlanEntry]] = {
            machine: [] for machine in state.machines
        }
        for key, entry in candidate.entries.items():
            if key not in state.operations:
                continue
            operation = state.operations[key]
            if entry.machine not in operation.processing_times:
                errors.append(f"incompatible assignment {key}->{entry.machine}")
            if entry.start < state.now - self.EPS:
                errors.append(f"entry starts before state time: {key}")
            if entry.start < operation.release_time - self.EPS:
                errors.append(f"entry starts before release: {key}")
            predecessor = state.predecessor(key)
            if predecessor is not None:
                if predecessor.status == OperationStatus.WAITING:
                    predecessor_entry = candidate.entries.get(predecessor.key)
                    if (
                        predecessor_entry is not None
                        and entry.start < predecessor_entry.finish - self.EPS
                    ):
                        errors.append(f"precedence violation: {key}")
                elif (
                    entry.start < float(predecessor.finish_time or state.now) - self.EPS
                ):
                    errors.append(f"locked predecessor violation: {key}")
            by_machine[entry.machine].append(entry)

        for machine, entries in by_machine.items():
            intervals = [
                (entry.start, entry.finish, entry.operation) for entry in entries
            ]
            resource = state.machines[machine]
            if resource.status == MachineStatus.DOWN and resource.recovery_time is None:
                defer_until = float(resource.planning_defer_until or state.now)
                for entry in entries:
                    if entry.start < defer_until - self.EPS:
                        errors.append(
                            "unknown-recovery machine dispatch: "
                            f"{entry.operation}->M{machine}"
                        )
            if resource.current_operation is not None:
                running = state.operations[resource.current_operation]
                intervals.append(
                    (
                        float(running.start_time or state.now),
                        float(running.finish_time or state.now),
                        running.key,
                    )
                )
            intervals.sort()
            for left, right in zip(intervals, intervals[1:]):
                if left[1] > right[0] + self.EPS:
                    errors.append(f"machine overlap M{machine}: {left[2]}->{right[2]}")
            for entry in entries:
                for down_start, down_finish in resource.outages:
                    if (
                        entry.start >= down_start - self.EPS
                        and entry.start < down_finish - self.EPS
                    ):
                        errors.append(f"fault interval dispatch: {entry.operation}")
        return errors


class DynamicExperimentRunner:
    def __init__(
        self,
        instance: FJSPInstance,
        initial_plan: SchedulePlan,
        scenario: dict,
        solver: DFAGSolver,
    ) -> None:
        self.instance = instance
        self.state = TwinState.from_instance(instance)
        self.initial_plan = initial_plan
        self.active_plan = SchedulePlan(
            entries=dict(initial_plan.entries),
            state_version=0,
            plan_version=initial_plan.plan_version,
            source=initial_plan.source,
            validated=True,
        )
        self.scenario = scenario
        self.policy = "DT_DIAR"
        self.solver = solver
        self.rescheduling_search = ReschedulingSearch()
        self.validator = PlanValidator()
        self.initial_makespan = float(initial_plan.makespan)
        self.plan_version = initial_plan.plan_version
        self.reschedule_count = 0
        self.total_solve_time_ms = 0.0
        self.stability_values: list[float] = []
        self.reassignment_values: list[float] = []
        self.trigger_evaluations = 0
        self.audit: list[dict] = []
        self.snapshots: list[dict] = []
        self.actual_schedule: list[dict] = []
        self._queue: list[tuple[float, int, int, str, dict]] = []
        self._sequence = 0
        self._wake_times: set[float] = set()
        self._schedule_events()

    def _push(self, when: float, priority: int, kind: str, payload: dict) -> None:
        self._sequence += 1
        heapq.heappush(
            self._queue,
            (float(when), priority, self._sequence, kind, payload),
        )

    def _schedule_events(self) -> None:
        for event in self.scenario["events"]:
            self._push(float(event["time"]), 1, "EXTERNAL", dict(event))

    def _record(self, kind: str, **payload) -> None:
        self.audit.append(
            {
                "time": self.state.now,
                "state_version": self.state.state_version,
                "plan_version": self.active_plan.plan_version,
                "policy": self.policy,
                "kind": kind,
                **payload,
            }
        )

    def _take_snapshot(self, event: dict | None) -> None:
        snapshot = self.state.snapshot(self.active_plan, event)
        self.snapshots.append(snapshot)
        self._record(
            "STATE_SNAPSHOT",
            graph=snapshot["residual_graph"],
            event=event,
        )

    def run(self) -> ExperimentResult:
        self._take_snapshot({"type": "INITIAL_STATE", "time": 0.0})
        self._dispatch()
        final_status = "COMPLETED"
        while not self.state.completed():
            if not self._queue:
                final_status = "INFEASIBLE"
                self._record("INFEASIBLE", reason="event queue exhausted")
                break
            next_time = self._queue[0][0]
            self.state.now = next_time
            self.state.refresh_paused_predictions()
            batch = []
            while self._queue and abs(self._queue[0][0] - next_time) < 1e-9:
                batch.append(heapq.heappop(self._queue))
            batch.sort(key=lambda item: (item[1], item[2]))
            for _when, _priority, _seq, kind, payload in batch:
                if kind == "COMPLETE":
                    self._complete(payload)
            external = [
                payload
                for _when, _priority, _seq, kind, payload in batch
                if kind == "EXTERNAL"
            ]
            if external:
                self._external_event_batch(external)
            for _when, _priority, _seq, kind, _payload in batch:
                if kind == "WAKE":
                    self._wake_times.discard(next_time)
            self._dispatch()

        violations = self._validate_execution()
        dynamic_makespan = max(
            (float(row["finish"]) for row in self.actual_schedule),
            default=0.0,
        )
        return ExperimentResult(
            scenario=self.scenario["scenario_id"],
            policy=self.policy,
            final_status=final_status,
            initial_makespan=self.initial_makespan,
            dynamic_makespan=dynamic_makespan,
            reschedule_count=self.reschedule_count,
            total_solve_time_ms=self.total_solve_time_ms,
            mean_solve_time_ms=(
                self.total_solve_time_ms / max(1, self.reschedule_count)
            ),
            start_time_deviation=sum(self.stability_values),
            mean_start_time_deviation=(
                sum(self.stability_values) / max(1, len(self.stability_values))
            ),
            machine_reassignment_rate=sum(self.reassignment_values),
            mean_machine_reassignment_rate=(
                sum(self.reassignment_values) / max(1, len(self.reassignment_values))
            ),
            violation_count=len(violations),
            violations=violations,
            trigger_evaluations=self.trigger_evaluations,
            snapshots=self.snapshots,
            audit=self.audit,
            actual_schedule=self.actual_schedule,
        )

    def _machine_sequence(self, machine: int) -> list[PlanEntry]:
        return sorted(
            (
                entry
                for key, entry in self.active_plan.entries.items()
                if key in self.state.operations
                and entry.machine == machine
                and self.state.operations[key].status == OperationStatus.WAITING
            ),
            key=lambda entry: (entry.start, entry.operation),
        )

    def _dispatch(self) -> None:
        while True:
            changed = False
            future_wake: float | None = None
            for machine_id in range(self.state.n_machines):
                machine = self.state.machines[machine_id]
                if machine.status != MachineStatus.IDLE:
                    continue
                sequence = self._machine_sequence(machine_id)
                if not sequence:
                    continue
                entry = sequence[0]
                if not self.state.operation_ready(entry.operation):
                    continue
                if entry.start > self.state.now + 1e-8:
                    future_wake = (
                        entry.start
                        if future_wake is None
                        else min(future_wake, entry.start)
                    )
                    continue
                self._start(entry.operation, machine_id)
                changed = True
            if not changed:
                if future_wake is not None and future_wake not in self._wake_times:
                    self._wake_times.add(future_wake)
                    self._push(future_wake, 4, "WAKE", {})
                return

    def _start(self, key: OperationKey, machine_id: int) -> None:
        operation = self.state.operations[key]
        machine = self.state.machines[machine_id]
        duration = operation.processing_times[machine_id]
        operation.status = OperationStatus.RUNNING
        operation.assigned_machine = machine_id
        operation.start_time = self.state.now
        operation.finish_time = self.state.now + duration
        operation.remaining_processing = float(duration)
        operation.segment_start = self.state.now
        operation.paused = False
        operation.run_token += 1
        machine.status = MachineStatus.BUSY
        machine.current_operation = key
        self._push(
            operation.finish_time,
            0,
            "COMPLETE",
            {
                "operation": key,
                "machine": machine_id,
                "token": operation.run_token,
            },
        )
        self._record(
            "OPERATION_STARTED",
            operation=list(key),
            machine=machine_id,
            finish=operation.finish_time,
        )

    def _complete(self, payload: dict) -> None:
        key = tuple(payload["operation"])
        operation = self.state.operations[key]
        if (
            operation.status != OperationStatus.RUNNING
            or operation.run_token != payload["token"]
            or operation.paused
        ):
            return
        operation.processing_segments.append(
            [float(operation.segment_start), self.state.now]
        )
        operation.segment_start = None
        operation.remaining_processing = 0.0
        operation.status = OperationStatus.COMPLETED
        operation.finish_time = self.state.now
        machine = self.state.machines[int(payload["machine"])]
        machine.current_operation = None
        if machine.outage_start is not None or (
            machine.recovery_time is not None and self.state.now < machine.recovery_time
        ):
            machine.status = MachineStatus.DOWN
        else:
            machine.status = MachineStatus.IDLE
        self.actual_schedule.append(
            {
                "job": key[0],
                "position": key[1],
                "machine": operation.assigned_machine,
                "start": operation.start_time,
                "finish": operation.finish_time,
                "is_rush": operation.is_rush,
                "processing_segments": copy.deepcopy(operation.processing_segments),
                "processing_time": sum(b - a for a, b in operation.processing_segments),
                "interruption_time": (
                    float(operation.finish_time)
                    - float(operation.start_time)
                    - sum(b - a for a, b in operation.processing_segments)
                ),
            }
        )
        self.state.state_version += 1
        self._record(
            "OPERATION_COMPLETED",
            operation=list(key),
            machine=payload["machine"],
        )
        self._take_snapshot({"type": "OPERATION_COMPLETED", "operation": list(key)})

    def _apply_external_event(self, event: dict) -> dict:
        event_type = event["type"]
        decision_event = dict(event)
        if event_type == "MACHINE_FAILED_TEMP":
            machine = self.state.machines[int(event["machine"])]
            if machine.outage_start is not None:
                raise ValueError("Overlapping failure on an already-down machine")
            if machine.current_operation is not None:
                operation = self.state.operations[machine.current_operation]
                operation.remaining_processing = max(
                    0.0, float(operation.finish_time) - self.state.now
                )
                operation.processing_segments.append(
                    [float(operation.segment_start), self.state.now]
                )
                operation.segment_start = None
                operation.paused = True
                operation.run_token += 1
                self._record(
                    "OPERATION_PAUSED",
                    operation=list(operation.key),
                    machine=machine.machine,
                    remaining_processing=operation.remaining_processing,
                )
            machine.status = MachineStatus.DOWN
            machine.recovery_time = None
            machine.outage_start = float(event["time"])
            machine.planning_defer_until = float(event["time"]) + float(
                self.scenario["planning_window"]
            )
            self.state.refresh_paused_predictions()
            decision_event.pop("recovery_time", None)
            decision_event.pop("severity", None)
        elif event_type == "MACHINE_RECOVERED":
            machine = self.state.machines[int(event["machine"])]
            if machine.outage_start is not None:
                machine.outages.append((machine.outage_start, float(event["time"])))
                machine.outage_start = None
            machine.recovery_time = None
            machine.planning_defer_until = None
            machine.status = (
                MachineStatus.BUSY
                if machine.current_operation is not None
                else MachineStatus.IDLE
            )
            if machine.current_operation is not None:
                operation = self.state.operations[machine.current_operation]
                if operation.paused:
                    operation.paused = False
                    operation.segment_start = self.state.now
                    operation.finish_time = (
                        self.state.now + operation.remaining_processing
                    )
                    operation.run_token += 1
                    self._push(
                        operation.finish_time,
                        0,
                        "COMPLETE",
                        {
                            "operation": operation.key,
                            "machine": machine.machine,
                            "token": operation.run_token,
                        },
                    )
                    self._record(
                        "OPERATION_RESUMED",
                        operation=list(operation.key),
                        machine=machine.machine,
                        remaining_processing=operation.remaining_processing,
                        finish=operation.finish_time,
                    )
        elif event_type == "ORDER_RELEASED":
            job = self.state.add_rush_job(event["operations"], float(event["time"]))
            event = {**event, "job": job}
            decision_event = dict(event)
        else:
            raise ValueError(f"Unsupported external event: {event_type}")
        if event_type != "ORDER_RELEASED":
            self.state.state_version += 1
        visible_event = decision_event
        self._record("EVENT_APPLIED", event=visible_event)
        self._take_snapshot(visible_event)
        return visible_event

    def _external_event_batch(self, events: list[dict]) -> None:
        visible_events = [self._apply_external_event(event) for event in events]
        decision_event = (
            visible_events[0]
            if len(visible_events) == 1
            else {
                "type": "COMPOSITE_EVENT",
                "time": self.state.now,
                "events": visible_events,
            }
        )
        self._record(
            "EVENT_BATCH_SYNCHRONIZED",
            event_count=len(visible_events),
            events=visible_events,
        )
        self._reschedule(decision_event)

    def _reschedule(self, event: dict) -> None:
        self.state.refresh_paused_predictions()
        if self.solver is None or not self.state.waiting():
            return
        try:
            result = self.rescheduling_search.search(
                state=self.state,
                active=self.active_plan,
                solver=self.solver,
                event=event,
                initial_makespan=self.initial_makespan,
                plan_version=self.plan_version + 1,
                validate=self.validator.validate,
                planning_window=float(self.scenario["planning_window"]),
            )
        except ValueError as exc:
            self._record(
                "PLAN_REJECTED",
                event=event,
                errors=[str(exc)],
            )
            return
        # Reject plans based on an outdated twin state.
        if result.state_version != self.state.state_version:
            self._record(
                "PLAN_REJECTED",
                event=event,
                errors=["state/plan version mismatch"],
            )
            return
        selected = result.plan
        validation_state = copy.deepcopy(self.state)
        for resource in validation_state.machines.values():
            if resource.status == MachineStatus.DOWN and resource.recovery_time is None:
                resource.recovery_time = float(
                    resource.planning_defer_until
                    or self.state.now + float(self.scenario["planning_window"])
                )
        errors = self.validator.validate(selected, validation_state)
        if errors:
            self._record(
                "PLAN_REJECTED",
                event=event,
                errors=errors,
            )
            return
        chosen = next(
            candidate for candidate in result.candidates if candidate.plan is selected
        )
        self.total_solve_time_ms += result.search_time_ms
        self.reschedule_count += 1
        self.stability_values.append(chosen.start_deviation)
        self.reassignment_values.append(chosen.machine_reassignment)
        self.plan_version += 1
        selected.plan_version = self.plan_version
        selected.validated = True
        self.active_plan = selected
        self._record(
            "RESCHEDULING_SELECTED",
            event=event,
            selected_level=result.selected_level,
            selected_release_fraction=(result.selected_release_fraction),
            search_time_ms=result.search_time_ms,
            predicted_makespan=chosen.makespan,
            released_operation_count=len(chosen.released_operations),
            start_time_deviation=chosen.start_deviation,
            machine_reassignment_rate=chosen.machine_reassignment,
            release_path=[
                {
                    "level": level,
                    "release_fraction": release_fraction,
                    "released_operations": [list(key) for key in sorted(released)],
                }
                for level, release_fraction, released in result.release_path
            ],
            influence={
                f"{key[0]}:{key[1]}": values
                for key, values in sorted(result.influence.items())
            },
            candidates=[
                {
                    "level": candidate.level,
                    "release_fraction": candidate.release_fraction,
                    "delta": candidate.delta,
                    "released_operation_count": len(candidate.released_operations),
                    "captured_influence": (candidate.captured_influence),
                    "predicted_makespan": candidate.makespan,
                    "start_deviation": candidate.start_deviation,
                    "machine_reassignment": (candidate.machine_reassignment),
                    "feasible": candidate.feasible,
                    "errors": candidate.errors,
                    "schedule": [
                        {
                            "job": entry.operation[0],
                            "position": entry.operation[1],
                            "machine": entry.machine,
                            "start": entry.start,
                            "finish": entry.finish,
                        }
                        for entry in sorted(
                            candidate.plan.entries.values(),
                            key=lambda value: (
                                value.machine,
                                value.start,
                                value.operation,
                            ),
                        )
                    ],
                }
                for candidate in result.candidates
            ],
            search_metadata=result.metadata,
        )

    def _validate_execution(self) -> list[str]:
        errors: list[str] = []
        by_key = {(row["job"], row["position"]): row for row in self.actual_schedule}
        if len(by_key) != len(self.state.operations):
            errors.append(
                f"operation count mismatch: {len(by_key)}/"
                f"{len(self.state.operations)}"
            )
        by_machine: dict[int, list[dict]] = {
            machine: [] for machine in self.state.machines
        }
        for key, operation in self.state.operations.items():
            row = by_key.get(key)
            if row is None:
                continue
            if row["machine"] not in operation.processing_times:
                errors.append(f"incompatible execution: {key}")
            segments = row.get("processing_segments", [])
            processed = sum(b - a for a, b in segments)
            if (
                abs(processed - operation.processing_times[int(row["machine"])])
                > PlanValidator.EPS
            ):
                errors.append(f"processed duration mismatch: {key}")
            for a, b in segments:
                for down_start, down_finish in self.state.machines[
                    int(row["machine"])
                ].outages:
                    if min(b, down_finish) - max(a, down_start) > PlanValidator.EPS:
                        errors.append(f"processing during fault: {key}")
            predecessor = self.state.predecessor(key)
            if (
                predecessor is not None
                and row["start"]
                < float(predecessor.finish_time or 0.0) - PlanValidator.EPS
            ):
                errors.append(f"precedence execution violation: {key}")
            by_machine[int(row["machine"])].append(row)
        for machine, rows in by_machine.items():
            rows.sort(key=lambda row: (row["start"], row["finish"]))
            for left, right in zip(rows, rows[1:]):
                if left["finish"] > right["start"] + PlanValidator.EPS:
                    errors.append(f"machine execution overlap: M{machine}")
            for row in rows:
                for down_start, down_finish in self.state.machines[machine].outages:
                    if (
                        row["start"] >= down_start - PlanValidator.EPS
                        and row["start"] < down_finish - PlanValidator.EPS
                    ):
                        errors.append(
                            f"dispatch during fault: "
                            f"{(row['job'], row['position'])}"
                        )
        return errors
