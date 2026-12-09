from collections import defaultdict

from dfag_rl.dt_diar.state import MachineStatus, PlanEntry, SchedulePlan
from dfag_rl.dt_diar.search import ReschedulingSearch


def earliest_finish(blocks, key, start, duration):
    for entry in blocks:
        if entry.operation == key or entry.finish <= start:
            continue
        if start + duration <= entry.start:
            break
        start = max(start, entry.finish)
    return start + duration


class WindowSearch(ReschedulingSearch):
    @classmethod
    def influence_scores(cls, state, active, event):
        waiting = sorted(state.waiting(), key=lambda op: op.key)
        affected = (
            any(
                e["type"] in {"MACHINE_FAILED_TEMP", "MACHINE_RECOVERED"}
                for e in cls._events(event)
            )
            or any(
                machine.status == MachineStatus.DOWN
                for machine in state.machines.values()
            )
            or any(op.paused or op.processing_segments for op in state.running())
        )
        if not affected:
            return super().influence_scores(state, active, event)

        machine_ready = {}
        for m, machine in state.machines.items():
            running = state.operations.get(machine.current_operation)
            defer = (
                machine.planning_defer_until
                if machine.status == MachineStatus.DOWN
                else None
            )
            machine_ready[m] = max(
                state.now,
                defer or state.now,
                (running.finish_time or state.now) if running else state.now,
            )

        entries = dict(active.entries)
        tail = max([state.now, *(entry.start for entry in entries.values())])
        for op in waiting:
            if op.key not in entries:
                m = min(
                    op.processing_times,
                    key=lambda m: (machine_ready[m] + op.processing_times[m], m),
                )
                start = max(tail, op.release_time)
                entries[op.key] = PlanEntry(
                    op.key, m, start, start + op.processing_times[m]
                )
        guidance = SchedulePlan(
            entries, state.state_version, active.plan_version, "delay_reference"
        )
        # Replay the active plan as a delay reference.
        replay = cls._serial_plan(state, active, guidance, set(), active.plan_version)
        machine_blocks = defaultdict(list)
        for entry in replay.entries.values():
            machine_blocks[entry.machine].append(entry)
        for blocks in machine_blocks.values():
            blocks.sort(key=lambda entry: (entry.start, entry.operation))

        assignments = dict(replay.entries)
        keys = set(assignments)
        direct = cls._directly_affected(state, active, event)
        reference_end = max([replay.makespan, *machine_ready.values()])
        common = sorted(keys & active.entries.keys())
        reference_deviation = {
            key: abs(assignments[key].start - active.entries[key].start)
            for key in common
        }
        result = {}
        for op in waiting:
            key = op.key
            current = assignments[key]
            prior = assignments.get((key[0], key[1] - 1))
            release = max(
                state.now,
                op.release_time,
                prior.finish if prior else state.predecessor_ready_time(key),
            )
            scale = min(op.processing_times.values())
            best_so = best_sm = 0.0
            for machine, duration in sorted(op.processing_times.items()):
                available = max(release, machine_ready[machine])
                priorities = []
                if machine != current.machine:
                    gap = (
                        earliest_finish(
                            machine_blocks[machine], key, available, duration
                        )
                        - duration
                    )
                    priorities.append(gap)
                first_blocker = next(
                    (
                        slot
                        for slot in machine_blocks[machine]
                        if slot.operation != key and slot.finish > available
                    ),
                    None,
                )
                if first_blocker is not None and first_blocker.start < current.start:
                    priorities.append(first_blocker.start - 1e-7)
                if machine == current.machine:
                    next_reservation = next(
                        (
                            slot
                            for slot in machine_blocks[machine]
                            if slot.start > current.start
                            and slot.operation[0] != key[0]
                        ),
                        None,
                    )
                    if next_reservation is not None:
                        priorities.append(next_reservation.start + 1e-7)
                for priority in sorted(set(priorities)):
                    trial = dict(assignments)
                    trial[key] = PlanEntry(key, machine, priority, priority + duration)
                    plan = SchedulePlan(
                        trial, state.state_version, active.plan_version, "score_trial"
                    )
                    outcome = cls._serial_plan(
                        state, active, plan, keys, active.plan_version
                    )
                    horizon = max(outcome.makespan, max(machine_ready.values()))
                    advance = reference_end - horizon
                    same_machine = machine == current.machine
                    if advance < -1e-8 or (not same_machine and advance <= 0.0):
                        continue
                    displaced = sum(
                        max(0.0, entry.start - assignments[k].start)
                        for k, entry in outcome.entries.items()
                        if k != key
                    )

                    reassignment_cost = scale if machine != current.machine else 0.0
                    stability_gain = 0.0
                    if same_machine:
                        changed = [
                            k
                            for k in common
                            if abs(outcome.entries[k].start - assignments[k].start)
                            > 1e-8
                        ]
                        recovered = sum(
                            reference_deviation[k]
                            - abs(outcome.entries[k].start - active.entries[k].start)
                            for k in changed
                        )
                        stability_gain = max(0.0, recovered / max(1, len(changed)))
                    benefit = max(0.0, advance) + stability_gain
                    score = benefit / (scale + benefit + displaced + reassignment_cost)
                    if machine == current.machine:
                        best_sm = max(best_sm, score)
                    else:
                        best_so = max(best_so, score)
            predecessor = result.get((key[0], key[1] - 1))
            o2o = cls.O2O_DECAY * max(predecessor.values()) if predecessor else 0.0
            result[key] = dict(
                direct=float(key in direct), so=best_so, sm=best_sm, o2o=o2o
            )
        return {
            key: dict(scores, total=sum(scores.values()))
            for key, scores in result.items()
        }
