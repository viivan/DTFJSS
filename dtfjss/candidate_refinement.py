from collections import defaultdict

from dfag_rl.dt_diar.state import PlanEntry, SchedulePlan


class CriticalOperationRefinement:
    OPERATION_BUDGET = 2
    TRIALS_PER_OPERATION = 3

    @staticmethod
    def _candidate_slack(future):
        entries = sorted(
            future.entries.values(), key=lambda e: (e.start, e.operation), reverse=True
        )
        horizon = max((entry.finish for entry in entries), default=0.0)
        # Estimate operation slack by working backward from the makespan.
        latest_by_job, latest_by_machine, slack = {}, {}, {}
        for entry in entries:
            job = entry.operation[0]
            finish = min(
                latest_by_job.get(job, horizon),
                latest_by_machine.get(entry.machine, horizon),
            )
            slack[entry.operation] = max(0.0, finish - entry.finish)
            start = finish - (entry.finish - entry.start)
            latest_by_job[job] = latest_by_machine[entry.machine] = start
        return slack

    @staticmethod
    def _placement_trials(state, plan, key):
        entry = plan.entries[key]
        operation = state.operations[key]
        predecessor = plan.entries.get((key[0], key[1] - 1))
        ready = max(
            state.now,
            operation.release_time,
            predecessor.finish if predecessor else state.predecessor_ready_time(key),
        )
        by_machine = defaultdict(list)
        for other in plan.entries.values():
            if other.operation != key:
                by_machine[other.machine].append(other)
        for entries in by_machine.values():
            entries.sort(key=lambda other: (other.start, other.operation))

        alternatives = []
        for machine, duration in operation.processing_times.items():
            if machine == entry.machine:
                continue
            machine_state = state.machines[machine]
            running = state.operations.get(machine_state.current_operation)
            start = max(
                ready,
                machine_state.recovery_time or state.now,
                machine_state.planning_defer_until or state.now,
                (running.finish_time or state.now) if running else state.now,
            )
            for other in by_machine[machine]:
                if other.finish <= start:
                    continue
                if start + duration <= other.start:
                    break
                start = max(start, other.finish)
            alternatives.append((start + duration, machine, start))

        positions = by_machine[entry.machine]
        before = next(
            (
                other
                for other in reversed(positions)
                if ready <= other.start < entry.start and other.operation[0] != key[0]
            ),
            None,
        )
        after = next(
            (
                other
                for other in positions
                if other.start > entry.start and other.operation[0] != key[0]
            ),
            None,
        )
        if alternatives:
            _, machine, start = min(alternatives)
            yield machine, start
        if before is not None:
            yield entry.machine, before.start - 1e-7
        if after is not None:
            yield entry.machine, after.start + 1e-7
        for _, machine, start in sorted(alternatives)[1:]:
            yield machine, start

    def _refine_candidate(
        self,
        state,
        active,
        future,
        released,
        version,
        complete_plan,
        validate,
        initial_makespan,
    ):
        slack = self._candidate_slack(future)
        ranked = sorted(
            released & future.entries.keys(),
            key=lambda key: (slack[key], -future.entries[key].finish, key),
        )
        plan = complete_plan(future)

        def plan_key(candidate):
            if validate(candidate):
                return (float("inf"),) * 3
            deviation, reassignment = self._common_metrics(
                active, candidate, initial_makespan
            )
            return candidate.makespan, reassignment, deviation

        score = plan_key(plan)
        for key in ranked[: self.OPERATION_BUDGET]:
            original = future
            options = list(self._placement_trials(state, original, key))[
                : self.TRIALS_PER_OPERATION
            ]
            for machine, priority in options:
                trial = dict(original.entries)
                duration = state.operations[key].processing_times[machine]
                trial[key] = PlanEntry(key, machine, priority, priority + duration)
                guidance = SchedulePlan(
                    trial, state.state_version, version, "critical_operation_trial"
                )
                try:
                    adjusted = self._serial_plan(
                        state, active, guidance, released, version
                    )
                    candidate = complete_plan(adjusted)
                except (KeyError, ValueError):
                    continue
                candidate_score = plan_key(candidate)
                if candidate_score < score:
                    future, plan, score = adjusted, candidate, candidate_score
        return plan
