import argparse
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import torch
from dfag_rl.dt_diar.engine import DynamicExperimentRunner
from dfag_rl.dt_diar.solver import DFAGSolver
from dfag_rl.env.instance import load_instance
from dfag_rl.utils import configure_torch_threads, set_seed


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results"
METHOD = "DT-DIAR"
METRICS = (
    "normalized_cmax",
    "dynamic_cmax",
    "cumulative_adst",
    "cumulative_machine_index",
)
from . import runtime_helpers as runtime
from .validation import independent_checks
from .window_scores import WindowSearch
from .candidate_refinement import CriticalOperationRefinement


class DTDIAR(CriticalOperationRefinement, WindowSearch):
    pass


def initialize(output, checkpoint, device, seed):
    global solver, OUTPUT, SCHEDULING_SEED
    OUTPUT = output
    SCHEDULING_SEED = seed
    configure_torch_threads(max_threads=1)
    set_seed(SCHEDULING_SEED)
    solver = DFAGSolver(str(checkpoint), torch.device(device))


def execute(task):
    item, scenario = task
    case, scenario_id = item["case_id"], scenario["scenario_id"]
    path = OUTPUT / "details" / f"{case}__{scenario_id}__{METHOD}.json"
    if path.exists():
        data = runtime.read_json(path)
        assert (
            data["scenario_hash"] == scenario["scenario_hash"]
            and not data["independent_checks"]
        )
        return data["row"]
    set_seed(SCHEDULING_SEED)
    instance = load_instance(item["instance"])
    initial = (
        runtime.load_plan(item["initial_plan"])
        if item["initial_plan"] is not None
        else solver.solve_initial(instance)
    )
    runtime.validate_initial(instance, initial)
    runner = DynamicExperimentRunner(instance, initial, scenario, solver)
    runner.rescheduling_search = DTDIAR()
    result = runner.run()
    # Check the executed schedule independently of candidate validation.
    errors = independent_checks(instance, scenario, result)
    assert not errors, (case, scenario_id, errors)
    row = dict(
        case_id=case,
        scenario=scenario_id,
        method=METHOD,
        normalized_cmax=result.dynamic_makespan / result.initial_makespan,
        dynamic_cmax=result.dynamic_makespan,
        cumulative_adst=result.start_time_deviation,
        cumulative_machine_index=result.machine_reassignment_rate,
        violations=len(errors),
    )
    runtime.write_json(
        path,
        dict(
            row=row,
            scenario_hash=scenario["scenario_hash"],
            independent_checks=errors,
            result=asdict(result),
        ),
    )
    return row


def task_inputs(config_path, config, case_filter, scenario_filter):
    manifest_path = (config_path.parent / config["case_manifest"]).resolve()
    cases = runtime.read_json(manifest_path)["cases"]
    tasks, fingerprints = [], {}
    seen = set()
    for row in cases:
        case_id = row["case_id"]
        if case_filter is not None and case_id != case_filter:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_-]+", case_id):
            raise ValueError(f"Invalid case ID: {case_id}")
        instance = (manifest_path.parent / row["instance"]).resolve()
        initial_plan = (
            (manifest_path.parent / row["initial_plan"]).resolve()
            if row.get("initial_plan")
            else None
        )
        events_path = (manifest_path.parent / row["scenarios"]).resolve()
        events_hash = runtime.file_sha256(events_path)
        scenario_data = runtime.read_json(events_path)
        for scenario in scenario_data["scenarios"]:
            scenario_id = scenario["scenario_id"]
            if scenario_filter is not None and scenario_id != scenario_filter:
                continue
            if not re.fullmatch(r"[A-Za-z0-9_-]+", scenario_id):
                raise ValueError(f"Invalid scenario ID: {scenario_id}")
            key = (case_id, scenario_id)
            if key in seen:
                raise ValueError(f"Duplicate case/scenario: {case_id}/{scenario_id}")
            seen.add(key)
            scenario = dict(scenario)
            scenario.setdefault("scenario_hash", events_hash)
            item = dict(case_id=case_id, instance=instance, initial_plan=initial_plan)
            tasks.append((item, scenario))
        fingerprints[case_id] = dict(
            instance=runtime.file_sha256(instance),
            initial_plan=runtime.file_sha256(initial_plan) if initial_plan else None,
            scenarios=events_hash,
        )
    return tasks, fingerprints


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case")
    parser.add_argument("--scenario")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = runtime.read_json(config_path)
    workers = args.workers if args.workers is not None else int(config["workers"])
    if workers < 1:
        parser.error("workers must be at least 1")
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_path = config.get("checkpoint")
    if not checkpoint_path:
        parser.error("set checkpoint in the experiment configuration")
    checkpoint = (config_path.parent / checkpoint_path).resolve()
    if not checkpoint.is_file():
        parser.error(f"checkpoint file does not exist: {checkpoint}")
    global OUTPUT
    OUTPUT = (
        args.output.resolve()
        if args.output is not None
        else (config_path.parent / config["output_dir"]).resolve()
    )
    frozen = OUTPUT / "manifest.json"
    requested_seed = (
        args.seed if args.seed is not None else config.get("scheduler_seed")
    )
    if requested_seed is None:
        seed = (
            runtime.read_json(frozen)["scheduler_seed"]
            if frozen.exists()
            else 42
        )
    else:
        seed = int(requested_seed)
    tasks, fingerprints = task_inputs(config_path, config, args.case, args.scenario)
    if not tasks:
        parser.error("no matching case and scenario")
    files = sorted(
        path
        for folder in ("dtfjss", "dfag_rl")
        for path in (ROOT / folder).rglob("*.py")
    )
    manifest = dict(
        scheduler_seed=seed,
        method=METHOD,
        expected=len(tasks),
        case=args.case,
        scenario=args.scenario,
        device=device,
        checkpoint_sha256=runtime.file_sha256(checkpoint),
        inputs=fingerprints,
        code={path.relative_to(ROOT).as_posix(): runtime.file_sha256(path) for path in files},
    )
    if frozen.exists():
        assert runtime.read_json(frozen) == manifest
    else:
        runtime.write_json(frozen, manifest)
    rows = []
    runtime.write_json(
        OUTPUT / "progress.json",
        dict(status="running", completed=0, expected=len(tasks)),
    )
    with ProcessPoolExecutor(
        workers, initializer=initialize, initargs=(OUTPUT, checkpoint, device, seed)
    ) as pool:
        for completed, row in enumerate(pool.map(execute, tasks, chunksize=1), 1):
            rows.append(row)
            if completed % 6 == 0 or completed == len(tasks):
                runtime.write_json(
                    OUTPUT / "progress.json",
                    dict(status="running", completed=completed, expected=len(tasks)),
                )
                print(f"{completed}/{len(tasks)}", flush=True)
    assert len({(r["case_id"], r["scenario"], r["method"]) for r in rows}) == len(tasks)
    runtime.write_csv(OUTPUT / "raw_results.csv", rows)
    grouped = defaultdict(list)
    for row in rows:
        for scene in (row["scenario"], "ALL"):
            grouped[scene].append(row)
    summary = [
        dict(
            method=METHOD,
            scenario=scene,
            case_scenarios=len(group),
            **{metric: mean(row[metric] for row in group) for metric in METRICS},
        )
        for scene, group in grouped.items()
    ]
    runtime.write_csv(OUTPUT / "summary.csv", summary)
    runtime.write_json(
        OUTPUT / "progress.json",
        dict(status="complete", completed=len(rows), expected=len(tasks), violations=0),
    )


if __name__ == "__main__":
    main()
