import argparse
import hashlib
import json
import random
from pathlib import Path

from dfag_rl.env.instance import load_instance

ROOT = Path(__file__).resolve().parents[1]

# Compute a consistent SHA-256 hash for the payload.
def canonical_hash(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_failure_ratios(rng: random.Random) -> dict:
    failure_1 = rng.uniform(0.15, 0.24)
    recovery_1 = failure_1 + rng.uniform(0.07, 0.11)
    failure_2 = rng.uniform(0.46, 0.56)
    recovery_2 = failure_2 + rng.uniform(0.09, 0.14)
    return {
        "failure_1": round(failure_1, 6),
        "recovery_1": round(recovery_1, 6),
        "failure_2": round(failure_2, 6),
        "recovery_2": round(recovery_2, 6),
    }


def future_machine_loads(instance, entries, event_time: float) -> dict:
    loads = {machine: 0.0 for machine in range(instance.n_machines)}
    for entry in entries.values():
        if entry.finish <= event_time:
            continue
        loads[entry.machine] += entry.finish - max(entry.start, event_time)
    return loads


def select_fault_machines(instance, entries, first_time: float, second_time: float):
    first_loads = future_machine_loads(instance, entries, first_time)
    first_candidates = [m for m, load in first_loads.items() if load > 0.0]
    if not first_candidates:
        raise ValueError(f"no machine has future flexible load after {first_time}")
    # Select a middle-load machine first and the heaviest remaining machine second.
    first_candidates.sort(key=lambda m: (first_loads[m], m))
    first = first_candidates[len(first_candidates) // 2]

    second_loads = future_machine_loads(instance, entries, second_time)
    second_candidates = [
        m for m, load in second_loads.items() if load > 0.0 and m != first
    ]
    if not second_candidates:
        second_candidates = [m for m, load in second_loads.items() if load > 0.0]
    if not second_candidates:
        raise ValueError(f"no machine has future flexible load after {second_time}")
    second = max(second_candidates, key=lambda m: (second_loads[m], -m))
    return first, second


def machine_events(cmax: float, ratios: dict, first: int, second: int) -> list:
    t1 = round(ratios["failure_1"] * cmax, 6)
    r1 = round(ratios["recovery_1"] * cmax, 6)
    t2 = round(ratios["failure_2"] * cmax, 6)
    r2 = round(ratios["recovery_2"] * cmax, 6)
    return [
        {"type": "MACHINE_FAILED_TEMP", "time": t1, "machine": first, "recovery_time": r1},
        {"type": "MACHINE_RECOVERED", "time": r1, "machine": first},
        {"type": "MACHINE_FAILED_TEMP", "time": t2, "machine": second, "recovery_time": r2},
        {"type": "MACHINE_RECOVERED", "time": r2, "machine": second},
    ]


def make_rush_job(instance, seed: int) -> list:
    rng = random.Random(seed)
    durations = [
        int(duration)
        for job in instance.jobs
        for operation in job
        for duration in operation.values()
    ]
    result = []
    for position in range(4):
        count = min(instance.n_machines, 2 + position % 2)
        machines = sorted(rng.sample(range(instance.n_machines), count))
        result.append({machine: int(rng.choice(durations)) for machine in machines})
    return result


def freeze_scenario(payload: dict) -> dict:
    frozen = dict(payload)
    frozen["scenario_hash"] = canonical_hash(payload)
    return frozen


def build_case_scenarios(instance, entries, case_index: int, master_seed: int) -> list:
    cmax = max((entry.finish for entry in entries.values()), default=0.0)
    interval = round(0.10 * cmax, 6)

    # Keep independent, repeatable seeds for the three disturbance scenarios.
    s1_seed = master_seed + case_index * 100 + 1
    s1_ratios = sample_failure_ratios(random.Random(s1_seed))
    s1_machines = select_fault_machines(
        instance, entries, s1_ratios["failure_1"] * cmax, s1_ratios["failure_2"] * cmax
    )
    s1 = freeze_scenario(
        {
            "scenario_id": "S1_MACHINE_FAILURES",
            "generation_seed": s1_seed,
            "time_basis": "initial_makespan",
            "time_ratios": s1_ratios,
            "periodic_interval": interval,
            "events": machine_events(cmax, s1_ratios, *s1_machines),
        }
    )

    s2_seed = master_seed + case_index * 100 + 2
    s2_ratio = round(random.Random(s2_seed).uniform(0.30, 0.40), 6)
    s2 = freeze_scenario(
        {
            "scenario_id": "S2_RUSH_ORDER",
            "generation_seed": s2_seed,
            "time_basis": "initial_makespan",
            "time_ratios": {"order_release": s2_ratio},
            "periodic_interval": interval,
            "events": [
                {
                    "type": "ORDER_RELEASED",
                    "time": round(s2_ratio * cmax, 6),
                    "operations": make_rush_job(instance, s2_seed + 10_000),
                }
            ],
        }
    )

    s3_seed = master_seed + case_index * 100 + 3
    s3_rng = random.Random(s3_seed)
    s3_ratios = sample_failure_ratios(s3_rng)
    lower = max(0.30, s3_ratios["recovery_1"] + 0.02)
    upper = min(0.40, s3_ratios["failure_2"] - 0.03)
    if lower >= upper:
        raise ValueError("composite order-release window is empty")
    s3_ratios["order_release"] = round(s3_rng.uniform(lower, upper), 6)
    s3_machines = select_fault_machines(
        instance, entries, s3_ratios["failure_1"] * cmax, s3_ratios["failure_2"] * cmax
    )
    s3_failures = machine_events(cmax, s3_ratios, *s3_machines)
    s3_order = {
        "type": "ORDER_RELEASED",
        "time": round(s3_ratios["order_release"] * cmax, 6),
        "operations": make_rush_job(instance, s3_seed + 10_000),
    }
    s3 = freeze_scenario(
        {
            "scenario_id": "S3_COMPOSITE",
            "generation_seed": s3_seed,
            "time_basis": "initial_makespan",
            "time_ratios": s3_ratios,
            "periodic_interval": interval,
            "events": [
                s3_failures[0],
                s3_failures[1],
                s3_order,
                s3_failures[2],
                s3_failures[3],
            ],
        }
    )
    return [s1, s2, s3]


def export_scenario(scenario: dict) -> dict:
    out = {
        "scenario_id": scenario["scenario_id"],
        "generation_seed": scenario["generation_seed"],
        "time_basis": scenario["time_basis"],
        "time_ratios": scenario["time_ratios"],
        "events": scenario["events"],
        "scenario_hash": scenario["scenario_hash"],
        "planning_window": scenario["periodic_interval"],
    }
    return out


def main() -> None:
    import torch
    from dfag_rl.dt_diar.solver import DFAGSolver
    from dfag_rl.utils import configure_torch_threads, set_seed
    from . import runtime_helpers as runtime

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/dynamic.json")
    parser.add_argument("--seed", type=int, help="Override the disturbance seed.")
    parser.add_argument("--instances", type=Path)
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = runtime.read_json(config_path)
    manifest_path = (config_path.parent / config["case_manifest"]).resolve()
    data_dir = manifest_path.parent
    instances = args.instances.resolve() if args.instances else data_dir / "instances"
    paths = sorted(path for path in instances.iterdir() if path.is_file() and path.suffix.lower() == ".fjs") if instances.is_dir() else []
    if not paths:
        parser.error(f"No .fjs instances found in {instances}")

    seed = args.seed if args.seed is not None else int(config.get("disruption_seed", 327673))
    schedule_seed = int(config.get("scheduler_seed", 42))
    checkpoint = (config_path.parent / config["checkpoint"]).resolve()
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    configure_torch_threads()
    set_seed(schedule_seed)
    solver = DFAGSolver(str(checkpoint), torch.device(device))
    cases = []
    for case_index, path in enumerate(paths, start=1):
        set_seed(schedule_seed)
        instance = load_instance(path)
        plan = solver.solve_initial(instance)
        runtime.validate_initial(instance, plan)
        case_id = f"I{case_index:02d}"
        plan_path = data_dir / "initial_plans" / f"{case_id}.json"
        protocol_path = data_dir / "protocols" / f"{case_id}.json"
        runtime.write_json(plan_path, {
            "entries": [
                {"operation": list(key), "machine": entry.machine,
                 "start": entry.start, "finish": entry.finish}
                for key, entry in sorted(plan.entries.items())
            ],
            "state_version": plan.state_version,
            "plan_version": plan.plan_version,
            "source": plan.source,
            "validated": plan.validated,
        })
        scenarios = build_case_scenarios(instance, plan.entries, case_index, seed)
        runtime.write_json(protocol_path, {
            "case_id": case_id,
            "instance_sha256": sha256_file(path),
            "initial_plan_sha256": sha256_file(plan_path),
            "initial_makespan": round(plan.makespan, 6),
            "generation_master_seed": seed,
            "recovery_information": "hidden_until_recovery_event",
            "scenarios": [export_scenario(item) for item in scenarios],
        })
        cases.append({
            "case_id": case_id,
            "instance": str(path.relative_to(data_dir)) if path.is_relative_to(data_dir) else str(path),
            "initial_plan": plan_path.relative_to(data_dir).as_posix(),
            "scenarios": protocol_path.relative_to(data_dir).as_posix(),
        })
    runtime.write_json(manifest_path, {"cases": cases})
    print(f"Prepared {len(cases)} cases and {3 * len(cases)} scenarios.")


if __name__ == "__main__":
    main()
