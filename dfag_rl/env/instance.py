from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import json
import random


@dataclass
class FJSPInstance:
    jobs: List[List[Dict[int, int]]]
    n_machines: int
    name: str = "generated"

    @property
    def n_jobs(self) -> int:
        return len(self.jobs)

    @property
    def n_ops(self) -> int:
        return sum(len(job) for job in self.jobs)

    @classmethod
    def from_dict(cls, data: dict) -> "FJSPInstance":
        jobs: List[List[Dict[int, int]]] = []
        for job in data["jobs"]:
            jobs.append([{int(m): int(p) for m, p in op.items()} for op in job])
        return cls(
            jobs=jobs,
            n_machines=int(data["n_machines"]),
            name=data.get("name", "loaded"),
        )


def generate_random_instance(
    n_jobs: int,
    n_machines: int,
    ops_per_job_min: int = 4,
    ops_per_job_max: int = 6,
    compatible_ratio: float = 0.55,
    processing_time_min: int = 1,
    processing_time_max: int = 30,
    rng: random.Random | None = None,
    name: str = "generated",
) -> FJSPInstance:
    rng = rng or random.Random()
    if n_jobs <= 0 or n_machines <= 0:
        raise ValueError("n_jobs and n_machines must be positive")
    if not (0 < compatible_ratio <= 1):
        raise ValueError("compatible_ratio must be in (0, 1]")

    jobs: List[List[Dict[int, int]]] = []
    for _ in range(n_jobs):
        n_ops = rng.randint(ops_per_job_min, ops_per_job_max)
        job: List[Dict[int, int]] = []
        for _ in range(n_ops):
            compatible = [
                m for m in range(n_machines) if rng.random() < compatible_ratio
            ]
            if not compatible:
                compatible = [rng.randrange(n_machines)]
            op = {
                m: rng.randint(processing_time_min, processing_time_max)
                for m in compatible
            }
            job.append(op)
        jobs.append(job)
    return FJSPInstance(jobs=jobs, n_machines=n_machines, name=name)


def generate_interval_controlled_instance(
    n_jobs: int = 10,
    n_machines: int = 5,
    processing_time_min: int = 1,
    processing_time_max: int = 100,
    rule: Dict | None = None,
    rng: random.Random | None = None,
    name: str = "interval_controlled",
) -> FJSPInstance:
    rng = rng or random.Random()
    rule = rule or {}

    def choose_interval(
        key: str,
        defaults: List[tuple[str, float, float, float]],
    ) -> tuple[str, float]:
        configured = rule.get(key)
        entries = (
            configured
            if configured
            else [
                {"name": label, "probability": probability, "min": low, "max": high}
                for label, probability, low, high in defaults
            ]
        )
        probability_sum = sum(float(entry["probability"]) for entry in entries)
        if abs(probability_sum - 1.0) > 1e-6:
            raise ValueError(f"{key} interval probabilities must sum to 1")
        draw = rng.random()
        cumulative = 0.0
        for entry in entries:
            probability = float(entry["probability"])
            low = float(entry["min"])
            high = float(entry["max"])
            if probability < 0 or high < low:
                raise ValueError(f"invalid {key} interval: {entry}")
            cumulative += probability
            if draw <= cumulative:
                return str(entry["name"]), rng.uniform(low, high)
        entry = entries[-1]
        return str(entry["name"]), rng.uniform(float(entry["min"]), float(entry["max"]))

    chain_label, chain_length_value = choose_interval(
        "chain_intervals",
        [
            ("ultra_short", 0.05, 2, 3),
            ("short", 0.60, 4, 6),
            ("medium", 0.25, 7, 10),
            ("long", 0.10, 15, 25),
        ],
    )
    flex_label, alternative_probability = choose_interval(
        "flexibility_intervals",
        [
            ("near_rigid", 0.30, 0.00, 0.12),
            ("sparse", 0.30, 0.12, 0.35),
            ("moderate", 0.25, 0.35, 0.65),
            ("dense", 0.10, 0.65, 0.95),
            ("full", 0.05, 1.00, 1.00),
        ],
    )
    processing_scale_label, processing_scale = choose_interval(
        "processing_scale_intervals",
        [("standard_scale", 0.95, 1.0, 1.0), ("wide_scale", 0.05, 2.0, 10.0)],
    )
    effective_time_max = max(
        processing_time_min, int(round(processing_time_max * processing_scale))
    )

    time_modes = rule.get(
        "processing_time_modes",
        {"homogeneous": 0.30, "correlated": 0.30, "independent": 0.40},
    )
    if abs(sum(float(value) for value in time_modes.values()) - 1.0) > 1e-6:
        raise ValueError("processing_time_modes probabilities must sum to 1")
    time_draw = rng.random()
    cumulative = 0.0
    time_mode = "independent"
    for candidate, probability in time_modes.items():
        cumulative += float(probability)
        if time_draw <= cumulative:
            time_mode = str(candidate)
            break
    if time_mode not in {"homogeneous", "correlated", "independent"}:
        raise ValueError(f"unsupported processing-time mode: {time_mode}")

    route_balance_probability = float(rule.get("route_balance_probability", 0.75))
    machine_skew_probability = float(rule.get("machine_skew_probability", 0.15))
    if not 0.0 <= route_balance_probability <= 1.0:
        raise ValueError("route_balance_probability must be in [0, 1]")
    if not 0.0 <= machine_skew_probability <= 1.0:
        raise ValueError("machine_skew_probability must be in [0, 1]")
    use_balanced_routes = (
        bool(rule["force_balanced_route"])
        if "force_balanced_route" in rule
        else rng.random() < route_balance_probability
    )
    use_machine_skew = (
        bool(rule["force_machine_skew"])
        if "force_machine_skew" in rule
        else rng.random() < machine_skew_probability
    )
    skew_machine = rng.randrange(n_machines) if use_machine_skew else -1
    skew_factor = rng.uniform(1.25, 1.75) if use_machine_skew else 1.0
    machine_factors = [rng.uniform(0.70, 1.30) for _ in range(n_machines)]

    def balanced_route(length: int) -> List[int]:
        route: List[int] = []
        while len(route) < length:
            route.extend(rng.sample(range(n_machines), n_machines))
        return route[:length]

    jobs: List[List[Dict[int, int]]] = []
    for _ in range(n_jobs):
        n_ops = max(1, int(round(chain_length_value)))
        route = (
            balanced_route(n_ops)
            if use_balanced_routes
            else [rng.randrange(n_machines) for _ in range(n_ops)]
        )
        job: List[Dict[int, int]] = []
        for route_machine in route:
            machines = [route_machine]
            machines.extend(
                machine
                for machine in range(n_machines)
                if machine != route_machine and rng.random() < alternative_probability
            )
            machines = sorted(set(machines))
            base_time = rng.randint(processing_time_min, effective_time_max)
            operation: Dict[int, int] = {}
            for machine in machines:
                if time_mode == "homogeneous":
                    value = base_time
                elif time_mode == "correlated":
                    value = int(
                        round(
                            base_time * machine_factors[machine] * rng.uniform(0.9, 1.1)
                        )
                    )
                else:
                    value = rng.randint(processing_time_min, effective_time_max)
                if machine == skew_machine:
                    value = int(round(value * skew_factor))
                operation[machine] = max(
                    processing_time_min, min(effective_time_max, value)
                )
            job.append(operation)
        jobs.append(job)

    route_label = "balanced" if use_balanced_routes else "random"
    skew_label = "skew" if use_machine_skew else "balanced_load"
    instance_name = (
        f"{name}_{chain_label}_{flex_label}_{time_mode}_{processing_scale_label}_"
        f"{route_label}_{skew_label}"
    )
    return FJSPInstance(jobs=jobs, n_machines=n_machines, name=instance_name)


def load_instances(path: str) -> List[FJSPInstance]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = [data]
    return [FJSPInstance.from_dict(x) for x in data]


def load_fjs_instance(path: str | Path) -> FJSPInstance:
    path = Path(path)
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    ]
    if not lines:
        raise ValueError(f"Empty FJS instance: {path}")
    header = lines[0].split()
    if len(header) < 2:
        raise ValueError(f"Invalid FJS header in {path}: {lines[0]}")
    n_jobs, n_machines = int(header[0]), int(header[1])
    if len(lines) - 1 < n_jobs:
        raise ValueError(
            f"Expected {n_jobs} job lines in {path}, found {len(lines) - 1}"
        )

    jobs: List[List[Dict[int, int]]] = []
    for job_id, line in enumerate(lines[1 : n_jobs + 1]):
        tokens = line.split()
        cursor = 0
        n_ops = int(tokens[cursor])
        cursor += 1
        job: List[Dict[int, int]] = []
        for op_id in range(n_ops):
            if cursor >= len(tokens):
                raise ValueError(f"Truncated J{job_id}-O{op_id} in {path}")
            n_options = int(tokens[cursor])
            cursor += 1
            op: Dict[int, int] = {}
            for _ in range(n_options):
                if cursor + 1 >= len(tokens):
                    raise ValueError(
                        f"Truncated machine/time pair for J{job_id}-O{op_id} in {path}"
                    )
                machine_id = int(tokens[cursor]) - 1
                processing_time = int(float(tokens[cursor + 1]))
                cursor += 2
                op[machine_id] = processing_time
            job.append(op)
        if cursor != len(tokens):
            raise ValueError(f"Unexpected trailing tokens on job {job_id} in {path}")
        jobs.append(job)
    return FJSPInstance(jobs=jobs, n_machines=n_machines, name=path.stem)


def load_instance(path: str | Path) -> FJSPInstance:
    path = Path(path)
    if path.suffix.lower() in {".fjs", ".txt"}:
        return load_fjs_instance(path)
    instances = load_instances(str(path))
    if len(instances) != 1:
        raise ValueError(
            f"Expected one JSON instance in {path}, found {len(instances)}"
        )
    return instances[0]


def load_instance_dir(path: str | Path, limit: int | None = None) -> List[FJSPInstance]:
    root = Path(path)
    files = sorted(
        [p for p in root.iterdir() if p.suffix.lower() in {".fjs", ".txt", ".json"}]
    )
    if limit is not None:
        files = files[:limit]
    return [load_instance(p) for p in files]
