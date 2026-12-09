from __future__ import annotations
import csv
import hashlib
import json
import os
from pathlib import Path
from dfag_rl.dt_diar.engine import PlanValidator
from dfag_rl.dt_diar.state import TwinState, SchedulePlan, PlanEntry


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_plan(path):
    data = read_json(path)
    return SchedulePlan(
        entries={
            tuple(row["operation"]): PlanEntry(
                tuple(row["operation"]), row["machine"], row["start"], row["finish"]
            )
            for row in data["entries"]
        },
        state_version=data["state_version"],
        plan_version=data["plan_version"],
        source=data["source"],
        validated=data["validated"],
    )


def validate_initial(instance, plan):
    errors = PlanValidator().validate(plan, TwinState.from_instance(instance))
    for key, entry in plan.entries.items():
        duration = instance.jobs[key[0]][key[1]][entry.machine]
        if abs(entry.finish - entry.start - duration) > 1e-4:
            errors.append(f"initial processing duration: {key}")
    assert not errors, errors
