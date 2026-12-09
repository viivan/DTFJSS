from __future__ import annotations
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from dfag_rl.env.fjsp_env import FJSPEnv
from dfag_rl.env.instance import FJSPInstance, load_instance
from dfag_rl.checkpoint import load_checkpoint
from dfag_rl.train import run_episodes_batch
from dfag_rl.utils import configure_torch_threads, resolve_device, set_seed


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_batches(
    records: list[tuple[Path, FJSPInstance]], op_budget: int, max_batch: int
) -> list[list[tuple[Path, FJSPInstance]]]:
    ordered = sorted(
        records,
        key=lambda item: (
            item[1].n_ops,
            item[1].n_jobs * item[1].n_machines,
            item[0].parent.name,
            item[0].stem,
        ),
    )
    batches: list[list[tuple[Path, FJSPInstance]]] = []
    current: list[tuple[Path, FJSPInstance]] = []
    current_ops = 0
    for record in ordered:
        operations = record[1].n_ops
        if current and (
            len(current) >= max_batch or current_ops + operations > op_budget
        ):
            batches.append(current)
            current = []
            current_ops = 0
        current.append(record)
        current_ops += operations
    if current:
        batches.append(current)
    return batches


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["dataset"], "all"].append(row)
        groups[row["dataset"], row["scale"]].append(row)
    result = []
    summaries = [(("all", "all"), rows), *sorted(groups.items())]
    for (dataset, scale), group in summaries:
        values = [float(row["makespan"]) for row in group]
        result.append(
            {
                "model": group[0]["model"],
                "seed": group[0]["seed"],
                "dataset": dataset,
                "scale": scale,
                "instances": len(group),
                "mean_makespan": sum(values) / len(values),
                "min_makespan": min(values),
                "max_makespan": max(values),
                "total_inference_seconds": sum(
                    (float(row["inference_seconds"]) for row in group)
                ),
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Defaults to runs/dfag_rl/best.pt.",
    )
    parser.add_argument("--model-name", default="DFAG-RL")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT / "data/instances",
        help="Directory containing .fjs instances.",
    )
    parser.add_argument("--out", type=Path, help="Defaults to results/static.csv.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--op-budget", type=int, default=2400)
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.checkpoint is None:
        args.checkpoint = PROJECT / "runs/dfag_rl/best.pt"
    if args.out is None:
        args.out = PROJECT / "results/static.csv"
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    paths = sorted(
        (
            path
            for path in args.data.rglob("*")
            if path.is_file() and path.suffix.lower() == ".fjs"
        )
    )
    if not paths:
        parser.error(f"No .fjs instances found in {args.data}")
    if args.limit is not None:
        if not 1 <= args.limit <= len(paths):
            parser.error(f"--limit must be between 1 and {len(paths)}")
        paths = paths[: args.limit]
    configure_torch_threads()
    set_seed(args.seed)
    device = resolve_device(args.device)
    records = [(path, load_instance(path)) for path in paths]
    batches = make_batches(records, args.op_budget, args.max_batch)
    model, _config = load_checkpoint(str(args.checkpoint), device)
    rows: list[dict] = []
    for batch_index, batch in enumerate(batches, start=1):
        envs = [FJSPEnv(instance) for _, instance in batch]
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        _episodes, makespans, _rewards = run_episodes_batch(model, envs, greedy=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        for (path, instance), makespan in zip(batch, makespans):
            rows.append(
                {
                    "dataset": path.parent.relative_to(args.data).as_posix(),
                    "instance": path.stem,
                    "path": str(path),
                    "jobs": instance.n_jobs,
                    "machines": instance.n_machines,
                    "operations": instance.n_ops,
                    "scale": f"{instance.n_jobs}x{instance.n_machines}",
                    "model": args.model_name,
                    "seed": args.seed,
                    "makespan": float(makespan),
                    "feasible": True,
                    "inference_seconds": elapsed / len(batch),
                }
            )
        print(
            f"{args.model_name} seed={args.seed} batch {batch_index}/{len(batches)} instances={len(batch)} seconds={elapsed:.2f}",
            flush=True,
        )
    rows.sort(key=lambda row: (row["dataset"], row["instance"]))
    write_csv(args.out, rows)
    summary = summarize(rows)
    write_csv(args.out.with_name(args.out.stem + "_summary.csv"), summary)
    args.out.with_name(args.out.stem + "_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Completed {len(rows)} instances: {args.out}", flush=True)


if __name__ == "__main__":
    main()
