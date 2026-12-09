from __future__ import annotations
import argparse
import copy
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple
import torch
from tqdm import tqdm
from .env.instance import (
    FJSPInstance,
    generate_interval_controlled_instance,
    generate_random_instance,
    load_instance_dir,
    load_instances,
)
from .env.fjsp_env import FJSPEnv
from .models import DFAGPolicyValueNet, build_policy
from .rl.ppo import PPOTrainer, EpisodeBuffer
from .utils import (
    configure_torch_threads,
    CSVLogger,
    load_yaml,
    make_run_dir,
    resolve_device,
    save_yaml,
    set_seed,
)


def build_instance(
    cfg: Dict, rng: random.Random, name: str, rule_override: Dict | None = None
):
    icfg = cfg["instance"]
    if cfg.get("data", {}).get("online_generate"):
        child_rng = random.Random(rng.randint(0, 10**9))
        return generate_interval_controlled_instance(
            n_jobs=icfg["n_jobs"],
            n_machines=icfg["n_machines"],
            processing_time_min=icfg.get("processing_time_min", 1),
            processing_time_max=icfg.get("processing_time_max", 100),
            rule=rule_override
            if rule_override is not None
            else cfg.get("data", {}).get("online_rule", {}),
            rng=child_rng,
            name=name,
        )
    return generate_random_instance(
        n_jobs=icfg["n_jobs"],
        n_machines=icfg["n_machines"],
        ops_per_job_min=icfg.get("ops_per_job_min", 4),
        ops_per_job_max=icfg.get("ops_per_job_max", 6),
        compatible_ratio=icfg.get("compatible_ratio", 0.55),
        processing_time_min=icfg.get("processing_time_min", 1),
        processing_time_max=icfg.get("processing_time_max", 30),
        rng=rng,
        name=name,
    )


def _stratified_choices(
    entries: List[Dict], count: int, rng: random.Random
) -> List[Dict]:
    exact = [float(entry["probability"]) * count for entry in entries]
    quotas = [int(value) for value in exact]
    remaining = count - sum(quotas)
    order = sorted(
        range(len(entries)), key=lambda idx: exact[idx] - quotas[idx], reverse=True
    )
    for idx in order[:remaining]:
        quotas[idx] += 1
    choices = [
        copy.deepcopy(entry)
        for entry, quota in zip(entries, quotas)
        for _ in range(quota)
    ]
    rng.shuffle(choices)
    return choices


def build_stratified_online_rules(
    base_rule: Dict, count: int, rng: random.Random
) -> List[Dict]:
    chain = _stratified_choices(base_rule["chain_intervals"], count, rng)
    flexibility = _stratified_choices(base_rule["flexibility_intervals"], count, rng)
    scale = _stratified_choices(base_rule["processing_scale_intervals"], count, rng)
    time_entries = [
        {"name": name, "probability": probability}
        for name, probability in base_rule["processing_time_modes"].items()
    ]
    time_modes = _stratified_choices(time_entries, count, rng)
    balanced_count = int(round(float(base_rule["route_balance_probability"]) * count))
    balanced_routes = [True] * balanced_count + [False] * (count - balanced_count)
    skew_count = int(round(float(base_rule["machine_skew_probability"]) * count))
    machine_skews = [True] * skew_count + [False] * (count - skew_count)
    rng.shuffle(balanced_routes)
    rng.shuffle(machine_skews)
    rules = []
    for idx in range(count):
        rule = copy.deepcopy(base_rule)
        selected_chain = chain[idx]
        selected_chain["probability"] = 1.0
        rule["chain_intervals"] = [selected_chain]
        selected_flexibility = flexibility[idx]
        selected_flexibility["probability"] = 1.0
        rule["flexibility_intervals"] = [selected_flexibility]
        selected_scale = scale[idx]
        selected_scale["probability"] = 1.0
        rule["processing_scale_intervals"] = [selected_scale]
        rule["processing_time_modes"] = {time_modes[idx]["name"]: 1.0}
        rule["force_balanced_route"] = balanced_routes[idx]
        rule["force_machine_skew"] = machine_skews[idx]
        rules.append(rule)
    return rules


def build_dataset(cfg: Dict, count: int, seed: int, prefix: str) -> List[FJSPInstance]:
    rng = random.Random(seed)
    return [build_instance(cfg, rng, name=f"{prefix}_{i}") for i in range(count)]


def run_episode(
    model: DFAGPolicyValueNet, env: FJSPEnv, greedy: bool = False
) -> Tuple[EpisodeBuffer, float, float]:
    state = env.reset()
    ep = EpisodeBuffer()
    total_reward = 0.0
    while True:
        action, logprob, value = model.act(state, greedy=greedy)
        next_state, reward, done, _info = env.step(action)
        if not greedy:
            ep.append(
                state=state,
                action=action,
                old_logprob=float(logprob.cpu().item()),
                value=float(value.cpu().item()),
                reward=float(reward),
                done=done,
            )
        total_reward += float(reward)
        if done:
            break
        state = next_state
    return (ep, env.makespan(), total_reward)


@torch.inference_mode()
def run_episodes_batch(
    model: DFAGPolicyValueNet,
    envs: List[FJSPEnv],
    greedy: bool = False,
    use_amp: bool = False,
) -> Tuple[List[EpisodeBuffer], List[float], List[float]]:
    states = [env.reset() for env in envs]
    episodes = [EpisodeBuffer() for _ in envs]
    rewards = [0.0 for _ in envs]
    done = [False for _ in envs]
    amp_enabled = bool(
        use_amp
        and next(model.parameters()).device.type == "cuda"
        and torch.cuda.is_bf16_supported()
    )
    while True:
        active = [idx for idx, flag in enumerate(done) if not flag]
        if not active:
            break
        active_states = [states[idx] for idx in active]
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled
        ):
            actions, logprobs, values = model.act_batch(active_states, greedy=greedy)
        if greedy:
            logprob_values = value_values = None
        else:
            logprob_values = logprobs.cpu().tolist()
            value_values = values.cpu().tolist()
        for pos, env_idx in enumerate(active):
            next_state, reward, is_done, _info = envs[env_idx].step(actions[pos])
            if not greedy:
                episodes[env_idx].append(
                    state=states[env_idx],
                    action=actions[pos],
                    old_logprob=float(logprob_values[pos]),
                    value=float(value_values[pos]),
                    reward=float(reward),
                    done=is_done,
                )
            rewards[env_idx] += float(reward)
            done[env_idx] = bool(is_done)
            states[env_idx] = next_state
    return (episodes, [env.makespan() for env in envs], rewards)


@torch.inference_mode()
def evaluate_envs(
    model: DFAGPolicyValueNet, envs: List[FJSPEnv], use_amp: bool = False
) -> float:
    model.eval()
    _episodes, makespans, _rewards = run_episodes_batch(
        model, envs, greedy=True, use_amp=use_amp
    )
    model.train()
    return float(sum(makespans) / max(1, len(makespans)))


@torch.inference_mode()
def evaluate_instances(
    model: DFAGPolicyValueNet, instances: List[FJSPInstance], use_amp: bool = False
) -> float:
    return evaluate_envs(
        model, [FJSPEnv(instance) for instance in instances], use_amp=use_amp
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/train.yaml",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the random seed in the YAML config.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default="",
        help="Initialize model weights from a compatible checkpoint.",
    )
    parser.add_argument(
        "--validation-data", type=Path, help="Directory of validation instances."
    )
    args = parser.parse_args()
    config_path = args.config.resolve()
    cfg = load_yaml(config_path)
    data_cfg = cfg.setdefault("data", {})
    for key in ("validation_dir", "train_dir"):
        if data_cfg.get(key):
            data_cfg[key] = str((config_path.parent / data_cfg[key]).resolve())
    if args.validation_data is not None:
        data_cfg["validation_dir"] = str(args.validation_data.resolve())
    validation_dir = data_cfg.get("validation_dir")
    if validation_dir and not Path(validation_dir).is_dir():
        parser.error(f"validation directory does not exist: {validation_dir}")
    requested_seed = args.seed if args.seed is not None else cfg.get("seed")
    cfg["seed"] = 42 if requested_seed is None else int(requested_seed)
    print(f"Training seed: {cfg['seed']}", flush=True)
    configure_torch_threads()
    set_seed(cfg["seed"])
    device = resolve_device(cfg.get("device", "auto"))
    output_dir = (config_path.parent / cfg.get("output_dir", "../runs")).resolve()
    run_dir = make_run_dir(output_dir, cfg.get("run_name", "dfag_rl"))
    save_yaml(cfg, run_dir / "config_resolved.yaml")
    model_cfg = cfg["model"]
    model = build_policy(model_cfg).to(device)
    if args.init_checkpoint:
        init_checkpoint = torch.load(
            args.init_checkpoint, map_location=device, weights_only=False
        )
        missing, unexpected = model.load_state_dict(
            init_checkpoint["model"], strict=False
        )
        if missing or unexpected:
            raise RuntimeError(
                f"Initialization checkpoint mismatch. missing={missing}, unexpected={unexpected}"
            )
        print(f"Initialized model from: {args.init_checkpoint}")
    ppo_cfg = cfg["ppo"]
    use_amp = bool(ppo_cfg.get("use_amp", False))
    episodes = int(ppo_cfg.get("episodes", 200))
    episodes_per_update = int(ppo_cfg.get("episodes_per_update", 8))
    expected_updates = max(
        1, (episodes + episodes_per_update - 1) // max(1, episodes_per_update)
    )
    total_updates = int(ppo_cfg.get("total_updates", expected_updates))
    if total_updates != expected_updates:
        raise ValueError(
            f"ppo.total_updates must match ceil(episodes / episodes_per_update): configured={total_updates}, expected={expected_updates}"
        )
    ppo_cfg["total_updates"] = total_updates
    save_yaml(cfg, run_dir / "config_resolved.yaml")
    trainer = PPOTrainer(
        model=model,
        lr=ppo_cfg.get("lr", 0.0003),
        gamma=ppo_cfg.get("gamma", 0.99),
        gae_lambda=ppo_cfg.get("gae_lambda", 0.95),
        clip_ratio=ppo_cfg.get("clip_ratio", 0.2),
        entropy_coef=ppo_cfg.get("entropy_coef", 0.01),
        value_coef=ppo_cfg.get("value_coef", 0.5),
        q_aux_coef=ppo_cfg.get("q_aux_coef", 0.0),
        max_grad_norm=ppo_cfg.get("max_grad_norm", 1.0),
        update_epochs=ppo_cfg.get("update_epochs", 4),
        minibatch_size=ppo_cfg.get("minibatch_size", 0),
        lr_schedule=ppo_cfg.get("lr_schedule", "constant"),
        min_lr=ppo_cfg.get("min_lr", 0.0),
        total_updates=ppo_cfg.get("total_updates", total_updates),
        warmup_updates=ppo_cfg.get("warmup_updates", 0),
        target_kl=ppo_cfg.get("target_kl", 0.03),
        stage1_updates=ppo_cfg.get("stage1_updates", 0),
        restart_warmup_updates=ppo_cfg.get("restart_warmup_updates", 0),
        restart_peak_lr=ppo_cfg.get("restart_peak_lr"),
        stage1_min_lr=ppo_cfg.get("stage1_min_lr"),
        final_min_lr=ppo_cfg.get("final_min_lr"),
        use_amp=use_amp,
    )
    logger = CSVLogger(
        run_dir / "train_log.csv",
        [
            "episode",
            "train_makespan",
            "train_reward",
            "eval_makespan",
            "loss",
            "policy_loss",
            "value_loss",
            "q_loss",
            "entropy",
            "approx_kl",
            "early_stopped",
            "update_epochs_ran",
            "lr",
            "samples",
            "buffer_size",
            "did_update",
            "did_eval",
            "episode_seconds",
            "update_seconds",
            "eval_seconds",
            "save_seconds",
        ],
    )
    seed = cfg["seed"]
    data_cfg = cfg.get("data", {})
    if data_cfg.get("train_dir"):
        train_set = load_instance_dir(data_cfg["train_dir"])
    else:
        icfg = cfg.get("instance", {})
        train_instances = int(icfg.get("train_instances", 0))
        if train_instances > 0:
            train_set = build_dataset(cfg, train_instances, seed=seed, prefix="train")
        else:
            train_set = []
            rng = random.Random(seed)
    eval_interval = int(ppo_cfg.get("eval_interval", 20))
    eval_instances = int(ppo_cfg.get("eval_instances", 20))
    if validation_dir:
        validation_cases = load_instance_dir(validation_dir, limit=eval_instances)
    else:
        fixed_validation = Path(__file__).parent / "env" / "validation_instances.json"
        validation_cases = load_instances(str(fixed_validation))[:eval_instances]
    if not validation_cases:
        raise ValueError("No validation instances are available.")
    validation_envs = [FJSPEnv(instance) for instance in validation_cases]
    best_eval = float("inf")
    buffer = []
    last_metrics = {
        "loss": 0.0,
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "q_loss": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "early_stopped": 0.0,
        "update_epochs_ran": 0.0,
        "samples": 0.0,
        "lr": trainer.current_lr(),
    }
    k_instance_reuse = max(1, int(ppo_cfg.get("k_instance_reuse", 1)))
    _cached_instances: List[FJSPInstance] = []
    _cached_envs: List[FJSPEnv] = []
    _instance_reuse_count = 0
    progress = tqdm(total=episodes, desc="Training DFAG-RL", miniters=1)
    ep_id = 1
    next_eval_episode = eval_interval
    while ep_id <= episodes:
        episode_start = time.perf_counter()
        update_seconds = 0.0
        eval_seconds = 0.0
        save_seconds = 0.0
        did_update = False
        did_eval = False
        model.train()
        to_update = max(1, episodes_per_update - len(buffer))
        to_eval = max(1, next_eval_episode - ep_id + 1)
        batch_size = min(to_update, to_eval, episodes - ep_id + 1)
        batch_start = ep_id
        instances = []
        online_rules = None
        if _instance_reuse_count % k_instance_reuse == 0 or not _cached_instances:
            _cached_instances = []
            if (
                not train_set
                and data_cfg.get("online_generate")
                and data_cfg.get("stratified_batch", False)
            ):
                online_rules = build_stratified_online_rules(
                    data_cfg["online_rule"], batch_size, rng
                )
            for offset in range(batch_size):
                current_ep = batch_start + offset
                if train_set:
                    _cached_instances.append(
                        train_set[(current_ep - 1) % len(train_set)]
                    )
                else:
                    _cached_instances.append(
                        build_instance(
                            cfg,
                            rng,
                            name=f"train_{current_ep}",
                            rule_override=online_rules[offset]
                            if online_rules
                            else None,
                        )
                    )
            _cached_envs = [FJSPEnv(instance) for instance in _cached_instances]
        _instance_reuse_count += 1
        envs = _cached_envs[:batch_size]
        batch_buffers, batch_makespans, batch_rewards = run_episodes_batch(
            model, envs, greedy=False, use_amp=use_amp
        )
        buffer.extend(batch_buffers)
        train_msp = float(sum(batch_makespans) / max(1, len(batch_makespans)))
        train_reward = float(sum(batch_rewards) / max(1, len(batch_rewards)))
        ep_id = batch_start + batch_size - 1
        progress.update(batch_size)
        if len(buffer) >= episodes_per_update or ep_id == episodes:
            update_start = time.perf_counter()
            last_metrics = trainer.update(buffer)
            update_seconds = time.perf_counter() - update_start
            did_update = True
            buffer.clear()
        eval_msp = ""
        # Validate the first batch and then at the configured interval.
        if ep_id >= next_eval_episode or batch_start == 1:
            eval_start = time.perf_counter()
            eval_msp_float = evaluate_envs(model, validation_envs, use_amp=use_amp)
            eval_seconds = time.perf_counter() - eval_start
            did_eval = True
            eval_msp = eval_msp_float
            while next_eval_episode <= ep_id:
                next_eval_episode += eval_interval
            if eval_msp_float < best_eval:
                best_eval = eval_msp_float
                save_start = time.perf_counter()
                torch.save(
                    {
                        "model": model.state_dict(),
                        "config": cfg,
                        "best_eval_makespan": best_eval,
                    },
                    run_dir / "best.pt",
                )
                save_seconds += time.perf_counter() - save_start
        if did_update or did_eval or ep_id == episodes:
            save_start = time.perf_counter()
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "best_eval_makespan": best_eval,
                },
                run_dir / "last.pt",
            )
            save_seconds += time.perf_counter() - save_start
        episode_seconds = time.perf_counter() - episode_start
        logger.write(
            {
                "episode": ep_id,
                "train_makespan": train_msp,
                "train_reward": train_reward,
                "eval_makespan": eval_msp,
                "buffer_size": len(buffer),
                "did_update": int(did_update),
                "did_eval": int(did_eval),
                "episode_seconds": episode_seconds,
                "update_seconds": update_seconds,
                "eval_seconds": eval_seconds,
                "save_seconds": save_seconds,
                **last_metrics,
            }
        )
        progress.set_postfix(
            train_msp=f"{train_msp:.1f}",
            best_eval=f"{best_eval:.1f}",
            upd=int(did_update),
            val=int(did_eval),
            sec=f"{episode_seconds:.2f}",
        )
        ep_id += 1
    if buffer:
        trainer.update(buffer)
    progress.close()
    logger.close()
    print(f"Saved run to: {run_dir}")
    print(f"Best eval makespan: {best_eval:.4f}")


if __name__ == "__main__":
    main()
