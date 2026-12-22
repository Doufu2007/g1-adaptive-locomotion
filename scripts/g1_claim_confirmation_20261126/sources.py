"""Fresh-source preparation; imports no simulator until an explicit benchmark.

Source jobs describe a budget, not a completed training result.  A short
benchmark is permanently ineligible as a trained source.  No pretrained
checkpoint is loaded by this module.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import numbers
import os
from pathlib import Path
import platform
import random
import re
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "results/g1_claim_confirmation_20261126/source_preflight"
SEEDS = (20262671, 20262672, 20262673, 20262674)
OLD_SOURCE = ROOT / "logs/rsl_rl/g1_velocity/2026-08-10_09-35-45_baseline_full"
CLOCK_PERIODS = (.55, .60, .70)
SOURCE_CODE_ASSETS = (
    "scripts/g1_claim_confirmation_20261126/sources.py", "scripts/train.py",
    "src/runtime_compat.py", "src/tasks/velocity/config/g1/rl_cfg.py",
    "src/tasks/velocity/config/g1/env_cfgs.py", "src/tasks/velocity/velocity_env_cfg.py",
    "src/tasks/velocity/rl/runner.py", "src/tasks/velocity/mdp/observations.py",
    "src/tasks/velocity/mdp/rewards.py", "src/tasks/velocity/phasor/mujoco_io.py",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def build_source_jobs(output_root, *, iterations, num_envs=64, seeds=SEEDS):
    """Four fresh random roots; the parent protocol must freeze the budget."""
    if len(seeds) != 4 or len(set(seeds)) != 4:
        raise ValueError("exactly four distinct source seeds are required")
    if type(iterations) is not int or iterations < 3 or type(num_envs) is not int or num_envs < 1:
        raise ValueError("source budget must be explicit and exceed the two-update benchmark")
    output_root = Path(output_root).resolve()
    return [dict(source_id=f"source_{index:02d}", seed=seed,
                 task="Unitree-G1-Flat", initialization="fresh_random",
                 ancestor_sha256=[], resume=False, iterations=iterations,
                 num_envs=num_envs, steps=24, transitions=iterations * num_envs * 24,
                 output=str(output_root / f"source_{index:02d}_seed{seed}"),
                 budget_status="REQUIRES_PARENT_PROTOCOL_FREEZE", source_eligible=False)
            for index, seed in enumerate(seeds, 1)]


def make_benchmark_job(output, *, num_envs=64, amendment_id=None, seed=SEEDS[0]):
    if type(num_envs) is not int or not 1 <= num_envs <= 4096:
        raise ValueError("engineering benchmark batch must be between 1 and 4096")
    if num_envs != 64 and not amendment_id:
        raise ValueError("changed engineering batch requires an explicit protocol amendment")
    return dict(source_id="engineering_benchmark", task="Unitree-G1-Flat", seed=seed,
                initialization="fresh_random", ancestor_sha256=[], resume=False,
                iterations=2, num_envs=num_envs, steps=24, transitions=2 * num_envs * 24,
                benchmark=True, source_eligible=False, amendment_id=amendment_id,
                wall_cap_seconds=600, checkpoint_interval=100, output=str(Path(output).resolve()))


def load_benchmark_amendment(path, expected_sha256, *, num_envs):
    path = Path(path).resolve()
    if sha256(path) != expected_sha256:
        raise ValueError("benchmark amendment hash changed")
    amendment = json.loads(path.read_text(encoding="utf-8"))
    if (amendment.get("status") != "LOCKED_BEFORE_BATCH_SCALING" or
            amendment.get("scope") != "ENGINEERING_THROUGHPUT_ONLY" or
            amendment.get("source_eligible") is not False):
        raise ValueError("benchmark amendment is not locked for engineering-only use")
    candidates = [row for row in amendment["batch_scaling"] if row["num_envs"] == num_envs]
    if len(candidates) != 1 or candidates[0] != dict(num_envs=num_envs, updates=2,
            steps_per_update=24, max_transitions=2 * num_envs * 24, timeout_seconds=600):
        raise ValueError("batch budget is outside the locked benchmark amendment")
    return dict(path=str(path), sha256=expected_sha256, budget=candidates[0])


def load_locked_source_job(path, expected_sha256):
    path = Path(path).resolve()
    if sha256(path) != expected_sha256:
        raise ValueError("source job hash changed")
    job = json.loads(path.read_text(encoding="utf-8"))
    if job.get("budget_status") != "LOCKED":
        raise ValueError("source budget is not locked")
    if (job.get("task") != "Unitree-G1-Flat" or job.get("initialization") != "fresh_random" or
            job.get("resume") is not False or job.get("ancestor_sha256") or
            job.get("benchmark", False) or any(k in job for k in ("load_checkpoint", "load_run", "source_checkpoint"))):
        raise ValueError("source job must initialize fresh without pretrained loading")
    if (type(job.get("iterations")) is not int or job["iterations"] <= 2 or
            type(job.get("num_envs")) is not int or not 1 <= job["num_envs"] <= 4096 or
            job.get("steps") != 24 or job.get("seed") not in SEEDS or
            job.get("transitions") != job["iterations"] * job["num_envs"] * 24):
        raise ValueError("source budget or seed is invalid")
    if (type(job.get("wall_cap_seconds")) is not int or not 60 <= job["wall_cap_seconds"] <= 14400 or
            type(job.get("checkpoint_interval")) is not int or not 1 <= job["checkpoint_interval"] <= 100):
        raise ValueError("source wall cap/checkpoint interval is outside the bounded contract")
    protocol = Path(job["protocol_path"]).resolve()
    if sha256(protocol) != job["protocol_sha256"]:
        raise ValueError("source protocol hash changed")
    if not set(SOURCE_CODE_ASSETS) <= set(job.get("code_sha256", {})):
        raise ValueError("source code hash coverage is incomplete")
    for name, expected in job["code_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError("source code hash changed: " + name)
    job.update(job_path=str(path), job_sha256=expected_sha256, source_eligible=False, benchmark=False)
    return job


def mark_interrupted_run(output, reason, *, seconds):
    output = Path(output)
    path = output / "manifest.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    # A worker may finish just as the supervisor's timeout fires. Preserve its
    # completed budget, but never promote the checkpoint to source eligibility.
    if record.get("status") != "COMPLETED":
        record["status"] = "PARTIAL"
    record.update(source_eligible=False, interruption=reason, wall_cap_seconds=seconds,
                  ended_at=datetime.now(timezone.utc).isoformat())
    write_json(path, record)
    write_json(output / "timeout.json", dict(status=record["status"], reason=reason,
               seconds=seconds, source_eligible=False))
    return record


def require_finite(value, label):
    """Reject NaN/Inf in nested observations, scalar losses or tensor states."""
    import torch
    if isinstance(value, torch.Tensor):
        if not bool(torch.isfinite(value).all()):
            raise ValueError("nonfinite " + label)
    elif hasattr(value, "items"):
        for key, item in value.items():
            require_finite(item, label + "." + str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            require_finite(item, label + "." + str(index))
    elif isinstance(value, numbers.Real) and not math.isfinite(value):
        raise ValueError("nonfinite " + label)


def check_training_finite(losses, actor, critic, optimizer):
    require_finite(losses, "losses")
    require_finite(actor.state_dict(), "actor")
    require_finite(critic.state_dict(), "critic")
    require_finite(optimizer.state_dict(), "optimizer")


def mark_child_exit(output, exit_code):
    """Terminalize a crashed worker without replacing its progress/artifacts."""
    path = Path(output) / "manifest.json"
    record = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    now = datetime.now(timezone.utc).isoformat()
    if record.get("status") not in ("COMPLETED", "FAILED", "PARTIAL"):
        record.update(status="FAILED", failure_reason="CHILD_EXIT_NONZERO")
    record.update(source_eligible=False, child_exit_code=exit_code, child_exit_observed_at=now)
    record.setdefault("ended_at", now)
    write_json(path, record)
    return record


def validate_lineage(records, *, forbidden_hashes=()):
    """Check manifests, never infer independence from run names or new PPO seeds.

    Actual artifact hashes must first be recomputed by the caller.  Distinct
    hashes reject obvious reuse; they are not proof against fabricated records.
    """
    if len(records) != 4:
        raise ValueError("exactly four independently trained sources are required")
    forbidden = set(forbidden_hashes)
    for field in ("source_id", "seed", "checkpoint_sha256", "actor_sha256", "initial_actor_sha256"):
        values = [r[field] for r in records]
        if len(set(values)) != 4:
            raise ValueError("duplicate source " + field)
    budgets = {(r["iterations"], r["num_envs"], r["steps"]) for r in records}
    if len(budgets) != 1:
        raise ValueError("source budgets differ")
    for record in records:
        if record["initialization"] != "fresh_random" or record["ancestor_sha256"]:
            raise ValueError("source has a pretrained ancestor")
        if forbidden & {record[k] for k in ("checkpoint_sha256", "actor_sha256", "initial_actor_sha256")}:
            raise ValueError("forbidden historical source hash")
        if record["benchmark"] or record["status"] != "COMPLETED" or record["iterations"] <= 2:
            raise ValueError("benchmark or incomplete run is not an eligible source")
        if (record["completed_updates"] != record["iterations"] or
                record["collected_transitions"] != record["iterations"] * record["num_envs"] * record["steps"]):
            raise ValueError("source did not complete its frozen transition budget")
        gate = record.get("quality_gate", {})
        if gate.get("status") != "PASS" or not gate.get("protocol_sha256"):
            raise ValueError("source quality has not passed a prespecified gate")
    return True


def validate_splits(physical_map_hashes):
    """Use physical terrain array hashes, not just labels or generator seeds."""
    names = ("train", "validation", "test")
    groups = {name: set(physical_map_hashes[name]) for name in names}
    if any(not groups[name] for name in names):
        raise ValueError("all physical-map splits must be present")
    for index, name in enumerate(names):
        for other in names[index + 1:]:
            if groups[name] & groups[other]:
                raise ValueError(f"physical map overlap: {name}/{other}")
    return True


def validate_cell_pairing(cells):
    """One PHASOR and three separately trained clocks per source/PPO seed."""
    groups = {}
    for cell in cells:
        groups.setdefault((cell["source_id"], cell["ppo_seed"]), []).append(cell)
    if not groups:
        raise ValueError("no paired training cells")
    fields = ("source_sha256", "initial_actor_sha256", "initial_critic_sha256",
              "initial_normalizer_sha256", "initial_optimizer_sha256", "reward_sha256",
              "ppo_sha256", "fixed_e_sha256", "train_maps_sha256", "iterations", "num_envs", "steps")
    for group in groups.values():
        identity = [(c["method"], c["period"]) for c in group]
        if len(group) != 4 or set(identity) != {("phasor", None), *[("clock", p) for p in CLOCK_PERIODS]}:
            raise ValueError("each pair needs PHASOR and all three independently trained clock periods")
        for field in fields:
            if len({c[field] for c in group}) != 1:
                raise ValueError("paired cell mismatch: " + field)
    return True


def preflight():
    """Read-only inventory; no simulator construction, CUDA kernels or training."""
    packages = {}
    for name in ("torch", "mjlab", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib", "pytest"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "UNAVAILABLE"
    assets = [Path(__file__), *[ROOT / name for name in (
        "scripts/train.py", "scripts/g1_stateful_flat_ppo.py", "scripts/g1_phase_supplement_20261031.py",
        "src/tasks/velocity/config/g1/rl_cfg.py", "src/tasks/velocity/config/g1/env_cfgs.py",
        "src/tasks/velocity/velocity_env_cfg.py", "src/tasks/velocity/rl/runner.py")]]
    assets += [OLD_SOURCE / "params/agent.yaml", OLD_SOURCE / "params/env.yaml"]
    assets += list(OLD_SOURCE.glob("model_*.pt"))
    hashes = {str(p.relative_to(ROOT)): sha256(p) if p.is_file() else "UNAVAILABLE" for p in assets}
    compile_status = {}
    for path in assets:
        if path.suffix == ".py" and path.is_file():
            try:
                compile(path.read_text(encoding="utf-8"), str(path), "exec")
                compile_status[str(path.relative_to(ROOT))] = "PASS"
            except SyntaxError as error:
                compile_status[str(path.relative_to(ROOT))] = repr(error)
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True, check=False)
    original = {}
    for filename, fields in (("agent.yaml", ("seed", "num_steps_per_env", "max_iterations", "resume")),
                             ("env.yaml", ("num_envs",))):
        path = OLD_SOURCE / "params" / filename
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        for field in fields:
            match = re.search(r"^\s*" + field + r": ([^\r\n]+)", text, re.M)
            original[field] = match.group(1) if match else "UNAVAILABLE"
    checkpoint_summary = {}
    try:
        import torch
        checkpoint = torch.load(OLD_SOURCE / "model_9900.pt", map_location="cpu", weights_only=False)
        counter = checkpoint["infos"]["env_state"]["common_step_counter"]
        checkpoint_summary = dict(
            checkpoint="model_9900.pt", saved_iter=checkpoint["iter"],
            completed_updates=int(counter) // 24, environment_steps_per_env=int(counter),
            configured_num_envs=int(original["num_envs"]),
            actual_transitions=int(counter) * int(original["num_envs"]),
            actor_input_dim=int(checkpoint["actor_state_dict"]["mlp.0.weight"].shape[1]),
            critic_input_dim=int(checkpoint["critic_state_dict"]["mlp.0.weight"].shape[1]),
            status="HISTORICAL_SHARED_ANCESTOR_EXCLUDED_FROM_NEW_SOURCES")
    except Exception as error:
        checkpoint_summary = dict(status="UNAVAILABLE", error=repr(error))
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    return dict(schema="g1.claim.source_preflight.v1", at=datetime.now(timezone.utc).isoformat(),
                status="INVENTORY_ONLY", python=sys.version, executable=sys.executable,
                platform=platform.platform(), packages=packages, gpu=gpu.stdout.strip() or gpu.stderr.strip(),
                source_configuration=original, historical_checkpoint=checkpoint_summary,
                assets=hashes, compile_status=compile_status,
                git_commit=git.stdout.strip(), git_dirty=bool(dirty.stdout),
                source_eligible=False, training_started=False,
                budget_options={
                    "historical_checkpoint_equivalent": dict(iterations=9901, num_envs=4096, steps=24,
                                                              transitions=973307904, frozen=False),
                    "new_low_budget_example": dict(iterations=10001, num_envs=64, steps=24,
                                                   transitions=15361536, frozen=False,
                                                   interpretation="new low-budget source; not equivalent to original source")},
                note="No source budget is frozen here; parent protocol must select it after measured benchmark.")


def _state_sha(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _config_value(value):
    if isinstance(value, dict):
        return {str(k): _config_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_config_value(v) for v in value]
    if callable(value):
        return value.__module__ + "." + value.__qualname__
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


class _WallTimeLimit(RuntimeError):
    pass


def fresh_worker(job, device):
    """Run only the supplied budget; no checkpoint load or automatic eligibility."""
    output, seed = Path(job["output"]).resolve(), job["seed"]
    output.mkdir(parents=True, exist_ok=False)
    record = dict(job, schema="g1.claim.fresh_source_run.v2", status="RUNNING",
                  source_eligible=False, initialization="fresh_random", ancestor_sha256=[],
                  planned_transitions=job["transitions"], completed_updates=0, collected_transitions=0,
                  quality_gate={"status": "UNKNOWN", "reason": "independent quality evaluation required"},
                  started_at=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                  pythonhashseed=os.environ.get("PYTHONHASHSEED"), device=device)
    record["runtime_asset_sha256"] = {name: sha256(ROOT / name) for name in SOURCE_CODE_ASSETS}
    write_json(output / "manifest.json", record)
    env, runner = None, None
    steps, completed = 0, 0
    last_losses = {}
    start = time.perf_counter()
    try:
        if shutil.disk_usage(output).free < 10 * 1024 ** 3:
            raise ValueError("disk below 10 GiB floor before source/benchmark initialization")
        # Reuse the existing runtime shims, not site-packages modifications.
        from scripts import train
        import numpy as np
        import torch
        import src.tasks  # noqa: F401
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
        from src.tasks.velocity.phasor.mujoco_io import install_mjlab_scene_xml_unicode_compat
        install_mjlab_scene_xml_unicode_compat()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        cfg = load_env_cfg("Unitree-G1-Flat")
        cfg.scene.num_envs = job["num_envs"]
        cfg.seed = seed
        agent = load_rl_cfg("Unitree-G1-Flat")
        agent.seed, agent.max_iterations = seed, job["iterations"]
        agent.resume, agent.upload_model, agent.logger = False, False, "tensorboard"
        agent.save_interval = job["checkpoint_interval"]
        if agent.num_steps_per_env != 24:
            raise ValueError("unexpected rollout length")
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device), clip_actions=agent.clip_actions)
        original_step = env.step
        def counted_step(action):
            nonlocal steps
            require_finite(action, "PPO action")
            result = original_step(action)
            steps += job["num_envs"]
            require_finite(result[0], "observations")
            require_finite(result[1], "rewards")
            return result
        env.step = counted_step
        torch.manual_seed(seed + 1000)
        torch.cuda.manual_seed_all(seed + 1000)
        runner_cls = load_runner_cls("Unitree-G1-Flat") or MjlabOnPolicyRunner
        runner = runner_cls(env, asdict(agent), str(output), device=device)
        if runner.alg.optimizer.state:
            raise ValueError("optimizer must start empty")
        check_training_finite({}, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
        initial_observations = env.get_observations()
        require_finite(initial_observations, "initial observations")
        initial_state = dict(actor=runner.alg.actor.state_dict(), critic=runner.alg.critic.state_dict(),
                             optimizer=runner.alg.optimizer.state_dict(),
                             python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                             torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
        initial_path = output / "initial_state.pt"
        torch.save(initial_state, initial_path)
        record.update(initial_actor_sha256=_state_sha(runner.alg.actor),
                      initial_critic_sha256=_state_sha(runner.alg.critic),
                      initial_state_path=str(initial_path), initial_state_sha256=sha256(initial_path),
                      fresh_optimizer_verified=True,
                      observation_dimensions={k: list(v.shape) for k, v in initial_observations.items()},
                      initialization_seconds=time.perf_counter() - start)
        write_json(output / "agent_config.json", asdict(agent))
        write_json(output / "environment_config.json", _config_value(asdict(cfg)))
        record.update(ppo_config_sha256=sha256(output / "agent_config.json"),
                      task_config_sha256=sha256(output / "environment_config.json"))
        original_save = runner.save
        def checked_save(path, infos=None):
            check_training_finite(last_losses, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
            state = dict(completed_updates=completed, collected_transitions=steps,
                         source_id=job["source_id"], seed=seed, ancestor_sha256=[],
                         job_sha256=job.get("job_sha256"), python_rng=random.getstate(),
                         numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all())
            original_save(path, dict(infos or {}, fresh_source_state=state))
            record.update(latest_checkpoint=str(path), latest_checkpoint_sha256=sha256(path),
                          latest_checkpoint_completed_updates=completed)
            write_json(output / "manifest.json", record)
        runner.save = checked_save
        write_json(output / "manifest.json", record)
        train_start = time.perf_counter()
        update_end = train_start
        update_seconds = []
        original_update = runner.alg.update
        def timed_update(*args, **kwargs):
            nonlocal update_end, completed, last_losses
            result = original_update(*args, **kwargs)
            completed += 1
            last_losses = result
            check_training_finite(result, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            finished = time.perf_counter()
            update_seconds.append(finished - update_end)
            update_end = finished
            if steps != completed * job["num_envs"] * 24:
                raise ValueError("actual rollout transitions differ from completed update budget")
            record.update(completed_updates=completed, collected_transitions=steps,
                          per_update_wall_seconds=update_seconds,
                          elapsed_seconds=time.perf_counter() - start)
            write_json(output / "manifest.json", record)
            if shutil.disk_usage(output).free < 10 * 1024 ** 3:
                raise ValueError("disk below 10 GiB floor during source/benchmark training")
            if (not job["benchmark"] and completed < job["iterations"] and
                    time.perf_counter() - start >= job["wall_cap_seconds"] - 30):
                raise _WallTimeLimit("graceful source wall cap; preserving latest completed update")
            return result
        runner.alg.update = timed_update
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        runner.learn(num_learning_iterations=job["iterations"], init_at_random_ep_len=True)
        check_training_finite(last_losses, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
        final = output / f"model_{job['iterations'] - 1}.pt"
        if completed != job["iterations"] or steps != job["transitions"] or not final.is_file():
            raise ValueError("fresh-source/benchmark budget or final checkpoint mismatch")
        gpu_memory = {}
        if device.startswith("cuda"):
            gpu_free, gpu_total = torch.cuda.mem_get_info()
            gpu_memory = dict(torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                              device_free_bytes=gpu_free, device_total_bytes=gpu_total)
        import psutil
        memory = psutil.virtual_memory()
        record.update(status="COMPLETED", completed_updates=completed, collected_transitions=steps,
                      training_seconds=time.perf_counter() - train_start,
                      per_update_wall_seconds=update_seconds,
                      historical_source_projection=dict(
                          reference_transitions=973307904,
                          gpu_hours_per_source=973307904 / (job["num_envs"] * 24) * update_seconds[-1] / 3600,
                          gpu_hours_four_sources=4 * 973307904 / (job["num_envs"] * 24) * update_seconds[-1] / 3600,
                          basis="last measured update at declared batch, linear extrapolation; not a resource guarantee"),
                      gpu_memory=gpu_memory,
                      system_memory=dict(total_bytes=memory.total, available_bytes=memory.available,
                                         process_rss_bytes=psutil.Process().memory_info().rss),
                      checkpoint=str(final), checkpoint_sha256=sha256(final),
                      actor_sha256=_state_sha(runner.alg.actor),
                      interpretation=("engineering throughput only; no source quality evidence" if job["benchmark"]
                                      else "frozen fresh-training budget complete; quality gate still UNKNOWN"))
    except _WallTimeLimit as error:
        record.update(status="PARTIAL", interruption="WALL_TIME_LIMIT", error=str(error))
        if runner is not None and completed:
            runner.current_learning_iteration = completed - 1
            runner.save(str(output / f"model_{completed - 1}.pt"))
    except BaseException as error:
        record.update(status="FAILED", error=repr(error), traceback=traceback.format_exc(),
                      completed_updates=completed, collected_transitions=steps)
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as error:
                record["environment_close_error"] = repr(error)
        record.update(elapsed_seconds=time.perf_counter() - start,
                      ended_at=datetime.now(timezone.utc).isoformat())
        write_json(output / "manifest.json", record)
    return record


def benchmark_worker(output, seed, device, *, num_envs=64, amendment=None):
    job = make_benchmark_job(output, seed=seed, num_envs=num_envs,
                             amendment_id=amendment["sha256"] if amendment else None)
    if amendment:
        job["protocol_amendment"] = amendment
    return fresh_worker(job, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "benchmark", "_benchmark", "train-source", "_train-source"),
                        default="preflight")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--amendment", type=Path)
    parser.add_argument("--amendment-sha256")
    parser.add_argument("--job", type=Path)
    parser.add_argument("--job-sha256")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    parser.add_argument("--timeout-seconds", type=int)
    args = parser.parse_args()
    if args.stage == "preflight":
        result = preflight()
        write_json(args.output / "inventory.json", result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    source_stage = args.stage in ("train-source", "_train-source")
    amendment = None
    if source_stage:
        if not args.job or not args.job_sha256:
            parser.error("source training requires --job and --job-sha256 for an existing locked job")
        if args.seed is not None or args.num_envs is not None or args.timeout_seconds is not None:
            parser.error("source seed, batch and wall cap must come only from the locked job JSON")
        job = load_locked_source_job(args.job, args.job_sha256)
        output, seed, timeout = Path(job["output"]), job["seed"], job["wall_cap_seconds"]
        child_stage = "_train-source"
        extra = ["--job", str(args.job.resolve()), "--job-sha256", args.job_sha256]
    else:
        num_envs = args.num_envs if args.num_envs is not None else 64
        if args.amendment or args.amendment_sha256:
            if not args.amendment or not args.amendment_sha256:
                parser.error("both --amendment and --amendment-sha256 are required")
            amendment = load_benchmark_amendment(args.amendment, args.amendment_sha256, num_envs=num_envs)
        job = make_benchmark_job(args.output, num_envs=num_envs, seed=args.seed or SEEDS[0],
                                 amendment_id=amendment["sha256"] if amendment else None)
        output, seed = Path(job["output"]), job["seed"]
        timeout = args.timeout_seconds if args.timeout_seconds is not None else 600
        if not 1 <= timeout <= 600:
            parser.error("benchmark timeout must be between 1 and 600 seconds")
        child_stage = "_benchmark"
        extra = ["--output", str(output), "--seed", str(seed), "--num-envs", str(num_envs)]
        if amendment:
            extra += ["--amendment", amendment["path"], "--amendment-sha256", amendment["sha256"]]
    if args.stage.startswith("_"):
        if source_stage:
            result = fresh_worker(job, args.device)
        else:
            result = benchmark_worker(output, seed, args.device, num_envs=num_envs, amendment=amendment)
        raise SystemExit(0 if result["status"] == "COMPLETED" else 124)
    if output.exists():
        parser.error("output must be a new directory; preserve prior attempts")
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_suffix(".log")
    command = [sys.executable, "-u", "-m", "scripts.g1_claim_confirmation_20261126.sources",
               "--stage", child_stage, "--device", args.device, *extra]
    environment = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONIOENCODING="utf-8",
                       WANDB_MODE="disabled", WANDB_DISABLED="true", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    with log.open("x", encoding="utf-8") as stream:
        try:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=timeout, check=False)
        except subprocess.TimeoutExpired:
            mark_interrupted_run(output, "WALL_TIME_LIMIT", seconds=timeout)
            raise SystemExit(124)
    if result.returncode:
        mark_child_exit(output, result.returncode)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
