"""Separate four-episode source-usability pilot; never edits a training record."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (20262681, 20262682, 20262683, 20262684)
HELPER = ROOT / "scripts/g1_closed_loop_metrics.py"
HELPER_SHA256 = "05131849cdb33a4ea879da7c6e035046e3d5d08c459a2f7f963a41c4cd93e3f3"
TRAIN_RUNNER_SHA256 = "5350aaea23e9408455c3d2955dce5f89b4948bc782753efa6b49af3e09536713"
QUALITY_SPEC = dict(
    terrain="flat", eval_seeds=list(SEEDS), parallel_worlds=4, scenario="steady",
    command_mps=[.5, 0., 0.], control_hz=50, horizon_seconds=20, clock_period_seconds=.6,
    all_episodes_must_pass=True,
    episode_gate=dict(finite_raw_and_action=True, fell=False, min_survival_seconds=19.98,
                      min_forward_displacement_m=6., max_fixed_horizon_forward_velocity_mae_mps=.25))
ACTOR_TERMS = ("base_ang_vel", "projected_gravity", "command", "phase", "joint_pos", "joint_vel", "actions")
SNAPSHOT_INTERVAL_STEPS = 25


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def reserve_output(path):
    Path(path).mkdir(parents=True, exist_ok=False)


def load_protocol(path, expected_sha256):
    if sha256(path) != expected_sha256:
        raise ValueError("quality protocol hash changed")
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if (record.get("status") != "LOCKED" or record.get("scope") != "SOURCE_USABILITY_PILOT" or
            record.get("validation") != QUALITY_SPEC):
        raise ValueError("quality protocol spec differs from the locked four-episode usability gate")
    return record


def verify_runtime_asset_hashes(record, *, root=ROOT):
    """Verify every runtime/code asset recorded by the completed source run."""
    runtime = record.get("runtime_asset_sha256")
    code = record.get("code_sha256")
    if not isinstance(runtime, dict) or not runtime:
        raise ValueError("source manifest lacks runtime asset hashes")
    if code is not None and not isinstance(code, dict):
        raise ValueError("source manifest code_sha256 is malformed")
    combined = dict(runtime)
    combined.update(code or {})
    for name, expected in combined.items():
        path = Path(name)
        if not path.is_absolute():
            path = Path(root) / path
        if not path.is_file():
            raise ValueError("runtime asset missing: " + name)
        actual = sha256(path)
        if actual != expected:
            raise ValueError("runtime asset hash changed: " + name)
    return combined


def _raw_snapshot_values(row):
    import numpy as np
    return {key: np.asarray(value) for key, value in row.items() if key not in ("seed", "fell")}


def persist_raw_snapshot(output, rows, *, completed_steps):
    """Atomically persist all four partial episodes for hard-kill recovery."""
    import numpy as np
    output = Path(output)
    snapshot_dir = output / "raw_snapshots"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    episodes = []
    for row in rows:
        path = snapshot_dir / f"steady_{row['seed']}.npz"
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **_raw_snapshot_values(row), fell=np.asarray(row["fell"]))
        temporary.replace(path)
        episodes.append(dict(seed=int(row["seed"]), path=str(path.relative_to(output)),
                             sha256=sha256(path), observed_steps=len(row["time"])))
    manifest = dict(schema="g1.claim.source_quality_raw_snapshot.v1", status="PARTIAL",
                    completed_steps=int(completed_steps), captured_at=datetime.now(timezone.utc).isoformat(),
                    episodes=episodes)
    write_json(output / "raw_snapshot_manifest.json", manifest)
    return manifest


def mark_quality_timeout(output, queue_output, *, child_exit_code=124):
    """Record a hard-killed child while retaining its latest atomic snapshot."""
    output, queue_output = Path(output), Path(queue_output)
    manifest_path = output / "manifest.json"
    record = _read_json(manifest_path) if manifest_path.exists() else {}
    snapshot_path = output / "raw_snapshot_manifest.json"
    snapshot = _read_json(snapshot_path) if snapshot_path.exists() else None
    record.update(status="FAILED", failure_reason="QUALITY_WALL_TIME_LIMIT",
                  child_exit_code=child_exit_code, source_eligible=False,
                  ended_at=datetime.now(timezone.utc).isoformat())
    if snapshot is not None:
        record.update(raw_snapshot_manifest="raw_snapshot_manifest.json",
                      raw_snapshot_manifest_sha256=sha256(snapshot_path),
                      raw_snapshot_completed_steps=snapshot.get("completed_steps"))
    write_json(manifest_path, record)
    write_json(queue_output / "quality_timeout.json", dict(schema="g1.claim.source_quality_timeout.v1",
               status="FAILED", child_exit_code=child_exit_code, source_eligible=False,
               raw_snapshot_manifest=record.get("raw_snapshot_manifest"),
               raw_snapshot_manifest_sha256=record.get("raw_snapshot_manifest_sha256"),
               captured_at=datetime.now(timezone.utc).isoformat()))
    return record


def _metric_helper():
    if sha256(HELPER) != HELPER_SHA256:
        raise ValueError("bound fixed-horizon metric helper changed")
    from scripts.g1_closed_loop_metrics import fixed_horizon_mae
    if tuple(inspect.signature(fixed_horizon_mae).parameters) != ("velocity", "commands"):
        raise ValueError("fixed_horizon_mae helper signature changed")
    return fixed_horizon_mae


def gate_episodes(rows):
    """Score all raw rows; failed/early/nonfinite episodes remain in the result."""
    import numpy as np
    if len(rows) != 4 or {r["seed"] for r in rows} != set(SEEDS):
        raise ValueError("quality requires exactly the four fixed validation seeds")
    metric = _metric_helper()
    results = []
    for row in rows:
        arrays = {key: np.asarray(row[key]) for key in
                  ("time", "forward_velocity", "forward_position", "observation", "actions")}
        n = len(arrays["time"])
        if (not 0 <= n <= 1000 or any(len(v) != n for v in arrays.values()) or
                arrays["observation"].shape != (n, 98) or arrays["actions"].shape != (n, 29)):
            raise ValueError("invalid source-quality telemetry shapes")
        if not np.allclose(arrays["time"], np.arange(n) * .02, atol=1e-10, rtol=0):
            raise ValueError("source-quality telemetry is not on the locked 50 Hz time grid")
        finite = all(np.isfinite(value).all() for value in arrays.values()) and n > 0
        # Check any additional raw numeric arrays too, e.g. root quaternion or reward.
        for key, value in row.items():
            if key not in ("seed", "fell") and isinstance(value, (list, tuple, np.ndarray)):
                finite = finite and bool(np.isfinite(np.asarray(value)).all())
        mae = metric(arrays["forward_velocity"], np.full(1000, .5)) if finite else None
        displacement = float(arrays["forward_position"][-1] - arrays["forward_position"][0]) if finite else None
        survival = n * .02
        criteria = dict(finite=bool(finite), no_fall=not bool(row["fell"]),
                        survival_at_least_19_98s=survival >= 19.98 - 1e-12,
                        displacement_at_least_6m=displacement is not None and displacement >= 6.,
                        fixed_horizon_mae_at_most_0_25=mae is not None and mae <= .25)
        results.append(dict(seed=int(row["seed"]), status="PASS" if all(criteria.values()) else "FAIL",
                            observed_steps=n, horizon_steps=1000, survival_seconds=survival,
                            fell=bool(row["fell"]), forward_displacement_m=displacement,
                            fixed_horizon_forward_mae_mps=mae, criteria=criteria))
    return dict(status="PASS" if all(r["status"] == "PASS" for r in results) else "FAIL",
                scope="SOURCE_USABILITY_PILOT", proves_convergence=False,
                source_eligible=False, episodes=results, quality_spec=QUALITY_SPEC,
                interpretation="Four fixed validation episodes test usability only; no convergence or four-source confirmation.")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_training_inputs(manifest_path, expected_sha256, protocol):
    manifest_path = Path(manifest_path).resolve()
    if sha256(manifest_path) != expected_sha256:
        raise ValueError("source training manifest hash changed")
    trained = _read_json(manifest_path)
    verify_runtime_asset_hashes(trained)
    if (trained.get("status") != "COMPLETED" or trained.get("benchmark") is not False or
            trained.get("initialization") != "fresh_random" or trained.get("ancestor_sha256") or
            trained.get("completed_updates") != trained.get("iterations") or
            trained.get("collected_transitions") != trained.get("transitions")):
        raise ValueError("quality requires the final completed fresh-source budget")
    for key, expected in protocol["first_source"].items():
        if trained.get(key) != expected:
            raise ValueError("source run differs from locked source-pilot protocol: " + key)
    if trained.get("protocol_sha256") != sha256(trained["protocol_path"]):
        raise ValueError("source training protocol changed")
    files = dict(policy=manifest_path.parent / "policy.onnx", checkpoint=Path(trained["checkpoint"]),
                 task_config=manifest_path.parent / "environment_config.json",
                 ppo_config=manifest_path.parent / "agent_config.json")
    expected = dict(checkpoint=trained["checkpoint_sha256"], task_config=trained["task_config_sha256"],
                    ppo_config=trained["ppo_config_sha256"])
    for name, digest in expected.items():
        if sha256(files[name]) != digest:
            raise ValueError("source training artifact changed: " + name)
    if files["checkpoint"].name != f"model_{trained['iterations'] - 1}.pt":
        raise ValueError("only the final budget checkpoint may be tested")
    task = _read_json(files["task_config"])
    actor = task["observations"]["actor"]
    phase = actor["terms"]["phase"]
    if (tuple(actor["terms"]) != ACTOR_TERMS or not phase["func"].endswith(".phase") or
            phase["params"] != dict(period=.6, command_name="twist")):
        raise ValueError("source actor layout or clock 0.6 differs from quality protocol")
    agent = _read_json(files["ppo_config"])
    if (agent["actor"]["hidden_dims"] != [512, 256, 128] or agent["actor"]["activation"] != "elu" or
            not agent["actor"]["obs_normalization"] or not agent["critic"]["obs_normalization"]):
        raise ValueError("source actor/critic normalizer or architecture differs")
    trained["verified_runtime_asset_sha256"] = dict(trained["runtime_asset_sha256"])
    return trained, files


def run_quality(manifest_path, manifest_sha256, protocol_path, protocol_sha256, output, policy_sha256=None):
    protocol = load_protocol(protocol_path, protocol_sha256)
    trained, files = verify_training_inputs(manifest_path, manifest_sha256, protocol)
    if trained["protocol_sha256"] != protocol_sha256:
        raise ValueError("quality and source training must bind the same locked pilot protocol")
    if policy_sha256 is not None and sha256(files["policy"]) != policy_sha256:
        raise ValueError("final policy hash differs from the post-training frozen input")
    _metric_helper()
    if sha256(ROOT / "scripts/g1_claim_confirmation_20261126/sources.py") != TRAIN_RUNNER_SHA256:
        raise ValueError("bound fresh-source runtime changed")
    output = Path(output).resolve()
    import numpy as np
    reserve_output(output)
    record = dict(schema="g1.claim.source_usability_run.v1", status="RUNNING",
                  scope="SOURCE_USABILITY_PILOT", source_eligible=False,
                  source_id=trained["source_id"], seed=trained["seed"], quality_spec=QUALITY_SPEC,
                  protocol=str(Path(protocol_path).resolve()), protocol_sha256=protocol_sha256,
                  training_manifest=str(Path(manifest_path).resolve()), training_manifest_sha256=manifest_sha256,
                  helper_sha256=HELPER_SHA256, source_code_sha256=sha256(__file__),
                  training_runner_sha256=TRAIN_RUNNER_SHA256,
                  training_runtime_asset_sha256=dict(trained["runtime_asset_sha256"]),
                  input_artifacts={k: dict(path=str(p), sha256=sha256(p)) for k, p in files.items()},
                  started_at=datetime.now(timezone.utc).isoformat())
    write_json(output / "manifest.json", record)
    env = None
    rows = [dict(seed=s, fell=False, time=[], forward_velocity=[], forward_position=[],
                 observation=[], actions=[], root_position=[], root_quaternion=[], reward=[]) for s in SEEDS]
    completed_steps = 0
    def checkpoint_raw_snapshot():
        snapshot = persist_raw_snapshot(output, rows, completed_steps=completed_steps)
        record["raw_snapshot_manifest"] = "raw_snapshot_manifest.json"
        record["raw_snapshot_manifest_sha256"] = sha256(output / "raw_snapshot_manifest.json")
        record["raw_snapshot_completed_steps"] = snapshot["completed_steps"]
        write_json(output / "manifest.json", record)
    # Create an initial four-episode snapshot before importing simulator
    # dependencies, so a hard kill during setup still leaves a complete raw
    # evidence envelope (with zero observed steps).
    checkpoint_raw_snapshot()
    try:
        # Use exactly the runtime initialization that just trained the fresh source.
        # No DOS-device aliases or the old run_pilot bootstrap chain are imported.
        from scripts import train  # noqa: F401
        import torch
        import src.tasks  # noqa: F401
        import onnxruntime as ort
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.tasks.registry import load_env_cfg
        from rsl_rl.models import MLPModel
        from tensordict import TensorDict
        from src.tasks.velocity.phasor.mujoco_io import install_mjlab_scene_xml_unicode_compat
        from scripts.g1_claim_confirmation_20261126.sources import _config_value, require_finite
        install_mjlab_scene_xml_unicode_compat()
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        random.seed(SEEDS[0]); np.random.seed(SEEDS[0]); torch.manual_seed(SEEDS[0]); torch.cuda.manual_seed_all(SEEDS[0])
        cfg = load_env_cfg("Unitree-G1-Flat", play=True)
        if (tuple(cfg.observations["actor"].terms) != ACTOR_TERMS or
                cfg.observations["actor"].terms["phase"].params != dict(period=.6, command_name="twist")):
            raise ValueError("quality registry actor differs from fresh-source clock layout")
        cfg.scene.num_envs = 4
        cfg.seed = SEEDS[0]
        cfg.episode_length_s = 20.1
        cfg.events["reset_base"].params["pose_range"]["yaw"] = (0., 0.)
        cfg.events.pop("push_robot", None)
        cfg.curriculum = {}
        for group in cfg.observations.values():
            group.history_length = 0
        cfg.observations["actor"].enable_corruption = False
        command_cfg = cfg.commands["twist"]
        command_cfg.heading_command = False
        command_cfg.ranges.heading = None
        command_cfg.rel_standing_envs = 0.
        command_cfg.resampling_time_range = (21., 21.)
        command_cfg.ranges.lin_vel_x = (.5, .5)
        command_cfg.ranges.lin_vel_y = (0., 0.)
        command_cfg.ranges.ang_vel_z = (0., 0.)
        write_json(output / "evaluation_config.json", _config_value(asdict(cfg)))
        record["evaluation_config_sha256"] = sha256(output / "evaluation_config.json")
        record["evaluation_overrides"] = ["4 validation worlds", "20.1s env timeout / 20s scored horizon",
            "zero initial yaw", "steady body-forward .5m/s", "no random push", "no observation corruption",
            "history_length=0 to recompute current command/clock instead of returning stale manager history"]
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        policy = ort.InferenceSession(str(files["policy"]), sess_options=options,
                                     providers=["CPUExecutionProvider"])
        if list(policy.get_inputs()[0].shape) != [1, 98] or list(policy.get_outputs()[0].shape) != [1, 29]:
            raise ValueError("fresh source ONNX requires actor98/action29")
        saved = torch.load(files["checkpoint"], map_location="cpu", weights_only=False)
        for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
            require_finite(saved[key], "quality final checkpoint " + key)
        if (saved["iter"] != trained["iterations"] - 1 or
                saved["actor_state_dict"]["mlp.0.weight"].shape[1] != 98 or
                saved["critic_state_dict"]["mlp.0.weight"].shape[1] != 113):
            raise ValueError("source final checkpoint identity or 98/113 architecture differs")
        agent = _read_json(files["ppo_config"])
        distribution = dict(agent["actor"]["distribution_cfg"])
        if distribution["class_name"] != "GaussianDistribution":
            raise ValueError("unexpected fresh-source actor distribution")
        distribution["class_name"] = "rsl_rl.modules.distribution:GaussianDistribution"
        probes = np.random.default_rng(20262680).normal(0, .2, (16, 98)).astype(np.float32)
        probe_obs = TensorDict({"actor": torch.from_numpy(probes)}, batch_size=[16])
        actor_model = MLPModel(probe_obs, {"actor": ["actor"]}, "actor", 29,
            hidden_dims=agent["actor"]["hidden_dims"], activation="elu", obs_normalization=True,
            distribution_cfg=distribution).eval().requires_grad_(False)
        actor_model.load_state_dict(saved["actor_state_dict"], strict=True)
        with torch.inference_mode():
            reference = actor_model(probe_obs, stochastic_output=False).numpy()
        exported = np.concatenate([policy.run(None, {policy.get_inputs()[0].name: probe[None]})[0]
                                   for probe in probes])
        np.testing.assert_allclose(exported, reference, rtol=1e-4, atol=1e-5)
        record["policy_checkpoint_parity"] = dict(status="PASS", probes=16, rtol=1e-4, atol=1e-5,
            max_abs_error=float(np.max(np.abs(exported - reference))),
            implementation="CPU float32 RSL actor with final checkpoint versus frozen ONNX")
        env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
        if abs(float(env.step_dt) - .02) > 1e-10:
            raise ValueError("quality simulation must run at 50 Hz")
        record["observation_dimension_verified"] = 98
        record["phase_period_verified"] = .6
        record["startup_physics_sha256"] = {name: hashlib.sha256(
            getattr(env.sim.model, name).detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name in ("body_mass", "body_ipos", "geom_friction")}
        for index, seed in enumerate(SEEDS):
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            env.reset(seed=seed, env_ids=torch.tensor([index], device=env.device))
        robot = env.scene["robot"]
        done = np.zeros(4, dtype=bool)
        for step in range(1000):
            env.command_manager.get_command("twist")[:] = torch.tensor([.5, 0., 0.], device=env.device)
            env.observation_manager._obs_buffer = None
            actor = env.observation_manager.compute()["actor"].detach().cpu().numpy().astype(np.float32)
            if actor.shape != (4, 98):
                raise ValueError("quality actor observation dimension changed")
            actions = np.zeros((4, 29), dtype=np.float32)
            finite = np.isfinite(actor).all()
            if finite:
                np.testing.assert_allclose(actor[:, 6:9], np.tile([.5, 0., 0.], (4, 1)), atol=1e-7)
                clock = (env.episode_length_buf * env.step_dt) % .6 / .6 * (2 * torch.pi)
                expected_phase = torch.stack((clock.sin(), clock.cos()), dim=1).detach().cpu().numpy()
                np.testing.assert_allclose(actor[~done, 9:11], expected_phase[~done], atol=2e-6)
                for index in np.flatnonzero(~done):
                    actions[index] = policy.run(None, {policy.get_inputs()[0].name: actor[index:index + 1]})[0][0]
            positions = robot.data.root_link_pos_w.detach().cpu().numpy()
            velocities = robot.data.root_link_lin_vel_b.detach().cpu().numpy()
            quaternions = robot.data.root_link_quat_w.detach().cpu().numpy()
            for index in np.flatnonzero(~done):
                row = rows[index]
                row["time"].append(step * .02)
                row["forward_velocity"].append(float(velocities[index, 0]))
                row["forward_position"].append(float(positions[index, 0]))
                row["observation"].append(actor[index].copy())
                row["actions"].append(actions[index].copy())
                row["root_position"].append(positions[index].copy())
                row["root_quaternion"].append(quaternions[index].copy())
            completed_steps = step + 1
            if not finite or not np.isfinite(actions).all():
                record["early_stop"] = "NONFINITE_OBSERVATION_OR_ACTION"
                checkpoint_raw_snapshot()
                break
            obs, rewards, terminated, timed_out, _ = env.step(torch.tensor(actions, device=env.device))
            reward_values = rewards.detach().cpu().numpy()
            for index in np.flatnonzero(~done):
                rows[index]["reward"].append(float(reward_values[index]))
            term = terminated.detach().cpu().numpy().astype(bool)
            timeout = timed_out.detach().cpu().numpy().astype(bool)
            for index in np.flatnonzero(term & ~done):
                rows[index]["fell"] = True
            done |= term
            if np.any(timeout & ~done):
                raise ValueError("unexpected environment timeout before the fixed horizon")
            if (not np.isfinite(reward_values).all() or
                    any(not bool(torch.isfinite(value).all()) for value in obs.values())):
                record["early_stop"] = "NONFINITE_ENVIRONMENT_OUTPUT"
                # All four are unusable on this global numerical failure. Preserve
                # the offending output in a separate numeric evidence file.
                np.savez_compressed(output / "nonfinite_environment_output.npz", reward=reward_values,
                                    **{f"observation_{k}": v.detach().cpu().numpy() for k, v in obs.items()})
                record["nonfinite_environment_output"] = dict(path="nonfinite_environment_output.npz",
                    sha256=sha256(output / "nonfinite_environment_output.npz"))
                for row in rows:
                    row["environment_finite"] = [False]
                checkpoint_raw_snapshot()
                break
            if completed_steps % SNAPSHOT_INTERVAL_STEPS == 0:
                checkpoint_raw_snapshot()
            if done.all():
                break
        checkpoint_raw_snapshot()
        raw_paths = []
        for row in rows:
            path = output / f"steady_{row['seed']}.npz"
            values = {key: np.asarray(value) for key, value in row.items() if key not in ("seed", "fell")}
            np.savez_compressed(path, **values, fell=np.asarray(row["fell"]))
            raw_paths.append(dict(seed=row["seed"], path=path.name, sha256=sha256(path)))
        gate = gate_episodes(rows)
        if record.get("early_stop") == "NONFINITE_ENVIRONMENT_OUTPUT":
            for episode in gate["episodes"]:
                episode["criteria"]["finite"] = False
                episode["status"] = "FAIL"
            gate["status"] = "FAIL"
        gate.update(protocol_sha256=protocol_sha256, training_manifest_sha256=manifest_sha256,
                    raw_files=raw_paths, source_code_sha256=sha256(__file__), helper_sha256=HELPER_SHA256)
        write_json(output / "quality_result.json", gate)
        # Recheck the source manifest and every bound runtime asset after the
        # rollout, immediately before accepting the quality result.
        verified_end, end_files = verify_training_inputs(manifest_path, manifest_sha256, protocol)
        if verified_end.get("protocol_sha256") != protocol_sha256:
            raise ValueError("source protocol changed before quality completion")
        record.update(status="COMPLETED", quality_status=gate["status"], episode_count=4,
                      raw_files=raw_paths, quality_result_sha256=sha256(output / "quality_result.json"))
        if sha256(__file__) != record["source_code_sha256"] or sha256(manifest_path) != manifest_sha256 or any(
                sha256(info["path"]) != info["sha256"] for info in record["input_artifacts"].values()):
            raise ValueError("quality input changed while the evaluation was running")
    except BaseException as error:
        record.update(status="FAILED", error=repr(error), traceback=traceback.format_exc())
        # Preserve all four partial raw episodes even when setup/runtime fails.
        try:
            checkpoint_raw_snapshot()
        except Exception as snapshot_error:
            record["raw_snapshot_error"] = repr(snapshot_error)
        partial_paths = []
        for row in rows:
            path = output / f"partial_steady_{row['seed']}.npz"
            np.savez_compressed(path, **{key: np.asarray(value) for key, value in row.items()
                                       if key not in ("seed", "fell")}, fell=np.asarray(row["fell"]))
            partial_paths.append(dict(seed=row["seed"], path=path.name, sha256=sha256(path),
                                      status="FAILED", observed_steps=len(row["time"])))
        record["partial_raw_files"] = partial_paths
        failure_gate = dict(status="FAIL", scope="SOURCE_USABILITY_PILOT", source_eligible=False,
            proves_convergence=False, runtime_failure=repr(error), protocol_sha256=protocol_sha256,
            training_manifest_sha256=manifest_sha256, raw_files=partial_paths,
            episodes=[dict(seed=row["seed"], status="FAIL", observed_steps=len(row["time"]),
                           reason="RUNTIME_FAILURE", criteria={"runtime_completed": False}) for row in rows])
        write_json(output / "quality_result.json", failure_gate)
        record["quality_result_sha256"] = sha256(output / "quality_result.json")
        raise
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as error:
                record["environment_close_error"] = repr(error)
        record["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "manifest.json", record)
    return gate


def wait_source_state(read_record, *, max_wait_seconds, clock=time.monotonic, sleep=time.sleep, on_wait=None):
    """Small stdlib-only state machine; no model or simulator imports while waiting."""
    deadline = clock() + max_wait_seconds
    while True:
        record = read_record()
        if record is not None:
            status = record.get("status")
            if status == "COMPLETED":
                return "RUN_QUALITY", record
            if status != "RUNNING":
                return "SKIPPED_SOURCE_NOT_COMPLETED", record
        remaining = deadline - clock()
        if remaining <= 0:
            return "SKIPPED_SOURCE_WAIT_DEADLINE", record
        if on_wait:
            on_wait(record, remaining)
        sleep(min(15., remaining))


def wait_then_quality(manifest_path, protocol_path, protocol_sha256, output, queue_output):
    protocol = load_protocol(protocol_path, protocol_sha256)
    manifest_path, output, queue_output = map(lambda p: Path(p).resolve(),
                                             (manifest_path, output, queue_output))
    if output.exists():
        raise FileExistsError("quality output already exists; preserve earlier attempt")
    reserve_output(queue_output)
    now = datetime.now(timezone.utc)
    cap = int(protocol["first_source"]["wall_cap_seconds"]) + 120
    if not 120 < cap <= 14520:
        raise ValueError("source wait cap must be bounded by the locked four-hour source job")
    state = dict(schema="g1.claim.source_quality_wait.v1", status="WAITING_FOR_SOURCE", pid=os.getpid(),
                 started_at=now.isoformat(), deadline=(now + timedelta(seconds=cap)).isoformat(),
                 max_wait_seconds=cap, poll_seconds=15, training_manifest=str(manifest_path),
                 protocol=str(Path(protocol_path).resolve()), protocol_sha256=protocol_sha256,
                 quality_output=str(output), child_log=str(queue_output / "quality.log"),
                 source_code_sha256=sha256(__file__), source_eligible=False)
    write_json(queue_output / "status.json", state)
    def read_source():
        try:
            return _read_json(manifest_path)
        except (FileNotFoundError, json.JSONDecodeError):
            return None
    def update_wait(record, remaining):
        state.update(last_source_status=record.get("status") if record else "NOT_YET_PRESENT",
                     remaining_wait_seconds=remaining, checked_at=datetime.now(timezone.utc).isoformat())
        write_json(queue_output / "status.json", state)
    action, trained = wait_source_state(read_source, max_wait_seconds=cap, on_wait=update_wait)
    if action != "RUN_QUALITY":
        state.update(status=action, source_status=trained.get("status") if trained else None,
                     ended_at=datetime.now(timezone.utc).isoformat())
        write_json(queue_output / "status.json", state)
        return 2
    # Freeze only after the writer has completed. This separate record never
    # changes the source job or training manifest.
    digest = sha256(manifest_path)
    try:
        if sha256(__file__) != state["source_code_sha256"]:
            raise ValueError("quality wrapper code changed while waiting for the source")
        trained, files = verify_training_inputs(manifest_path, digest, protocol)
        frozen = dict(training_manifest_sha256=digest, protocol_sha256=protocol_sha256,
                      frozen_at=datetime.now(timezone.utc).isoformat(),
                      artifacts={name: dict(path=str(path), sha256=sha256(path)) for name, path in files.items()})
        write_json(queue_output / "frozen_inputs.json", frozen)
        command = [sys.executable, "-u", "-m", "scripts.g1_claim_confirmation_20261126.source_quality",
                   "--training-manifest", str(manifest_path), "--training-manifest-sha256", digest,
                   "--protocol", str(Path(protocol_path).resolve()), "--protocol-sha256", protocol_sha256,
                   "--policy-sha256", frozen["artifacts"]["policy"]["sha256"],
                   "--output", str(output)]
        state.update(status="RUNNING_QUALITY", argv=command, frozen_inputs_sha256=sha256(queue_output / "frozen_inputs.json"))
        write_json(queue_output / "status.json", state)
        environment = dict(os.environ, PYTHONHASHSEED=str(SEEDS[0]), PYTHONIOENCODING="utf-8",
                           WANDB_MODE="disabled", WANDB_DISABLED="true", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        with (queue_output / "quality.log").open("x", encoding="utf-8") as stream:
            process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            state["child_pid"] = process.pid
            write_json(queue_output / "status.json", state)
            try:
                code = process.wait(timeout=600)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                code = 124
                mark_quality_timeout(output, queue_output, child_exit_code=code)
        quality_manifest = output / "manifest.json"
        if code and quality_manifest.exists():
            report = _read_json(quality_manifest)
            if report.get("status") == "RUNNING":
                report.update(status="FAILED", failure_reason="QUALITY_CHILD_EXIT_NONZERO", child_exit_code=code,
                              source_eligible=False, ended_at=datetime.now(timezone.utc).isoformat())
                write_json(quality_manifest, report)
        state.update(status="COMPLETED" if code == 0 else "QUALITY_FAILED", child_exit_code=code,
                     ended_at=datetime.now(timezone.utc).isoformat())
        write_json(queue_output / "status.json", state)
        return code
    except BaseException as error:
        state.update(status="FAILED", error=repr(error), traceback=traceback.format_exc(),
                     ended_at=datetime.now(timezone.utc).isoformat())
        write_json(queue_output / "status.json", state)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--training-manifest-sha256")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--policy-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wait-for-source", action="store_true")
    parser.add_argument("--queue-output", type=Path)
    args = parser.parse_args()
    if args.wait_for_source:
        if not args.queue_output or args.training_manifest_sha256:
            parser.error("wait mode requires --queue-output and freezes manifest hash only after completion")
        raise SystemExit(wait_then_quality(args.training_manifest, args.protocol, args.protocol_sha256,
                                            args.output, args.queue_output))
    if not args.training_manifest_sha256:
        parser.error("quality execution requires --training-manifest-sha256")
    result = run_quality(args.training_manifest, args.training_manifest_sha256,
                         args.protocol, args.protocol_sha256, args.output, args.policy_sha256)
    print(json.dumps(result, ensure_ascii=False))
    raise SystemExit(0 if result["status"] == "PASS" else 2)


if __name__ == "__main__":
    main()
