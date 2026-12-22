"""Eight locked development episodes for a completed independent source.

The public run stage dispatches exactly one bounded child. Import, protocol
and source-file verification are stdlib-only; simulator construction occurs
only in the explicit worker. A scientific quality failure is a completed
evaluation with quality_status=FAIL, never a cohort-eligibility claim.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
SEEDS = tuple(range(20262721, 20262729))
ACTOR_TERMS = ("base_ang_vel", "projected_gravity", "command", "phase", "joint_pos", "joint_vel", "actions")
SNAPSHOT_INTERVAL = 25
WALL_CAP_SECONDS = 600
REQUIRED_RAW = ("time", "forward_velocity", "forward_position", "observation", "actions", "terminated", "timed_out")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_protocol(path, expected_sha256):
    from scripts.g1_claim_confirmation_20261126.source_cohort_v2 import load_protocol as source_protocol
    value = source_protocol(path, expected_sha256)
    if value.get("schema") != "g1.claim.independent_source_cohort.v2":
        raise ValueError("quality requires the locked source-wrapper protocol")
    return value


def score_episode(row):
    """Numerical qualification from effective pre-action telemetry and native flags."""
    import numpy as np
    arrays = {key: np.asarray(row[key]) for key in REQUIRED_RAW}
    n = len(arrays["time"])
    if (not 0 <= n <= 1000 or arrays["time"].shape != (n,)
            or arrays["forward_velocity"].shape != (n,) or arrays["forward_position"].shape != (n,)
            or arrays["observation"].shape != (n, 98) or arrays["actions"].shape != (n, 29)
            or arrays["terminated"].shape != (n,) or arrays["timed_out"].shape != (n,)):
        raise ValueError("invalid source-quality raw telemetry shapes")
    if not np.allclose(arrays["time"], np.arange(n)*.02, atol=1e-10, rtol=0):
        raise ValueError("source quality must use the locked 50 Hz time grid")
    if arrays["terminated"].dtype != bool or arrays["timed_out"].dtype != bool:
        raise ValueError("native terminal and timeout flags must be bool")
    if arrays["terminated"][:-1].any():
        raise ValueError("terminal episode was concatenated or resurrected")
    if arrays["timed_out"].any():
        raise ValueError("unexpected timeout before the scored horizon")
    fell = np.asarray(row["fell"])
    if fell.shape != () or fell.dtype != bool or bool(fell) != bool(arrays["terminated"].any()):
        raise ValueError("fell must equal the native terminal flag")
    if n < 1000 and not bool(fell):
        raise ValueError("incomplete quality episode without native terminal event")
    finite = n > 0 and all(np.isfinite(value).all() for value in arrays.values())
    for key, value in row.items():
        if key not in ("seed", "fell") and isinstance(value, (list, tuple, np.ndarray)):
            finite = finite and bool(np.isfinite(np.asarray(value)).all())
    padded = np.zeros(1000)
    padded[:n] = arrays["forward_velocity"]
    mae = float(np.abs(padded-.5).mean()) if finite else None
    displacement = float(arrays["forward_position"][-1]-arrays["forward_position"][0]) if finite else None
    criteria = dict(finite=bool(finite), no_fall=not bool(fell),
        survival_at_least_19_98s=n*.02 >= 19.98-1e-12,
        displacement_at_least_6m=displacement is not None and displacement >= 6.,
        fixed_horizon_mae_at_most_0_25=mae is not None and mae <= .25)
    return dict(seed=int(row["seed"]), status="PASS" if all(criteria.values()) else "FAIL",
        observed_steps=n, horizon_steps=1000, survival_seconds=n*.02, fell=bool(fell),
        forward_displacement_m=displacement, fixed_horizon_forward_mae_mps=mae, criteria=criteria)


def gate_episodes(rows):
    if len(rows) != 8 or [row["seed"] for row in rows] != list(SEEDS):
        raise ValueError("exactly the eight ordered development seeds are required")
    episodes = [score_episode(row) for row in rows]
    passed = sum(row["status"] == "PASS" for row in episodes)
    return dict(status="PASS" if passed == 8 else "FAIL", scope="SOURCE_USABILITY_DEVELOPMENT_V2",
        episode_count=8, passed_episodes=passed, episodes=episodes, source_eligible=False,
        proves_convergence=False, interpretation="Eight development episodes qualify one completed source; cohort eligibility is separate.")


def raw_arrays(row):
    import numpy as np
    values = {key: np.asarray(value) for key, value in row.items() if key not in ("seed", "fell")}
    for key in ("terminated", "timed_out"):
        values[key] = np.asarray(row.get(key, []), dtype=bool)
    if not len(values.get("time", [])):
        values["observation"] = np.empty((0, 98), dtype=np.float32)
        values["actions"] = np.empty((0, 29), dtype=np.float32)
    values["fell"] = np.asarray(row["fell"], dtype=bool)
    return values


def save_raw(path, row):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **raw_arrays(row))
    temporary.replace(path)


def persist_raw_snapshot(output, rows, *, completed_steps):
    output = Path(output)
    # A snapshot manifest may still be the last durable record after a hard
    # kill. Never overwrite any array it references while building a new one.
    generation = output/"raw_snapshots"/f"step_{completed_steps:06d}_{uuid.uuid4().hex}"
    generation.mkdir(parents=True,exist_ok=False)
    entries = []
    for row in rows:
        path = generation/f"steady_{row['seed']}.npz"
        save_raw(path, row)
        entries.append(dict(seed=int(row["seed"]), path=str(path.relative_to(output)),
            sha256=sha256(path), observed_steps=len(row["time"])))
    snapshot = dict(schema="g1.claim.source_quality_snapshot.v2", status="PARTIAL",
        completed_steps=completed_steps, generation=str(generation.relative_to(output)),
        episodes=entries, captured_at=now())
    write_json(output/"raw_snapshot_manifest.json", snapshot)
    return snapshot


def mark_timeout(output, *, child_exit_code=124):
    output = Path(output)
    path = output/"manifest.json"
    record = read_json(path) if path.exists() else {}
    record.update(status="FAILED", quality_status="FAIL", failure_reason="QUALITY_WALL_TIME_LIMIT",
        child_exit_code=child_exit_code, source_eligible=False, ended_at=now())
    snapshot = output/"raw_snapshot_manifest.json"
    if snapshot.exists():
        value = read_json(snapshot)
        record.update(raw_snapshot_manifest=snapshot.name, raw_snapshot_manifest_sha256=sha256(snapshot),
            raw_snapshot_completed_steps=value["completed_steps"])
    write_json(path, record)
    return record


def child_outcome(exit_code, manifest):
    if (exit_code != 0 or manifest.get("status") != "COMPLETED"
            or manifest.get("episode_count") != 8 or manifest.get("quality_status") not in ("PASS", "FAIL")):
        raise RuntimeError("quality child did not complete the fixed evaluation")
    return "PASS" if manifest["quality_status"] == "PASS" else "QUALITY_GATE_FAILED"


def verify_training_inputs(manifest_path, expected_sha256, protocol_path, protocol_sha256, *, asset_root=ROOT):
    """Verify immutable files before framework imports; native tensors follow in worker."""
    protocol = load_protocol(protocol_path, protocol_sha256)
    manifest_path = Path(manifest_path).resolve()
    if sha256(manifest_path) != expected_sha256:
        raise ValueError("source training manifest hash changed")
    trained = read_json(manifest_path)
    seeds = protocol["source_cohort"]["source_seeds"]
    seed = trained.get("seed")
    if seed not in seeds or trained.get("source_id") != f"source_{seeds.index(seed)+1:02d}":
        raise ValueError("source identity is outside the locked eight-source cohort")
    if (trained.get("schema") != "g1.claim.independent_source_run.v3"
            or trained.get("status") != "COMPLETED" or trained.get("initialization") != "fresh_random"
            or trained.get("ancestor_sha256") != [] or trained.get("engineering_only", False)
            or trained.get("benchmark", False)):
        raise ValueError("quality requires a completed fresh independent source")
    expected = dict(iterations=9901, num_envs=4096, steps=24, transitions=973307904,
        completed_updates=9901, collected_transitions=973307904)
    if any(trained.get(key) != value for key, value in expected.items()):
        raise ValueError("quality requires the exact completed source budget")
    if (trained.get("protocol_sha256") != protocol_sha256
            or Path(trained.get("protocol_path", "")).resolve() != Path(protocol_path).resolve()
            or trained.get("overall_protocol_sha256") != protocol["overall_protocol_sha256"]
            or Path(trained.get("overall_protocol_path", "")).resolve() != Path(protocol["overall_protocol_path"]).resolve()):
        raise ValueError("source training protocol identity differs")
    for group in ("runtime_asset_sha256", "code_sha256"):
        if not isinstance(trained.get(group), dict) or not trained[group]:
            raise ValueError("source runtime/code asset lineage missing")
        for relative, digest in trained[group].items():
            path = Path(relative)
            if not path.is_absolute():
                path = Path(asset_root)/path
            if not path.is_file() or sha256(path) != digest:
                raise ValueError("source runtime/code asset changed: "+relative)
    keys = dict(checkpoint=("final_checkpoint", "final_checkpoint_sha256"),
        policy=("policy", "policy_sha256"), ppo_config=("final_agent_config", "final_agent_config_sha256"),
        task_config=("final_environment_config", "final_environment_config_sha256"))
    files = {}
    for label, (path_key, hash_key) in keys.items():
        path = Path(trained[path_key]).resolve()
        if not path.is_file() or sha256(path) != trained.get(hash_key):
            raise ValueError("source "+label+" artifact hash changed")
        files[label] = path
    if files["checkpoint"].name != "model_9900.pt":
        raise ValueError("quality only accepts the final-budget checkpoint")
    task, agent = read_json(files["task_config"]), read_json(files["ppo_config"])
    if task["scene"]["num_envs"] != 4096:
        raise ValueError("source training environment count differs")
    for group in ("actor", "critic"):
        terms = task["observations"][group]["terms"]
        phase = terms["phase"]
        if (list(terms).index("phase") != 3 or (group == "actor" and tuple(terms) != ACTOR_TERMS)
                or not phase["func"].endswith(".phase")
                or phase["params"] != dict(period=.6, command_name="twist")):
            raise ValueError("source actor/critic clock layout differs")
    if (agent["actor"]["hidden_dims"] != [512, 256, 128]
            or agent["actor"]["activation"] != "elu"
            or not agent["actor"]["obs_normalization"] or not agent["critic"]["obs_normalization"]):
        raise ValueError("source actor/critic architecture differs")
    return trained, files


def wait_child(process, output):
    try:
        return process.wait(timeout=WALL_CAP_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
        mark_timeout(output, child_exit_code=124)
        return 124


def empty_rows():
    fields = (*REQUIRED_RAW, "root_position", "root_quaternion", "body_velocity", "joint_position", "foot_contact", "reward")
    return [dict(seed=seed, fell=False, **{key: [] for key in fields}) for seed in SEEDS]


def _job_recipe(manifest_path, manifest_sha, protocol_path, protocol_sha, output, trained, files, device):
    return dict(schema="g1.claim.source_usability_job.v2", status="LOCKED",
        source_id=trained["source_id"], seed=trained["seed"],
        training_manifest=str(Path(manifest_path).resolve()), training_manifest_sha256=manifest_sha,
        protocol_path=str(Path(protocol_path).resolve()), protocol_sha256=protocol_sha,
        overall_protocol_path=trained["overall_protocol_path"], overall_protocol_sha256=trained["overall_protocol_sha256"],
        output=str(Path(output).resolve()), device=device, eval_seeds=list(SEEDS), worlds_per_batch=4,
        horizon_steps=1000, control_dt=.02, wall_cap_seconds=600, snapshot_interval_steps=25,
        code_sha256={"scripts/g1_claim_confirmation_20261126/source_quality_v2.py": sha256(__file__)},
        input_artifacts={name: dict(path=str(path), sha256=sha256(path)) for name, path in files.items()})


def prepare_job(manifest_path, manifest_sha, protocol_path, protocol_sha, output, *, device="cuda:0", asset_root=ROOT):
    trained, files = verify_training_inputs(manifest_path, manifest_sha, protocol_path, protocol_sha, asset_root=asset_root)
    if device not in ("cuda:0", "cpu"):
        raise ValueError("unsupported quality device")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    job = _job_recipe(manifest_path, manifest_sha, protocol_path, protocol_sha, output, trained, files, device)
    write_json(output/"job.json", job)
    record = dict(schema="g1.claim.source_usability_run.v2", status="RESERVED", quality_status="NOT_RUN",
        source_id=trained["source_id"], seed=trained["seed"], source_eligible=False,
        protocol=str(Path(protocol_path).resolve()), protocol_sha256=protocol_sha,
        overall_protocol_path=trained["overall_protocol_path"], overall_protocol_sha256=trained["overall_protocol_sha256"],
        training_manifest=str(Path(manifest_path).resolve()), training_manifest_sha256=manifest_sha,
        training_runtime_asset_sha256=trained["runtime_asset_sha256"], input_artifacts=job["input_artifacts"],
        checkpoint_sha256=trained["final_checkpoint_sha256"], job_sha256=sha256(output/"job.json"),
        source_code_sha256=sha256(__file__), started_at=now(), episode_count=0,
        observed_world_steps=0, simulator_world_steps=0, control_iterations=0)
    snapshot = persist_raw_snapshot(output, empty_rows(), completed_steps=0)
    record.update(raw_snapshot_manifest="raw_snapshot_manifest.json",
        raw_snapshot_manifest_sha256=sha256(output/"raw_snapshot_manifest.json"), raw_snapshot_completed_steps=0)
    write_json(output/"manifest.json", record)
    return job


def load_job(path, expected_sha256):
    path = Path(path).resolve()
    if sha256(path) != expected_sha256:
        raise ValueError("quality job hash changed")
    job = read_json(path)
    if job.get("schema") != "g1.claim.source_usability_job.v2" or job.get("status") != "LOCKED":
        raise ValueError("quality job is not locked")
    trained, files = verify_training_inputs(job["training_manifest"], job["training_manifest_sha256"],
        job["protocol_path"], job["protocol_sha256"])
    expected = _job_recipe(job["training_manifest"],job["training_manifest_sha256"],job["protocol_path"],
        job["protocol_sha256"],job["output"],trained,files,job["device"])
    if job != expected or path.parent != Path(job["output"]).resolve():
        raise ValueError("quality job differs from its locked scope/code/inputs")
    return job, trained, files


def _native_policy(trained, files):
    """CPU native-checkpoint verification and torch/ONNX inference parity."""
    import numpy as np
    import torch
    import onnxruntime as ort
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict
    from scripts.g1_claim_confirmation_20261126.source_cohort_v2 import verify_checkpoint
    boundary = verify_checkpoint(files["checkpoint"], trained["final_checkpoint_sha256"], trained, expected_completed=9901)
    saved = torch.load(files["checkpoint"], map_location="cpu", weights_only=False)
    agent = read_json(files["ppo_config"])
    distribution = dict(agent["actor"]["distribution_cfg"])
    if distribution["class_name"] != "GaussianDistribution":
        raise ValueError("source actor distribution differs")
    distribution["class_name"] = "rsl_rl.modules.distribution:GaussianDistribution"
    probes = np.random.default_rng(20262981).normal(0., .2, (16,98)).astype(np.float32)
    observations = TensorDict({"actor":torch.from_numpy(probes)},batch_size=[16])
    actor = MLPModel(observations,{"actor":["actor"]},"actor",29, hidden_dims=agent["actor"]["hidden_dims"],
        activation="elu",obs_normalization=True,distribution_cfg=distribution).eval().requires_grad_(False)
    actor.load_state_dict(saved["actor_state_dict"],strict=True)
    with torch.inference_mode():
        reference = actor(observations,stochastic_output=False).numpy()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    policy = ort.InferenceSession(str(files["policy"]),sess_options=options,providers=["CPUExecutionProvider"])
    if list(policy.get_inputs()[0].shape) != [1,98] or list(policy.get_outputs()[0].shape) != [1,29]:
        raise ValueError("source ONNX requires actor98/action29")
    exported = np.concatenate([policy.run(None,{policy.get_inputs()[0].name:row[None]})[0] for row in probes])
    np.testing.assert_allclose(exported,reference,rtol=1e-4,atol=1e-5)
    receipt = dict(status="PASS", probes=16, rtol=1e-4,atol=1e-5,
        maximum_absolute_error=float(np.abs(exported-reference).max()),
        checkpoint_actor_sha256=boundary["actor_sha256"],checkpoint_completed_updates=boundary["completed_updates"])
    return policy, receipt


def _evaluation_config():
    from mjlab.tasks.registry import load_env_cfg
    cfg = load_env_cfg("Unitree-G1-Flat",play=True)
    if tuple(cfg.observations["actor"].terms) != ACTOR_TERMS:
        raise ValueError("quality registry actor layout changed")
    for group in ("actor","critic"):
        phase = cfg.observations[group].terms["phase"]
        if phase.params != dict(period=.6,command_name="twist"):
            raise ValueError("quality registry phase is not clock0.6")
    cfg.scene.num_envs,cfg.seed,cfg.episode_length_s = 4,SEEDS[0],20.1
    cfg.events["reset_base"].params["pose_range"]["yaw"] = (0.,0.)
    cfg.events.pop("push_robot",None)
    cfg.curriculum = {}
    for group in cfg.observations.values():
        group.history_length = 0
    cfg.observations["actor"].enable_corruption = False
    command = cfg.commands["twist"]
    command.heading_command,command.ranges.heading,command.rel_standing_envs = False,None,0.
    command.resampling_time_range = (21.,21.)
    command.ranges.lin_vel_x,command.ranges.lin_vel_y,command.ranges.ang_vel_z = (.5,.5),(0.,0.),(0.,0.)
    return cfg


def run_worker(job_path, job_sha256):
    job,trained,files = load_job(job_path,job_sha256)
    output = Path(job["output"])
    record = read_json(output/"manifest.json")
    if record.get("status") != "RESERVED" or record.get("job_sha256") != job_sha256:
        raise ValueError("quality worker output is not an unused reserved job")
    record.update(status="RUNNING",worker_pid=os.getpid(),worker_started_at=now())
    write_json(output/"manifest.json",record)
    rows = empty_rows()
    env = None
    started = time.monotonic()
    def snapshot():
        value = persist_raw_snapshot(output,rows,completed_steps=record["control_iterations"])
        record.update(raw_snapshot_manifest="raw_snapshot_manifest.json",
            raw_snapshot_manifest_sha256=sha256(output/"raw_snapshot_manifest.json"),
            raw_snapshot_completed_steps=value["completed_steps"])
        write_json(output/"manifest.json",record)
    try:
        from scripts import train  # noqa: F401
        import src.tasks  # noqa: F401
        import numpy as np
        import torch
        from mjlab.envs import ManagerBasedRlEnv
        from src.tasks.velocity.phasor.mujoco_io import install_mjlab_scene_xml_unicode_compat
        from scripts.g1_claim_confirmation_20261126.sources import _config_value
        install_mjlab_scene_xml_unicode_compat()
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        policy,record["policy_checkpoint_parity"] = _native_policy(trained,files)
        for batch in range(2):
            batch_rows = rows[batch*4:(batch+1)*4]
            random.seed(SEEDS[0]);np.random.seed(SEEDS[0]);torch.manual_seed(SEEDS[0])
            if torch.cuda.is_available():torch.cuda.manual_seed_all(SEEDS[0])
            cfg = _evaluation_config()
            path = output/f"evaluation_config_batch{batch+1}.json"
            write_json(path,_config_value(asdict(cfg)))
            env = ManagerBasedRlEnv(cfg=cfg,device=job["device"])
            if abs(float(env.step_dt)-.02)>1e-10:
                raise ValueError("quality simulation is not 50 Hz")
            physics = {name:getattr(env.sim.model,name).detach().cpu().numpy().copy()
                for name in ("body_mass","body_ipos","body_inertia","geom_friction","dof_damping","dof_armature")}
            physics_path = output/f"startup_physics_batch{batch+1}.npz"
            np.savez_compressed(physics_path,**physics)
            record.setdefault("batches",[]).append(dict(batch=batch+1,seeds=[r["seed"] for r in batch_rows],
                evaluation_config=dict(path=path.name,sha256=sha256(path)),
                startup_physics=dict(path=physics_path.name,sha256=sha256(physics_path))))
            for index,row in enumerate(batch_rows):
                seed = row["seed"]
                random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
                if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
                env.reset(seed=seed,env_ids=torch.tensor([index],device=env.device))
            robot,contacts = env.scene["robot"],env.scene["feet_ground_contact"]
            done = np.zeros(4,bool)
            for step in range(1000):
                if time.monotonic()-started>WALL_CAP_SECONDS-5:
                    raise TimeoutError("quality worker reached its 600 second wall cap")
                env.command_manager.get_command("twist")[:] = torch.tensor([.5,0.,0.],device=env.device)
                env.observation_manager._obs_buffer = None
                actor = env.observation_manager.compute()["actor"].detach().cpu().numpy().astype(np.float32)
                if actor.shape != (4,98) or not np.isfinite(actor).all():
                    path = output/"invalid_actor_observation.npz"
                    np.savez_compressed(path,actor=actor,batch=batch,step=step)
                    record["invalid_actor_observation"] = dict(path=path.name,sha256=sha256(path))
                    raise ValueError("invalid/nonfinite quality actor observation")
                np.testing.assert_allclose(actor[:,6:9],np.tile([.5,0.,0.],(4,1)),atol=1e-7)
                clock = (env.episode_length_buf*env.step_dt)% .6/.6*(2*torch.pi)
                phase = torch.stack((clock.sin(),clock.cos()),dim=1).detach().cpu().numpy()
                np.testing.assert_allclose(actor[~done,9:11],phase[~done],atol=2e-6)
                actions = np.zeros((4,29),np.float32)
                active = np.flatnonzero(~done)
                for index in active:
                    actions[index] = policy.run(None,{policy.get_inputs()[0].name:actor[index:index+1]})[0][0]
                if not np.isfinite(actions).all():
                    path = output/"nonfinite_actions.npz"
                    np.savez_compressed(path,actor=actor,actions=actions,batch=batch,step=step)
                    record["nonfinite_actions"] = dict(path=path.name,sha256=sha256(path))
                    raise ValueError("nonfinite quality action")
                values = {key:value.detach().cpu().numpy().copy() for key,value in (
                    ("root_position",robot.data.root_link_pos_w),("root_quaternion",robot.data.root_link_quat_w),
                    ("body_velocity",robot.data.root_link_lin_vel_b),("joint_position",robot.data.joint_pos),
                    ("foot_contact",contacts.data.current_contact_time>0))}
                for index in active:
                    row = batch_rows[index]
                    row["time"].append(step*.02)
                    row["forward_velocity"].append(float(values["body_velocity"][index,0]))
                    row["forward_position"].append(float(values["root_position"][index,0]))
                    row["observation"].append(actor[index].copy());row["actions"].append(actions[index].copy())
                    for key,value in values.items():row[key].append(value[index].copy())
                observations,rewards,terminated,timed_out,_ = env.step(torch.as_tensor(actions,device=env.device))
                terminal,timeout = terminated.detach().cpu().numpy().astype(bool),timed_out.detach().cpu().numpy().astype(bool)
                reward = rewards.detach().cpu().numpy()
                for index in active:
                    row = batch_rows[index]
                    row["terminated"].append(bool(terminal[index]));row["timed_out"].append(bool(timeout[index]))
                    row["reward"].append(float(reward[index]));row["fell"] |= bool(terminal[index])
                record["simulator_world_steps"] += 4
                record["observed_world_steps"] += len(active)
                record["control_iterations"] += 1
                if np.any(timeout[active]):raise ValueError("unexpected timeout before quality horizon")
                done |= terminal
                if not np.isfinite(reward).all() or any(not bool(torch.isfinite(v).all()) for v in observations.values()):
                    path = output/"nonfinite_output.npz"
                    np.savez_compressed(path,rewards=reward,**{f"observation_{k}":v.detach().cpu().numpy() for k,v in observations.items()})
                    record["nonfinite_environment_output"] = dict(path=path.name,sha256=sha256(path))
                    raise ValueError("nonfinite quality environment output")
                if record["control_iterations"]%SNAPSHOT_INTERVAL==0:snapshot()
                if done.all():break
            snapshot()
            env.close();env=None
        raw_files = []
        for row in rows:
            path = output/f"steady_{row['seed']}.npz";save_raw(path,row)
            raw_files.append(dict(seed=row["seed"],path=path.name,sha256=sha256(path)))
        gate = gate_episodes(rows)
        gate.update(source_id=trained["source_id"],seed=trained["seed"],protocol_sha256=job["protocol_sha256"],
            overall_protocol_sha256=job["overall_protocol_sha256"],checkpoint_sha256=trained["final_checkpoint_sha256"],
            training_manifest_sha256=job["training_manifest_sha256"],raw_files=raw_files,
            source_code_sha256=sha256(__file__))
        write_json(output/"quality_result.json",gate)
        load_job(job_path,job_sha256)  # detect input/code drift before accepting results
        record.update(status="COMPLETED",quality_status=gate["status"],episode_count=8,raw_files=raw_files,
            passed_episodes=gate["passed_episodes"],quality_result_sha256=sha256(output/"quality_result.json"),
            observation_dimension_verified=98,clock_period_verified=.6,ended_at=now())
        return gate
    except BaseException as error:
        record.update(status="FAILED",quality_status="FAIL",ended_at=now(),error=repr(error),traceback=traceback.format_exc())
        try:snapshot()
        except Exception as snapshot_error:record["snapshot_error"] = repr(snapshot_error)
        failure = dict(status="FAIL",source_id=trained["source_id"],seed=trained["seed"],source_eligible=False,
            runtime_failure=repr(error),protocol_sha256=job["protocol_sha256"],overall_protocol_sha256=job["overall_protocol_sha256"],
            checkpoint_sha256=trained["final_checkpoint_sha256"],training_manifest_sha256=job["training_manifest_sha256"],
            episodes=[dict(seed=row["seed"],status="FAIL",observed_steps=len(row["time"]),reason="RUNTIME_FAILURE") for row in rows])
        write_json(output/"quality_result.json",failure)
        record["quality_result_sha256"] = sha256(output/"quality_result.json")
        raise
    finally:
        if env is not None:
            try:env.close()
            except Exception as close_error:record["environment_close_error"] = repr(close_error)
        record["elapsed_seconds"] = time.monotonic()-started
        record.setdefault("ended_at",now())
        write_json(output/"manifest.json",record)


def validate_completed_result(output,job):
    """Supervisor independently checks all saved raw episodes before advancing."""
    import numpy as np
    output = Path(output).resolve()
    outer = read_json(output/"manifest.json")
    child_outcome(0,outer)
    result_path = output/"quality_result.json"
    if sha256(result_path) != outer.get("quality_result_sha256"):
        raise ValueError("quality result hash differs from completed manifest")
    result = read_json(result_path)
    identity = {key:job[key] for key in ("source_id","seed","protocol_sha256","overall_protocol_sha256","training_manifest_sha256")}
    identity["checkpoint_sha256"] = job["input_artifacts"]["checkpoint"]["sha256"]
    for document in (outer,result):
        if any(document.get(key)!=value for key,value in identity.items()):
            raise ValueError("completed quality source/protocol identity differs")
    entries = result.get("raw_files",[])
    if entries != outer.get("raw_files") or [row.get("seed") for row in entries] != list(SEEDS):
        raise ValueError("completed quality raw seeds or bindings differ")
    rows = []
    for entry in entries:
        path = (output/entry["path"]).resolve()
        if not path.is_relative_to(output) or not path.is_file() or sha256(path)!=entry["sha256"]:
            raise ValueError("quality raw file path/hash changed")
        with np.load(path,allow_pickle=False) as raw:
            rows.append(dict(seed=entry["seed"],**{key:raw[key] for key in raw.files}))
    checked = gate_episodes(rows)
    if (result.get("status") != checked["status"] or outer.get("quality_status") != checked["status"]
            or result.get("episodes") != checked["episodes"] or result.get("passed_episodes") != checked["passed_episodes"]):
        raise ValueError("saved quality labels/metrics disagree with the recomputed raw gate")
    return result


def run_quality(manifest_path,manifest_sha,protocol_path,protocol_sha,output,*,device="cuda:0"):
    job = prepare_job(manifest_path,manifest_sha,protocol_path,protocol_sha,output,device=device)
    output = Path(job["output"])
    job_path = output/"job.json"
    command = [sys.executable,"-u","-m","scripts.g1_claim_confirmation_20261126.source_quality_v2",
        "--stage","_worker","--job",str(job_path),"--job-sha256",sha256(job_path)]
    environment = dict(os.environ,PYTHONHASHSEED=str(SEEDS[0]),PYTHONIOENCODING="utf-8",
        WANDB_MODE="disabled",WANDB_DISABLED="true",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    queue = dict(schema="g1.claim.source_quality_queue.v2",status="RUNNING",source_id=job["source_id"],
        argv=command,job_sha256=sha256(job_path),started_at=now(),attempts=1,automatic_retry=False)
    write_json(output/"queue_status.json",queue)
    try:
        with (output/"quality.log").open("x",encoding="utf-8") as stream:
            process = subprocess.Popen(command,cwd=ROOT,env=environment,stdout=stream,stderr=subprocess.STDOUT)
            queue["child_pid"] = process.pid;write_json(output/"queue_status.json",queue)
            code = wait_child(process,output)
        outer = read_json(output/"manifest.json")
        queue.update(child_exit_code=code,status=child_outcome(code,outer),ended_at=now())
        return validate_completed_result(output,job)
    except BaseException as error:
        queue.update(status="FAILED",error=repr(error),ended_at=now())
        outer = read_json(output/"manifest.json")
        if outer.get("status") != "FAILED":
            outer.update(status="FAILED",quality_status="FAIL",failure_reason="QUALITY_SUBPROCESS_FAILURE",
                error=repr(error),ended_at=now())
            write_json(output/"manifest.json",outer)
        raise
    finally:
        write_json(output/"queue_status.json",queue)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("run","_worker"),default="run")
    parser.add_argument("--training-manifest",type=Path)
    parser.add_argument("--training-manifest-sha256")
    parser.add_argument("--protocol",type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",choices=("cuda:0","cpu"),default="cuda:0")
    parser.add_argument("--job",type=Path)
    parser.add_argument("--job-sha256")
    args = parser.parse_args()
    if args.stage=="_worker":
        if args.job is None or args.job_sha256 is None:parser.error("worker requires explicit locked job and hash")
        result = run_worker(args.job,args.job_sha256)
    else:
        if any(value is None for value in (args.training_manifest,args.training_manifest_sha256,args.protocol,args.protocol_sha256,args.output)):
            parser.error("run requires training manifest/hash, protocol/hash and unused output")
        result = run_quality(args.training_manifest,args.training_manifest_sha256,args.protocol,args.protocol_sha256,args.output,device=args.device)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
