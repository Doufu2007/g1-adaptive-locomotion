"""Eight independent fresh sources with bounded PPO update-boundary segments.

The job/protocol checks are stdlib-only. Torch and mjlab are imported only by
the explicitly dispatched segment worker. Each segment rebuilds the flat env,
then restores the complete PPO/RNG checkpoint before its first update.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "results/g1_claim_confirmation_20261126/source_cohort_v2_protocol.json"
DEFAULT_JOB_ROOT = ROOT / "results/g1_claim_confirmation_20261126/source_cohort_v2_jobs"
SOURCE_OUTPUT_ROOT = ROOT / "results/g1_claim_confirmation_20261126/independent_sources_v2"
SOURCE_SEEDS = tuple(range(20262711, 20262719))
QUALITY_SEEDS = tuple(range(20262721, 20262729))
UPDATES = 9901
NUM_ENVS = 4096
STEPS = 24
TRANSITIONS = 973_307_904
SEGMENT_UPDATES = 1500
WALL_CAP_SECONDS = 14_400
CHECKPOINT_INTERVAL = 50
TRAINER_SHA256 = "5350aaea23e9408455c3d2955dce5f89b4948bc782753efa6b49af3e09536713"
PARENT_PROTOCOL_HASHES = {
    "results/g1_claim_confirmation_20261126/protocol.json": "56963596eb4fb050e345ecdda9eaf119bec12cdce8f6597e0b453f0d8a67e975",
    "results/g1_claim_confirmation_20261126/source_pilot_protocol.json": "9d78d67d6233a46ebcd10039c1c79f90b6477e8c3622f5f6f6e8d7db46d8207f",
    "results/g1_claim_confirmation_20261126/source_gate_development_protocol.json": "fef8cba20fc1404b07799a666ba82ed1a7352379559bafdd6b7a4b0ae4027349",
}
RUNTIME_ASSETS = (
    "scripts/train.py", "src/runtime_compat.py", "src/tasks/velocity/config/g1/rl_cfg.py",
    "src/tasks/velocity/config/g1/env_cfgs.py", "src/tasks/velocity/velocity_env_cfg.py",
    "src/tasks/velocity/rl/runner.py", "src/tasks/velocity/mdp/observations.py",
    "src/tasks/velocity/mdp/rewards.py", "src/tasks/velocity/phasor/mujoco_io.py",
)
TRAINER_ASSETS = (
    "scripts/g1_claim_confirmation_20261126/sources.py",
    *RUNTIME_ASSETS,
)
CODE_ASSETS = ("scripts/g1_claim_confirmation_20261126/source_cohort_v2.py", *TRAINER_ASSETS)
RESTORE_FIELDS = (
    "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "learning_rate",
    "completed_updates", "collected_transitions", "common_step_counter",
    "root_initial_actor_sha256", "root_initial_critic_sha256", "actor_sha256",
    "critic_sha256", "optimizer_sha256", "ppo_config_sha256", "task_design_sha256",
)


def protocol_template():
    return {
        "schema": "g1.claim.independent_source_cohort.v2",
        "status": "LOCKED_BEFORE_SOURCE_TRAINING",
        "scope": "FIXED_EIGHT_SOURCE_9901_UPDATE_COHORT_WITH_ENVIRONMENT_RESTARTS",
        **{key: value for key, value in PARENT_PROTOCOL_HASHES.items()},
        "cohort": {
            "source_seeds": list(SOURCE_SEEDS), "task": "Unitree-G1-Flat",
            "initialization": "fresh_random", "ancestor_sha256": [],
            "iterations": UPDATES, "num_envs": NUM_ENVS, "steps": STEPS,
            "transitions_per_source": TRANSITIONS, "segment_updates": SEGMENT_UPDATES,
            "wall_cap_seconds": WALL_CAP_SECONDS, "checkpoint_interval": CHECKPOINT_INTERVAL,
        },
        "continuation": {
            "restore": ["actor", "critic", "normalizers", "optimizer", *RESTORE_FIELDS],
            "rng_restore_order": "after_new_environment_and_runner_init_and_checkpoint_load_before_learn",
            "environment_state": "REINITIALIZED_AT_EACH_SEGMENT",
            "uninterrupted_equivalence": False,
            "claim_boundary": "same source identity and PPO update lineage; simulator latent state is reset at segment boundaries",
        },
        "usability_validation": {
            "eval_seeds": list(QUALITY_SEEDS), "worlds_per_batch": 4,
            "terrain": "flat", "scenario": "steady", "command_mps": [0.5, 0.0, 0.0],
            "clock_period_seconds": 0.6, "control_hz": 50, "horizon_seconds": 20,
            "episode_gate": {
                "finite_raw_and_action": True, "fell": False,
                "min_survival_seconds": 19.98, "min_forward_displacement_m": 6.0,
                "max_fixed_horizon_forward_mae_mps": 0.25,
            },
            "all_eight_must_pass_per_source": True,
            "all_sources_share_same_development_seeds": True,
            "final_test_maps": "separate locked rough maps; no development episode is a test episode",
        },
        "budget_basis": {
            "source01_updates": 501, "source01_train_seconds": 3443.0934471999935,
            "projected_hours_per_source": 18.9011, "projected_hours_eight_sources": 151.209,
            "projection_is_guarantee": False,
            "historical_transitions_per_source": TRANSITIONS,
            "estimate_note": "Linear projection from source01's measured aggregate training time; segment restarts and runtime variation may increase wall time.",
        },
        "failure_action": "BLOCKED_NO_REPLACEMENTS; any revised cohort, budget, or usability rule requires a new locked protocol",
    }


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_protocol(path, expected_sha256):
    path = Path(path).resolve()
    if sha256(path) != expected_sha256:
        raise ValueError("cohort protocol hash changed")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") == "g1.claim.independent_source_cohort.v2":
        overall_path = Path(record["overall_protocol_path"])
        overall = load_protocol(overall_path, record["overall_protocol_sha256"])
        if record.get("source_cohort") != overall["source_cohort"]:
            raise ValueError("source cohort differs from the locked overall protocol")
    elif record.get("schema") != "g1.claim.original_claim_confirmation.v2":
        raise ValueError("unsupported cohort protocol schema")
    if record.get("status") != "LOCKED_BEFORE_SOURCE_TRAINING":
        raise ValueError("source protocol is not locked before training")
    spec = record.get("source_cohort", {})
    expected_budget = dict(source_seeds=list(SOURCE_SEEDS), initialization="fresh_random", ancestor_sha256=[],
        task="Unitree-G1-Flat", flat_source_clock_period_seconds=.6, iterations=UPDATES,
        num_envs=NUM_ENVS, rollout_steps_per_env=STEPS, transitions_per_source=TRANSITIONS,
        total_transitions=TRANSITIONS * len(SOURCE_SEEDS))
    if any(spec.get(key) != value for key, value in expected_budget.items()):
        raise ValueError("locked cohort budget or source seeds changed")
    segmentation = spec.get("segmentation", {})
    if (segmentation.get("updates_per_segment") != [1500] * 6 + [901] or
            segmentation.get("wall_cap_seconds_per_segment") != WALL_CAP_SECONDS or
            segmentation.get("checkpoint_interval_updates") != CHECKPOINT_INTERVAL or
            segmentation.get("environment_state") != "reinitialized_at_segment_boundary" or
            segmentation.get("bitwise_uninterrupted_equivalence_claimed") is not False):
        raise ValueError("locked segment budget or continuation semantics changed")
    expected_restore = ["actor", "critic", "normalizers", "optimizer", "python_rng", "numpy_rng",
                        "torch_cpu_rng", "torch_cuda_rng", "learning_rate", "completed_updates", "common_step_counter"]
    if segmentation.get("resume_state") != expected_restore:
        raise ValueError("locked complete PPO/RNG resume state changed")
    gate = spec.get("quality_gate", {})
    expected_gate = dict(eval_seeds=list(QUALITY_SEEDS), terrain="flat", scenario="steady",
        command_mps=[.5, 0., 0.], clock_period_seconds=.6, control_hz=50, horizon_seconds=20,
        episode_gate=dict(finite_raw_and_action=True, fell=False, minimum_survival_seconds=19.98,
            minimum_forward_displacement_m=6., maximum_forward_velocity_mae_mps=.25),
        all_eight_episodes_must_pass_per_source=True, all_eight_sources_must_pass=True)
    if any(gate.get(key) != value for key, value in expected_gate.items()):
        raise ValueError("locked usability validation changed")
    return record


def freeze_source_protocol(overall_path, overall_sha256, output):
    overall = load_protocol(overall_path, overall_sha256)
    output = Path(output)
    if output.exists():
        raise FileExistsError("preserve existing source protocol")
    source = dict(schema="g1.claim.independent_source_cohort.v2", status="LOCKED_BEFORE_SOURCE_TRAINING",
        overall_protocol_path=str(Path(overall_path).resolve()), overall_protocol_sha256=overall_sha256,
        source_cohort=deepcopy(overall["source_cohort"]),
        resume_interpretation="PPO state and RNG continuity at update boundaries; simulator latent state is reinitialized.",
        resource_estimate=dict(projected_gpu_hours_per_source=18.9011, projected_gpu_hours_eight_sources=151.209,
            source="501-update measured aggregate training time", guarantee=False),
        gate_risk="Eight of eight development episodes must pass for every one of eight sources. A failed source blocks paired adaptation; no seed replacement or threshold change.")
    write_json(output, source)
    return source


def segment_plan(*, updates=UPDATES, num_envs=NUM_ENVS, steps=STEPS,
                 segment_updates=SEGMENT_UPDATES, wall_cap_seconds=WALL_CAP_SECONDS):
    result = []
    start = 0
    while start < updates:
        end = min(start + segment_updates, updates)
        result.append(dict(segment_index=len(result), segment_id=f"segment_{len(result) + 1:02d}",
                           start_update=start, end_update=end, updates=end - start,
                           transitions=(end - start) * num_envs * steps,
                           wall_cap_seconds=wall_cap_seconds, checkpoint_interval=CHECKPOINT_INTERVAL))
        start = end
    return result


def _current_code_hashes():
    if sha256(ROOT / "scripts/g1_claim_confirmation_20261126/sources.py") != TRAINER_SHA256:
        raise ValueError("the audited immutable fresh-source trainer changed")
    return {relative: sha256(ROOT / relative) for relative in CODE_ASSETS}


def build_jobs(output_root, protocol_path, protocol_sha256):
    protocol = load_protocol(protocol_path, protocol_sha256)
    code_sha256 = _current_code_hashes()
    output_root = Path(output_root).resolve()
    plans = segment_plan()
    jobs = []
    overall_path = protocol.get("overall_protocol_path", str(Path(protocol_path).resolve()))
    overall_sha = protocol.get("overall_protocol_sha256", protocol_sha256)
    for index, seed in enumerate(protocol["source_cohort"]["source_seeds"], start=1):
        source_id = f"source_{index:02d}"
        output = output_root / f"{source_id}_seed{seed}"
        jobs.append(dict(
            schema="g1.claim.independent_source_job.v2", source_id=source_id, seed=seed,
            task="Unitree-G1-Flat", initialization="fresh_random", ancestor_sha256=[],
            iterations=UPDATES, num_envs=NUM_ENVS, steps=STEPS, transitions=TRANSITIONS,
            segment_updates=SEGMENT_UPDATES, segments=deepcopy(plans), segments_count=len(plans),
            wall_cap_seconds=WALL_CAP_SECONDS, checkpoint_interval=CHECKPOINT_INTERVAL,
            environment_seed_rule="source_seed + 100000 + segment_index*100 + attempt_index",
            output_root=str(output_root), output=str(output), source_manifest=str(output / "source_manifest.json"),
            protocol_path=str(Path(protocol_path).resolve()), protocol_sha256=protocol_sha256,
            overall_protocol_path=overall_path, overall_protocol_sha256=overall_sha,
            code_sha256=dict(code_sha256), runtime_code_sha256=dict(code_sha256),
            budget_status="LOCKED", resume_mode="STRICT_CHECKPOINT_AT_UPDATE_BOUNDARY",
            environment_state="REINITIALIZED_AT_EACH_SEGMENT", benchmark=False, source_eligible=False))
    return jobs


def write_job_set(job_root, protocol_path, protocol_sha256):
    root = Path(job_root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    plans = build_jobs(root / "sources", protocol_path, protocol_sha256)
    entries = []
    for plan in plans:
        path = root / (plan["source_id"] + f"_seed{plan['seed']}.json")
        write_json(path, plan)
        entries.append(dict(source_id=plan["source_id"], seed=plan["seed"], path=str(path),
                            sha256=sha256(path), output=plan["output"]))
    index = dict(schema="g1.claim.independent_source_job_set.v2", status="LOCKED",
                 protocol_path=str(Path(protocol_path).resolve()), protocol_sha256=protocol_sha256,
                 source_count=len(entries), job_count=len(entries), jobs=entries,
                 code_sha256=plans[0]["code_sha256"], source_eligible=False)
    write_json(root / "job_set_manifest.json", index)
    return index


def build_engineering_job(output, protocol_path, protocol_sha256):
    job = build_jobs(Path(output).resolve().parent, protocol_path, protocol_sha256)[0]
    job.update(schema="g1.claim.source_resume_engineering_job.v1", source_id="engineering_resume", seed=20262991,
        iterations=4, num_envs=64, transitions=6144, segment_updates=2, segments_count=2,
        segments=segment_plan(updates=4,num_envs=64,segment_updates=2,wall_cap_seconds=600),
        wall_cap_seconds=600, checkpoint_interval=1, output=str(Path(output).resolve()),
        source_manifest=str(Path(output).resolve()/"source_manifest.json"), engineering_only=True,
        interpretation="two fresh PPO updates followed by two resumed updates in a second process; never a cohort source")
    for segment in job["segments"]:
        segment["checkpoint_interval"] = 1
    return job


def load_execution_job(path, expected_sha256):
    path=Path(path).resolve()
    if sha256(path)!=expected_sha256:
        raise ValueError("source job hash changed")
    candidate=_read(path)
    if candidate.get("engineering_only") is not True:
        return load_job(path,expected_sha256)
    expected=build_engineering_job(candidate["output"],candidate["protocol_path"],candidate["protocol_sha256"])
    if candidate!=expected:
        raise ValueError("engineering resume job differs from its bounded fixed contract")
    return dict(candidate,job_path=str(path),job_sha256=expected_sha256)


def load_job(path, expected_sha256):
    path = Path(path).resolve()
    if sha256(path) != expected_sha256:
        raise ValueError("source job hash changed")
    job = json.loads(path.read_text(encoding="utf-8"))
    protocol = load_protocol(job["protocol_path"], job["protocol_sha256"])
    seeds = protocol["source_cohort"]["source_seeds"]
    for relative, expected_hash in job.get("code_sha256", {}).items():
        if sha256(ROOT / relative) != expected_hash:
            raise ValueError("source code hash changed: " + relative)
    expected = build_jobs(job["output_root"], job["protocol_path"], job["protocol_sha256"])
    matches = [candidate for candidate in expected if candidate["source_id"] == job.get("source_id")]
    if len(matches) != 1 or job != matches[0]:
        if any(job.get(key) != matches[0].get(key) for key in ("iterations", "num_envs", "steps", "transitions",
                "segment_updates", "segments", "wall_cap_seconds", "checkpoint_interval")) if matches else False:
            raise ValueError("source job budget or segment plan changed")
        if job.get("seed") not in seeds or job.get("initialization") != "fresh_random" or job.get("ancestor_sha256"):
            raise ValueError("source job seed or initialization is invalid")
        raise ValueError("source job differs from the locked code/protocol identity")
    expected_output = Path(job["output_root"]).resolve() / f"{job['source_id']}_seed{job['seed']}"
    if Path(job["output"]).resolve() != expected_output:
        raise ValueError("source output escaped its locked output root")
    if job.get("benchmark") is not False or job.get("source_eligible") is not False:
        raise ValueError("job cannot be benchmarked or source-eligible by construction")
    return dict(job, job_path=str(path), job_sha256=expected_sha256)


def verify_resume_state(state, job, segment_index):
    if not 0 <= segment_index < len(job["segments"]):
        raise ValueError("resume segment index is outside the locked plan")
    expected_updates = job["segments"][segment_index]["start_update"]
    completed = state.get("completed_updates", -1)
    if not expected_updates <= completed < job["segments"][segment_index]["end_update"] or completed == 0:
        raise ValueError("resume checkpoint update boundary differs")
    expected_transitions = completed * job["num_envs"] * job["steps"]
    expected_frames = completed * job["steps"]
    if state.get("source_id") != job["source_id"] or state.get("seed") != job["seed"]:
        raise ValueError("resume checkpoint belongs to another source")
    if state.get("protocol_sha256") != job["protocol_sha256"]:
        raise ValueError("resume checkpoint protocol differs")
    if state.get("collected_transitions") != expected_transitions:
        raise ValueError("resume checkpoint transition count differs")
    if state.get("common_step_counter") != expected_frames:
        raise ValueError("resume checkpoint global environment step differs")
    for field in RESTORE_FIELDS:
        value = state.get(field)
        if value is None or (isinstance(value, str) and not value) or (isinstance(value, (list, tuple)) and not value):
            raise ValueError("resume checkpoint missing state: " + field)
    for field in ("root_initial_actor_sha256", "root_initial_critic_sha256", "actor_sha256",
                  "critic_sha256", "optimizer_sha256", "ppo_config_sha256", "task_design_sha256"):
        value = state[field]
        if not isinstance(value, str) or len(value) != 64:
            raise ValueError("invalid resume state hash: " + field)
    return True


def cohort_outcome(source_manifests, quality_results):
    expected_ids = [f"source_{index:02d}" for index in range(1, len(SOURCE_SEEDS) + 1)]
    blockers = []
    if len(source_manifests) != len(expected_ids) or len(quality_results) != len(expected_ids):
        blockers.append("fixed_source_count_incomplete")
    source_by_id = {record.get("source_id"): record for record in source_manifests}
    quality_by_id = {record.get("source_id"): record for record in quality_results}
    for index, source_id in enumerate(expected_ids):
        source = source_by_id.get(source_id)
        quality = quality_by_id.get(source_id)
        if not source or source.get("seed") != SOURCE_SEEDS[index] or source.get("status") != "COMPLETED":
            blockers.append(source_id + ":source_incomplete")
            continue
        if (source.get("completed_updates") != UPDATES or source.get("collected_transitions") != TRANSITIONS or
                source.get("initialization") != "fresh_random" or source.get("ancestor_sha256")):
            blockers.append(source_id + ":source_budget_or_lineage_mismatch")
        if not quality or quality.get("status") != "PASS" or quality.get("source_id") != source_id:
            blockers.append(source_id + ":usability_gate_failed")
            continue
        episodes = quality.get("episodes", [])
        if [row.get("seed") for row in episodes] != list(QUALITY_SEEDS) or len(episodes) != 8:
            blockers.append(source_id + ":validation_seed_set_mismatch")
            continue
        if any(row.get("status") != "PASS" for row in episodes):
            blockers.append(source_id + ":one_or_more_validation_episodes_failed")
    ready = not blockers
    return dict(status="ALL_EIGHT_SOURCE_USABILITY_GATES_PASS" if ready else "BLOCKED_NO_REPLACEMENTS",
                fixed_source_count=8, confirmatory_ready=False, eligible_for_paired_training=ready,
                replacement_sources=[], blockers=blockers,
                interpretation="Source usability eligibility only; this does not establish the PHASOR treatment claim.")


def environment_seed_for(source_seed, segment_index, attempt_index=0):
    return int(source_seed + 100000 + segment_index * 100 + attempt_index)


def _canonical_hash(value):
    import torch
    digest = hashlib.sha256()
    def feed(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor\0" + str(tensor.dtype).encode() + repr(tuple(tensor.shape)).encode())
            digest.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=lambda v: repr(v)):
                digest.update(repr(key).encode() + b"\0")
                feed(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item: feed(child)
        else:
            digest.update(repr(item).encode() + b"\0")
    feed(value)
    return digest.hexdigest()


def _module_hash(module):
    return _canonical_hash(module.state_dict())


def _restore_rng(state, random_module, np, torch):
    random_module.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    torch.set_rng_state(state["torch_rng"].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_rng"]])


def validate_attempt_budget(record,job,segment,exit_code):
    completed=record.get("completed_updates",-1)
    start=record.get("start_update",-1)
    graceful=(exit_code==124 and record.get("status")=="PARTIAL"and record.get("reason")=="WALL_CAP")
    if exit_code!=0 and not graceful:
        raise ValueError("source child exited abnormally; do not retry hard kills or technical failures")
    if record.get("status")=="COMPLETED":
        if exit_code!=0 or completed!=segment["end_update"]:
            raise ValueError("completed segment does not match the frozen update boundary")
    elif not graceful:
        raise ValueError("only a normal completed segment or a graceful update-boundary partial may continue")
    if not segment["start_update"]<=start<completed<=segment["end_update"]:
        raise ValueError("source segment progress lies outside its planned interval")
    if record.get("durable_completed_updates")!=completed:
        raise ValueError("source segment progress is not completely durable")
    unit=job["num_envs"]*job["steps"]
    if record.get("collected_transitions")!=completed*unit or record.get("attempt_collected_transitions")!=(completed-start)*unit:
        raise ValueError("source segment actual transitions differ from the update budget")
    return True


def verify_checkpoint(path,expected_sha256,job,*,expected_completed):
    """CPU validation of a real native PPO checkpoint, including state hashes."""
    if sha256(path)!=expected_sha256:
        raise ValueError("source checkpoint hash changed")
    import torch
    from scripts.g1_claim_confirmation_20261126.sources import require_finite
    try:
        saved=torch.load(path,map_location="cpu",weights_only=False)
        for key in ("actor_state_dict","critic_state_dict","optimizer_state_dict","iter","infos"):
            if key not in saved:raise ValueError("source checkpoint lacks native RSL fields")
        state=saved["infos"]["source_cohort_state"]
        for key in ("source_id","seed","protocol_sha256","overall_protocol_sha256","job_sha256"):
            if state.get(key)!=job.get(key):raise ValueError("checkpoint source/protocol/job identity differs: "+key)
        if saved["iter"]!=expected_completed-1 or state.get("completed_updates")!=expected_completed:
            raise ValueError("checkpoint last iteration or completed-update count differs")
        if (state.get("collected_transitions")!=expected_completed*job["num_envs"]*job["steps"]or
                state.get("common_step_counter")!=expected_completed*job["steps"]or
                saved["infos"]["env_state"]["common_step_counter"]!=expected_completed*job["steps"]):
            raise ValueError("checkpoint global counters differ from actual completed PPO budget")
        for label,dim in (("actor",98),("critic",113)):
            values=saved[label+"_state_dict"]
            required=("obs_normalizer._mean","obs_normalizer._var","obs_normalizer._std","obs_normalizer.count","mlp.0.weight")
            if not all(key in values for key in required)or tuple(values["mlp.0.weight"].shape)!=(512,dim):
                raise ValueError("checkpoint actor/critic normalizer or architecture differs")
            widths=[dim,512,256,128,29 if label=="actor"else 1]
            for index,(input_width,output_width)in enumerate(zip(widths[:-1],widths[1:])):
                if (tuple(values[f"mlp.{index*2}.weight"].shape)!=(output_width,input_width)or
                        tuple(values[f"mlp.{index*2}.bias"].shape)!=(output_width,)):
                    raise ValueError("checkpoint full actor/critic MLP architecture differs")
            for key in ("_mean","_var","_std"):
                if tuple(values["obs_normalizer."+key].shape)!=(1,dim):
                    raise ValueError("checkpoint normalizer shape differs")
            require_finite(values,"source checkpoint "+label)
            if _canonical_hash(values)!=state.get(label+"_sha256"):
                raise ValueError("checkpoint "+label+" tensor hash differs from boundary state")
        optimizer=saved["optimizer_state_dict"]
        if not optimizer.get("state")or not optimizer.get("param_groups"):
            raise ValueError("trained checkpoint lacks nonempty Adam state")
        require_finite(optimizer,"source checkpoint optimizer")
        if _canonical_hash(optimizer)!=state.get("optimizer_sha256"):
            raise ValueError("checkpoint optimizer state hash differs")
        for field in RESTORE_FIELDS:
            if field not in state:raise ValueError("checkpoint lacks complete boundary state: "+field)
        require_finite(state["learning_rate"],"source checkpoint learning rate")
        return state
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("invalid native source checkpoint: "+repr(error))from error


def run_segment(job, segment_index, device="cuda:0", *, resume_checkpoint=None, resume_sha256=None,
                attempt_index=0):
    """Execute one bounded update segment. Heavy dependencies load only here."""
    # Validate immutable job/protocol/code before any framework initialization.
    job = load_execution_job(job["job_path"], job["job_sha256"])
    num_envs, steps = job["num_envs"], job["steps"]
    checkpoint_interval, wall_cap = job["checkpoint_interval"], job["wall_cap_seconds"]
    segment = job["segments"][segment_index]
    attempt_dir = Path(job["output"]) / "segments" / segment["segment_id"] / f"attempt_{attempt_index + 1:02d}"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    env = runner = None
    start = time.perf_counter()
    completed = segment["start_update"]
    attempt_transitions = 0
    last_losses = {}
    record = dict(schema="g1.claim.source_segment.v2", status="RUNNING", source_id=job["source_id"],
        seed=job["seed"], segment_index=segment_index, attempt_index=attempt_index,
        job_path=job["job_path"], job_sha256=job["job_sha256"], protocol_sha256=job["protocol_sha256"],
        overall_protocol_sha256=job["overall_protocol_sha256"], start_update=completed,
        target_end_update=segment["end_update"], completed_updates=completed,
        collected_transitions=completed * num_envs * steps, attempt_collected_transitions=0,
        code_sha256=job["code_sha256"], runtime_asset_sha256=job["code_sha256"],
        resume_checkpoint=str(resume_checkpoint) if resume_checkpoint else None,
        resume_checkpoint_sha256=resume_sha256, environment_state="REINITIALIZED_AT_SEGMENT_BOUNDARY",
        environment_seed=environment_seed_for(job["seed"], segment_index, attempt_index),
        engineering_only=job.get("engineering_only",False),source_eligible=False,
        started_at=datetime.now(timezone.utc).isoformat(), argv=sys.argv)
    write_json(attempt_dir / "manifest.json", record)
    try:
        if shutil.disk_usage(attempt_dir).free < 10 * 1024**3:
            raise RuntimeError("disk below 10 GiB training floor")
        from scripts import train  # noqa: F401
        import src.tasks  # noqa: F401
        import numpy as np
        import torch
        from dataclasses import asdict
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
        from src.tasks.velocity.phasor.mujoco_io import install_mjlab_scene_xml_unicode_compat
        from scripts.g1_claim_confirmation_20261126.sources import _config_value, require_finite, check_training_finite
        install_mjlab_scene_xml_unicode_compat()
        env_seed = record["environment_seed"]
        random.seed(env_seed); np.random.seed(env_seed); torch.manual_seed(env_seed); torch.cuda.manual_seed_all(env_seed)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        cfg = load_env_cfg("Unitree-G1-Flat")
        cfg.scene.num_envs, cfg.seed = num_envs, env_seed
        phase = cfg.observations["actor"].terms["phase"]
        if phase.params != {"period": .6, "command_name": "twist"}:
            raise ValueError("source registry clock differs from the locked 0.6s source clock")
        agent = load_rl_cfg("Unitree-G1-Flat")
        agent.seed, agent.max_iterations = job["seed"], job["iterations"]
        agent.logger, agent.upload_model, agent.resume = "tensorboard", False, False
        agent.save_interval = checkpoint_interval
        if agent.num_steps_per_env != steps:
            raise ValueError("source PPO rollout differs from the locked budget")
        task_config = _config_value(asdict(cfg))
        task_design = deepcopy(task_config); task_design.pop("seed", None)
        ppo_config = _config_value(asdict(agent))
        ppo_digest = hashlib.sha256(json.dumps(ppo_config, sort_keys=True).encode()).hexdigest()
        design_digest = hashlib.sha256(json.dumps(task_design, sort_keys=True).encode()).hexdigest()
        write_json(attempt_dir / "agent_config.json", ppo_config)
        write_json(attempt_dir / "environment_config.json", task_config)
        record.update(ppo_config_sha256=ppo_digest, task_design_sha256=design_digest,
            ppo_config_file_sha256=sha256(attempt_dir / "agent_config.json"),
            task_config_file_sha256=sha256(attempt_dir / "environment_config.json"))
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device), clip_actions=agent.clip_actions)
        original_step = env.step
        def checked_step(actions):
            nonlocal attempt_transitions
            require_finite(actions, "source actions")
            result = original_step(actions)
            attempt_transitions += num_envs
            require_finite(result[0], "source observations")
            require_finite(result[1], "source rewards")
            return result
        env.step = checked_step
        torch.manual_seed(job["seed"] + 1000); torch.cuda.manual_seed_all(job["seed"] + 1000)
        cls = load_runner_cls("Unitree-G1-Flat") or MjlabOnPolicyRunner
        runner = cls(env, asdict(agent), str(attempt_dir), device=device)
        obs = env.get_observations()
        require_finite(obs, "source initial observations")
        if list(obs["actor"].shape) != [num_envs, 98] or list(obs["critic"].shape) != [num_envs, 113]:
            raise ValueError("source observation architecture differs from actor98/critic113")
        if resume_checkpoint is None:
            if segment_index != 0 or attempt_index != 0 or runner.alg.optimizer.state:
                raise ValueError("only the first segment starts a fresh independent source")
            root_actor = _module_hash(runner.alg.actor)
            root_critic = _module_hash(runner.alg.critic)
            initial = dict(actor=runner.alg.actor.state_dict(), critic=runner.alg.critic.state_dict(),
                           optimizer=runner.alg.optimizer.state_dict(), python_rng=random.getstate(),
                           numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state_all())
            torch.save(initial, attempt_dir / "initial_state.pt")
            record.update(initial_state=str(attempt_dir / "initial_state.pt"),
                          initial_state_sha256=sha256(attempt_dir / "initial_state.pt"))
            env.unwrapped.common_step_counter = 0
        else:
            checkpoint = Path(resume_checkpoint)
            if not resume_sha256 or sha256(checkpoint) != resume_sha256:
                raise ValueError("resume checkpoint hash changed")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state = saved["infos"]["source_cohort_state"]
            verify_resume_state(state, job, segment_index)
            if saved["iter"] + 1 != state["completed_updates"]:
                raise ValueError("checkpoint iter does not match completed-update metadata")
            if state["ppo_config_sha256"] != ppo_digest or state["task_design_sha256"] != design_digest:
                raise ValueError("source task or PPO configuration changed at resume")
            for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
                require_finite(saved[key], "resume " + key)
            runner.load(str(checkpoint), strict=True, map_location=device)
            completed = state["completed_updates"]
            # RSL save uses the last zero-based iteration; learn must start at
            # the next unexecuted update, hence completed rather than saved iter.
            runner.current_learning_iteration = completed
            runner.alg.learning_rate = float(state["learning_rate"])
            env.unwrapped.common_step_counter = state["common_step_counter"]
            for label, actual in (("actor", _module_hash(runner.alg.actor)),
                                  ("critic", _module_hash(runner.alg.critic)),
                                  ("optimizer", _canonical_hash(runner.alg.optimizer.state_dict()))):
                if actual != state[label + "_sha256"]:
                    raise ValueError("restored " + label + " state differs from the checkpoint")
            root_actor, root_critic = state["root_initial_actor_sha256"], state["root_initial_critic_sha256"]
            _restore_rng(state, random, np, torch)
            restored_rng=dict(python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                              torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
            expected_rng={key:state[key]for key in restored_rng}
            if _canonical_hash(restored_rng)!=_canonical_hash(expected_rng):
                raise ValueError("restored RNG states differ from checkpoint")
            record.update(restored_state_verified=True,restored_rng_verified=True,
                          restored_checkpoint_iter=int(saved["iter"]),restored_completed_updates=completed)
        start_completed = completed
        record.update(start_update=completed, completed_updates=completed,
            initial_actor_sha256=root_actor, initial_critic_sha256=root_critic,
            collected_transitions=completed * num_envs * steps,
            initial_rng_state_sha256=_canonical_hash(dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())))
        check_training_finite({}, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
        last_checkpoint = None
        original_save = runner.save
        def checked_save(path, infos=None):
            nonlocal last_checkpoint
            if completed % checkpoint_interval and completed != segment["end_update"] and record.get("status") != "PARTIAL":
                return
            if last_checkpoint == str(path) and Path(path).is_file():
                return
            check_training_finite(last_losses, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
            current_rng = dict(python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            state = dict(source_id=job["source_id"], seed=job["seed"], protocol_sha256=job["protocol_sha256"],
                overall_protocol_sha256=job["overall_protocol_sha256"], job_sha256=job["job_sha256"],
                completed_updates=completed, collected_transitions=completed * num_envs * steps,
                common_step_counter=completed * steps, learning_rate=float(runner.alg.learning_rate),
                root_initial_actor_sha256=root_actor, root_initial_critic_sha256=root_critic,
                actor_sha256=_module_hash(runner.alg.actor), critic_sha256=_module_hash(runner.alg.critic),
                optimizer_sha256=_canonical_hash(runner.alg.optimizer.state_dict()),
                ppo_config_sha256=ppo_digest, task_design_sha256=design_digest, **current_rng)
            if env.unwrapped.common_step_counter != state["common_step_counter"]:
                raise ValueError("source global step counter differs from completed PPO updates")
            target = Path(path)
            temp = target.with_suffix(target.suffix + ".tmp")
            original_save(str(temp), dict(infos or {}, source_cohort_state=state))
            temp.replace(target)
            _restore_rng(state, random, np, torch)
            last_checkpoint = str(target)
            record.update(latest_checkpoint=str(target), latest_checkpoint_sha256=sha256(target),
                durable_completed_updates=completed, latest_actor_sha256=state["actor_sha256"],
                latest_critic_sha256=state["critic_sha256"], latest_optimizer_sha256=state["optimizer_sha256"],
                completed_updates=completed, collected_transitions=completed * num_envs * steps,
                attempt_collected_transitions=attempt_transitions,
                latest_policy=str(attempt_dir / "policy.onnx"),
                latest_policy_sha256=sha256(attempt_dir / "policy.onnx"))
            write_json(attempt_dir / "manifest.json", record)
        runner.save = checked_save
        original_update = runner.alg.update
        per_update_seconds = []
        previous_end = time.perf_counter()
        def checked_update(*args, **kwargs):
            nonlocal completed, last_losses, previous_end
            losses = original_update(*args, **kwargs)
            completed += 1
            last_losses = losses
            check_training_finite(losses, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            finished = time.perf_counter()
            per_update_seconds.append(finished - previous_end); previous_end = finished
            if attempt_transitions != (completed - start_completed) * num_envs * steps:
                raise ValueError("actual transitions differ from completed source updates")
            record.update(completed_updates=completed, collected_transitions=completed * num_envs * steps,
                attempt_collected_transitions=attempt_transitions, per_update_wall_seconds=per_update_seconds,
                elapsed_seconds=time.perf_counter() - start)
            write_json(attempt_dir / "manifest.json", record)
            if completed % checkpoint_interval == 0:
                runner.current_learning_iteration = completed - 1
                runner.save(str(attempt_dir / f"model_{completed - 1}.pt"))
            if shutil.disk_usage(attempt_dir).free < 10 * 1024**3:
                raise RuntimeError("disk below 10 GiB training floor")
            if time.perf_counter() - start >= wall_cap - 60 and completed < segment["end_update"]:
                raise _GracefulSegmentLimit("source segment reached its wall-clock guard")
            return losses
        runner.alg.update = checked_update
        runner.learn(num_learning_iterations=segment["end_update"] - completed, init_at_random_ep_len=True)
        if completed != segment["end_update"] or not last_checkpoint:
            raise ValueError("segment did not complete its planned updates/checkpoint")
        check_training_finite(last_losses, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
        record.update(status="COMPLETED", completed_updates=completed, final_checkpoint=last_checkpoint,
            final_checkpoint_sha256=sha256(last_checkpoint), policy=str(attempt_dir / "policy.onnx"),
            policy_sha256=sha256(attempt_dir / "policy.onnx"))
    except _GracefulSegmentLimit as error:
        record.update(status="PARTIAL", reason="WALL_CAP", error=str(error))
        if runner is not None:
            runner.current_learning_iteration = completed - 1
            runner.save(str(attempt_dir / f"model_{completed - 1}.pt"))
    except BaseException as error:
        record.update(status="FAILED", error=repr(error), traceback=traceback.format_exc(),
            completed_updates=completed, attempt_collected_transitions=attempt_transitions)
        raise
    finally:
        if env is not None:
            try: env.close()
            except Exception as error: record["environment_close_error"] = repr(error)
        record.update(ended_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - start)
        write_json(attempt_dir / "manifest.json", record)
    return record


class _GracefulSegmentLimit(RuntimeError):
    pass


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _source_manifest(job):
    return dict(schema="g1.claim.independent_source_run.v3", source_id=job["source_id"], seed=job["seed"],
        status="RUNNING", initialization="fresh_random", ancestor_sha256=[],
        protocol_path=job["protocol_path"], protocol_sha256=job["protocol_sha256"],
        overall_protocol_path=job["overall_protocol_path"], overall_protocol_sha256=job["overall_protocol_sha256"],
        job_path=job["job_path"], job_sha256=job["job_sha256"], code_sha256=job["code_sha256"],
        runtime_asset_sha256=job["code_sha256"], iterations=job["iterations"], num_envs=job["num_envs"],steps=job["steps"],
        transitions=job["transitions"], completed_updates=0, collected_transitions=0,
        engineering_only=job.get("engineering_only",False),
        source_eligible=False, segments=[], started_at=datetime.now(timezone.utc).isoformat(),
        environment_state="REINITIALIZED_AT_SEGMENT_BOUNDARY", uninterrupted_equivalence=False)


def run_source(job_path, job_sha256, *, device="cuda:0"):
    """Serial segment supervisor. Every child has a separate four-hour cap."""
    job = load_execution_job(job_path, job_sha256)
    root = Path(job["output"])
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "source.lock"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump(dict(pid=os.getpid(), started_at=datetime.now(timezone.utc).isoformat()), stream)
    source_path = root / "source_manifest.json"
    source = _read(source_path) if source_path.exists() else _source_manifest(job)
    if source.get("job_sha256") != job_sha256:
        lock.unlink()
        raise ValueError("existing source identity differs from its locked job")
    checkpoint = checkpoint_sha = None
    try:
        for segment in job["segments"]:
            directory = root / "segments" / segment["segment_id"]
            attempts = sorted(directory.glob("attempt_*/manifest.json")) if directory.exists() else []
            if attempts:
                latest = _read(attempts[-1])
                if latest.get("job_sha256") != job_sha256:
                    raise ValueError("existing segment attempt belongs to another source job")
                if latest.get("status") == "FAILED":
                    raise RuntimeError("source segment has a preserved FAILED attempt; no silent retry")
                checkpoint, checkpoint_sha = latest.get("latest_checkpoint"), latest.get("latest_checkpoint_sha256")
                if not checkpoint or not checkpoint_sha or sha256(checkpoint) != checkpoint_sha:
                    raise ValueError("resumable attempt lacks an unchanged durable checkpoint")
                if latest.get("status") == "COMPLETED":
                    validate_attempt_budget(latest,job,segment,latest.get("child_exit_code",0))
                    verify_checkpoint(checkpoint,checkpoint_sha,job,expected_completed=latest["completed_updates"])
                    source["segments"] = [r for r in source["segments"] if r["segment_index"] != segment["segment_index"]]
                    source["segments"].append(latest)
                    source.update(completed_updates=latest["completed_updates"],
                        collected_transitions=latest["collected_transitions"],
                        initial_actor_sha256=latest["initial_actor_sha256"],initial_critic_sha256=latest["initial_critic_sha256"])
                    continue
                if latest.get("status") not in ("PARTIAL",):
                    raise ValueError("existing segment is still RUNNING; refuse concurrent source writers")
                validate_attempt_budget(latest,job,segment,latest.get("child_exit_code",124))
                verify_checkpoint(checkpoint,checkpoint_sha,job,expected_completed=latest["completed_updates"])
            attempt_index = len(attempts)
            while True:
                load_execution_job(job_path, job_sha256)
                attempt_dir = directory / f"attempt_{attempt_index + 1:02d}"
                command = [sys.executable, "-u", "-m", "scripts.g1_claim_confirmation_20261126.source_cohort_v2",
                    "--stage", "_segment", "--job", str(Path(job_path).resolve()), "--job-sha256", job_sha256,
                    "--segment-index", str(segment["segment_index"]), "--attempt-index", str(attempt_index),
                    "--device", device]
                if checkpoint:
                    command += ["--resume-checkpoint", str(checkpoint), "--resume-sha256", checkpoint_sha]
                directory.mkdir(parents=True, exist_ok=True)
                log = directory / f"attempt_{attempt_index + 1:02d}.log"
                environment = dict(os.environ, PYTHONHASHSEED=str(job["seed"]), PYTHONIOENCODING="utf-8",
                    WANDB_MODE="disabled", WANDB_DISABLED="true", CUBLAS_WORKSPACE_CONFIG=":4096:8")
                source.update(status="RUNNING", current_segment=segment["segment_index"],
                    current_attempt=attempt_index, child_argv=command, child_log=str(log),
                    updated_at=datetime.now(timezone.utc).isoformat())
                write_json(source_path, source)
                with log.open("x", encoding="utf-8") as stream:
                    process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
                    source["child_pid"] = process.pid; write_json(source_path, source)
                    try:
                        exit_code = process.wait(timeout=job["wall_cap_seconds"])
                    except subprocess.TimeoutExpired:
                        process.kill(); process.wait(); exit_code = 124
                        manifest = attempt_dir / "manifest.json"
                        partial = _read(manifest) if manifest.exists() else {}
                        partial.update(status="FAILED", reason="HARD_WALL_CAP", child_exit_code=124,
                                       ended_at=datetime.now(timezone.utc).isoformat())
                        write_json(manifest, partial)
                manifest = attempt_dir / "manifest.json"
                if not manifest.exists():
                    raise RuntimeError("source child exited without an attempt manifest")
                latest = _read(manifest)
                if exit_code and not(exit_code==124 and latest.get("status")=="PARTIAL"and latest.get("reason")=="WALL_CAP"):
                    latest.update(status="FAILED", child_exit_code=exit_code,
                                  ended_at=datetime.now(timezone.utc).isoformat())
                    latest.setdefault("reason","CHILD_EXIT_NONZERO")
                    write_json(manifest, latest)
                    raise RuntimeError("source child nonzero exit; preserve its actual and durable progress without automatic retry")
                latest["child_exit_code"]=exit_code
                write_json(manifest,latest)
                validate_attempt_budget(latest,job,segment,exit_code)
                checkpoint, checkpoint_sha = latest.get("latest_checkpoint"), latest.get("latest_checkpoint_sha256")
                if not checkpoint or not checkpoint_sha or sha256(checkpoint) != checkpoint_sha:
                    raise RuntimeError("source attempt has no valid durable checkpoint")
                verify_checkpoint(checkpoint,checkpoint_sha,job,expected_completed=latest["completed_updates"])
                source.update(completed_updates=latest.get("durable_completed_updates", 0),
                    collected_transitions=latest.get("durable_completed_updates", 0) * job["num_envs"] * job["steps"])
                if latest.get("initial_actor_sha256"):
                    source.update(initial_actor_sha256=latest["initial_actor_sha256"],
                        initial_critic_sha256=latest["initial_critic_sha256"])
                if latest.get("status") == "COMPLETED":
                    source["segments"] = [r for r in source["segments"] if r["segment_index"] != segment["segment_index"]]
                    source["segments"].append(latest)
                    write_json(source_path, source)
                    break
                if latest.get("status") != "PARTIAL":
                    raise RuntimeError("source segment failed; preserve fixed cohort and stop")
                previous = latest.get("start_update", segment["start_update"])
                durable = latest.get("durable_completed_updates", -1)
                if durable <= previous:
                    raise RuntimeError("partial source segment made no durable progress; refuse retry loop")
                attempt_index += 1
        final = source["segments"][-1]
        if final["completed_updates"]!=job["iterations"]or final["collected_transitions"]!=job["transitions"]:
            raise ValueError("source final verified segment did not complete the exact total budget")
        source.update(status="COMPLETED",completed_updates=final["completed_updates"],collected_transitions=final["collected_transitions"],
            final_checkpoint=final["final_checkpoint"], final_checkpoint_sha256=final["final_checkpoint_sha256"],
            policy=final["policy"], policy_sha256=final["policy_sha256"],
            ppo_config_sha256=final["ppo_config_sha256"], task_design_sha256=final["task_design_sha256"],
            final_agent_config=str(Path(final["final_checkpoint"]).parent / "agent_config.json"),
            final_environment_config=str(Path(final["final_checkpoint"]).parent / "environment_config.json"),
            final_agent_config_sha256=sha256(Path(final["final_checkpoint"]).parent/"agent_config.json"),
            final_environment_config_sha256=sha256(Path(final["final_checkpoint"]).parent/"environment_config.json"),
            ended_at=datetime.now(timezone.utc).isoformat(), quality_status="NOT_EVALUATED")
        write_json(source_path, source)
        return source
    except BaseException as error:
        source.update(status="FAILED", error=repr(error), traceback=traceback.format_exc(),
                      ended_at=datetime.now(timezone.utc).isoformat())
        write_json(source_path, source)
        raise
    finally:
        lock.unlink(missing_ok=True)


def _quality_from_raw(raw_path, seed):
    import numpy as np
    with np.load(raw_path,allow_pickle=False)as raw:
        values={name:raw[name]for name in raw.files}
    required=("time","forward_velocity","forward_position","observation","actions","fell","terminated","timed_out")
    if not set(required)<=set(values):
        raise ValueError("source quality raw lacks required telemetry")
    n=len(values["time"])
    shape_ok=(0<n<=1000 and values["forward_velocity"].shape==(n,)and
        values["forward_position"].shape==(n,)and values["observation"].shape==(n,98)and
        values["actions"].shape==(n,29)and values["terminated"].shape==(n,)and values["timed_out"].shape==(n,)and
        values["fell"].shape==()and np.allclose(values["time"],np.arange(n)*.02,atol=1e-10,rtol=0))
    finite=shape_ok and all(np.isfinite(value).all()for value in values.values())
    if finite:
        padded=np.zeros(1000);padded[:n]=values["forward_velocity"]
        mae=float(np.abs(padded-.5).mean())
        distance=float(values["forward_position"][-1]-values["forward_position"][0])
    else:
        mae=distance=None
    native_fell=bool(values["terminated"].any())
    criteria=dict(finite=bool(finite),no_fall=not native_fell and not bool(values["fell"].item()),
        native_terminal_consistent=bool(values["fell"].item())==native_fell,
        no_unexpected_timeout=not bool(values["timed_out"].any()),
        survival_at_least_19_98s=n*.02>=19.98-1e-12,
        displacement_at_least_6m=distance is not None and distance>=6.,
        fixed_horizon_mae_at_most_0_25=mae is not None and mae<=.25)
    return dict(seed=seed,status="PASS"if all(criteria.values())else"FAIL",criteria=criteria,
        observed_steps=n,survival_seconds=n*.02,forward_displacement_m=distance,
        fixed_horizon_forward_mae_mps=mae)


def aggregate_quality(entries, overall_path, overall_sha256, source_protocol_path, source_protocol_sha256):
    overall = load_protocol(overall_path, overall_sha256)
    source_protocol = load_protocol(source_protocol_path, source_protocol_sha256)
    if (source_protocol.get("overall_protocol_sha256") != overall_sha256 or
            source_protocol.get("source_cohort") != overall["source_cohort"]):
        raise ValueError("source cohort protocol does not bind the locked overall protocol")
    rows, sources, qualities = [], [], []
    for entry in entries:
        training_path = Path(entry["training_manifest_path"]).resolve()
        quality_manifest_path = Path(entry["quality_manifest_path"]).resolve()
        quality_result_path = Path(entry["quality_result_path"]).resolve()
        training, manifest, quality = _read(training_path), _read(quality_manifest_path), _read(quality_result_path)
        checkpoint = Path(training["final_checkpoint"])
        if sha256(checkpoint) != training["final_checkpoint_sha256"]:
            raise ValueError("source final checkpoint hash changed")
        if (training.get("protocol_sha256") != source_protocol_sha256 or
                training.get("overall_protocol_sha256") != overall_sha256):
            raise ValueError("source training protocol does not match the locked cohort")
        job=load_job(training["job_path"],training["job_sha256"])
        if job["source_id"]!=training.get("source_id")or job["seed"]!=training.get("seed"):
            raise ValueError("source training manifest differs from its locked job")
        if (manifest.get("training_manifest_sha256") != sha256(training_path) or
                manifest.get("quality_result_sha256") != sha256(quality_result_path)):
            raise ValueError("source quality manifest link hashes changed")
        if manifest.get("source_id") != training.get("source_id") or quality.get("source_id") != training.get("source_id"):
            raise ValueError("source quality identity differs from training")
        for item in (manifest,quality):
            if (item.get("protocol_sha256")!=source_protocol_sha256 or item.get("overall_protocol_sha256")!=overall_sha256 or
                    item.get("checkpoint_sha256")!=training["final_checkpoint_sha256"]or
                    item.get("training_manifest_sha256")!=sha256(training_path)):
                raise ValueError("source quality protocol/checkpoint/training identity differs")
        runtime=training.get("runtime_asset_sha256",{})
        code=training.get("code_sha256",{})
        if not runtime or not code or manifest.get("training_runtime_asset_sha256")!=runtime:
            raise ValueError("source quality runtime code lineage is incomplete")
        for name,expected in {**runtime,**code}.items():
            if sha256(ROOT/name)!=expected:
                raise ValueError("source runtime/code hash changed: "+name)
        raw_files=quality.get("raw_files",[])
        if [raw.get("seed")for raw in raw_files]!=list(QUALITY_SEEDS):
            raise ValueError("source quality raw seeds differ from the locked eight-state development cohort")
        recomputed=[]
        for raw in raw_files:
            raw_path=Path(raw["path"])
            if not raw_path.is_absolute():raw_path=quality_result_path.parent/raw_path
            if sha256(raw_path)!=raw["sha256"]:
                raise ValueError("source quality raw hash changed")
            recomputed.append(_quality_from_raw(raw_path,raw["seed"]))
        episode_pass=sum(row["status"]=="PASS"for row in recomputed)
        validated_quality=dict(quality,episodes=recomputed)
        if (manifest.get("status")!="COMPLETED"or manifest.get("quality_status")!="PASS"or
                episode_pass!=8 or quality.get("status")!="PASS"):
            validated_quality["status"]="FAIL"
        if validated_quality.get("status")=="PASS":
            verify_checkpoint(checkpoint,training["final_checkpoint_sha256"],job,expected_completed=UPDATES)
        row = dict(source_id=training["source_id"], seed=training["seed"], checkpoint_path=str(checkpoint),
            checkpoint_sha256=sha256(checkpoint), training_manifest_path=str(training_path),
            training_manifest_sha256=sha256(training_path), quality_manifest_path=str(quality_manifest_path),
            quality_manifest_sha256=sha256(quality_manifest_path), quality_result_path=str(quality_result_path),
            quality_result_sha256=sha256(quality_result_path),quality_status=validated_quality.get("status"),
            quality_episode_pass_count=episode_pass,recomputed_quality_episodes=recomputed)
        rows.append(row); sources.append(training); qualities.append(validated_quality)
    outcome = cohort_outcome(sources, qualities)
    return dict(schema="g1.claim.source_cohort.v2",
        status="PASS" if outcome["eligible_for_paired_training"] else "QUALITY_GATE_FAILED",
        overall_protocol_path=str(Path(overall_path).resolve()), overall_protocol_sha256=overall_sha256,
        source_protocol_path=str(Path(source_protocol_path).resolve()), source_protocol_sha256=source_protocol_sha256,
        sources=sorted(rows, key=lambda row: row["seed"]), blockers=outcome["blockers"],
        source_count=len(rows), expected_source_count=8, no_replacements=True,
        eligible_for_paired_training=outcome["eligible_for_paired_training"],
        computed_at=datetime.now(timezone.utc).isoformat(), generator_sha256=sha256(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("freeze-source-protocol", "build-jobs", "build-engineering-job", "train-source", "_segment", "aggregate-quality"), required=True)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--overall-protocol", type=Path)
    parser.add_argument("--overall-protocol-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--job-sha256")
    parser.add_argument("--segment-index", type=int)
    parser.add_argument("--attempt-index", type=int, default=0)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--entries", type=Path)
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0")
    args = parser.parse_args()
    if args.stage == "freeze-source-protocol":
        result = freeze_source_protocol(args.overall_protocol, args.overall_protocol_sha256, args.output)
    elif args.stage == "build-jobs":
        result = write_job_set(args.output, args.protocol, args.protocol_sha256)
    elif args.stage=="build-engineering-job":
        result=build_engineering_job(args.output.parent/"engineering_resume",args.protocol,args.protocol_sha256)
        if args.output.exists():raise FileExistsError("preserve existing engineering job")
        write_json(args.output,result)
    elif args.stage == "train-source":
        result = run_source(args.job, args.job_sha256, device=args.device)
    elif args.stage == "_segment":
        job = load_execution_job(args.job, args.job_sha256)
        result = run_segment(job, args.segment_index, device=args.device,
            resume_checkpoint=args.resume_checkpoint, resume_sha256=args.resume_sha256, attempt_index=args.attempt_index)
        raise SystemExit(0 if result["status"] == "COMPLETED" else 124)
    else:
        result = aggregate_quality(_read(args.entries), args.overall_protocol, args.overall_protocol_sha256,
                                   args.protocol, args.protocol_sha256)
        if args.output.exists():
            raise FileExistsError("preserve existing cohort receipt")
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

