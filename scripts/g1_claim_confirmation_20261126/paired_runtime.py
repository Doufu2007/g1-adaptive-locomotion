"""Locked T3 paired adaptation: all-source quality gate, zero-step pairing, PPO.

Import and check-job are stdlib-only. Native dependencies are imported only
after the immutable job/protocol/cohort/map/code gates have passed. initialize
constructs all four arms for one source without transitions; train can consume
only a passed four-arm initialization receipt. No old setup/train/queue runs.
"""
from __future__ import annotations

import argparse
import ast
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import sys
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[2]
FIXED_E_SHA256 = "8e6b15dcf409f51948f49c18fc04b686ba502e53586476db9c78d8c35a0fc346"
FIXED_E_PATH = ROOT / ("deliveries/g1_stateful_phase_20261025/snapshot/results/"
    "g1_stateful_phase_20261025/training/observer_sensors_mixed_seed20261026/final.pt")
ANCHOR_CLASS = "scripts.g1_source_anchor_ppo_20261027:SourceAnchoredPPO"
ARMS = {"phasor": ("phasor", None), "clock_055": ("clock", .55),
        "clock_060": ("clock", .60), "clock_070": ("clock", .70)}
ACTOR_TERMS = ("base_ang_vel", "projected_gravity", "command", "phase", "joint_pos", "joint_vel", "actions")
REQUIRED_CODE_ASSETS = (
    "scripts/g1_claim_confirmation_20261126/paired_runtime.py",
    "scripts/g1_claim_confirmation_20261126/paired.py",
    "scripts/g1_source_anchor_ppo_20261027.py", "scripts/g1_stateful_online.py",
    "scripts/g1_stateful_phase.py", "scripts/train.py", "src/runtime_compat.py",
    "src/tasks/velocity/config/g1/env_cfgs.py", "src/tasks/velocity/config/g1/rl_cfg.py",
    "src/tasks/velocity/velocity_env_cfg.py", "src/tasks/velocity/mdp/observations.py",
    "src/tasks/velocity/mdp/rewards.py", "src/tasks/velocity/phasor/mujoco_io.py",
    "src/tasks/velocity/phasor/data.py",
)
PHYSICAL_FIELDS = ("hfield_data", "hfield_size", "hfield_nrow", "hfield_ncol", "hfield_adr",
    "geom_pos", "geom_quat", "geom_type", "geom_dataid", "geom_bodyid", "body_pos", "body_quat")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    if isinstance(value, dict):
        return {str(key): canonical(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [canonical(child) for child in value]
    if callable(value):
        return value.__module__ + "." + value.__qualname__
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(canonical(value), sort_keys=True,
        ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def verified_json(path, expected, label):
    path = Path(path).resolve()
    require(path.is_file(), label + " file missing: " + str(path))
    require(sha256(path) == expected, label + " hash changed")
    return json.loads(path.read_text(encoding="utf-8"))


def same_path(left, right):
    return Path(left).resolve() == Path(right).resolve()


def paired_cell_plan(source_ids):
    expected = [f"source_{index:02d}" for index in range(1, 9)]
    require(list(source_ids) == expected, "all eight locked source IDs in order are required")
    return [dict(source_id=source, cell_id=arm, method=method, period=period)
            for source in source_ids for arm, (method, period) in ARMS.items()]


def validate_overall(protocol):
    require(protocol.get("schema") == "g1.claim.original_claim_confirmation.v2"
        and protocol.get("status") == "LOCKED_BEFORE_SOURCE_TRAINING", "overall protocol is not locked")
    source = protocol["source_cohort"]
    require(source["source_seeds"] == list(range(20262711, 20262719)) and source["initialization"] == "fresh_random"
        and source["ancestor_sha256"] == [] and (source["iterations"], source["num_envs"],
        source["rollout_steps_per_env"], source["transitions_per_source"]) == (9901, 4096, 24, 973307904),
        "source budget/lineage differs from the eight-source protocol")
    quality = source["quality_gate"]
    require(quality["eval_seeds"] == list(range(20262721, 20262729))
        and quality["all_eight_episodes_must_pass_per_source"] is True
        and quality["all_eight_sources_must_pass"] is True, "source quality seed/gate differs")
    paired = protocol["paired_training"]
    require((paired["cell_count"], paired["updates_per_cell"], paired["num_envs_per_cell"],
        paired["rollout_steps_per_env"], paired["transitions_per_cell"]) == (32, 752, 64, 24, 1155072)
        and protocol.get("protocol_revision") == 3,
        "paired budget differs from the locked 32-cell design")
    require([(row["id"], row.get("period_seconds")) for row in paired["arms"]] ==
        [(arm, period) for arm, (_, period) in ARMS.items()], "paired arms/clock candidates changed")
    schedule = paired["per_source_seed_schedule"]
    require(len(schedule) == 8 and [row["source_seed"] for row in schedule] == source["source_seeds"],
        "per-source seed schedule is incomplete")
    for row in schedule:
        require(all(type(row[key]) is int and row[key] >= 0 for key in
            ("source_seed", "ppo_seed", "critic_seed", "rollout_seed")), "invalid explicit paired seed")
    matching = paired["matching"]
    require(matching["phase_encoder_sha256"] == FIXED_E_SHA256 and matching["phase_encoder_trainable"] is False
        and matching["anchor_coefficient"] == .1 and matching["phase_specific_foot_gait_reward"] == "removed from every arm",
        "phase encoder/anchor/reward protocol changed")
    terrain = paired["training_terrain"]
    require((terrain["map_pack_seed"], terrain["type"], terrain["curriculum"], terrain["rows"], terrain["columns"],
        terrain["size_m"], terrain["noise_range_m"], terrain["noise_step_m"], terrain["horizontal_scale_m"],
        terrain["vertical_scale_m"], terrain["border_width_m"]) ==
        (20281701, "random_rough", False, 2, 4, [32., 16.], [.02, .10], .02, .1, .005, .25),
        "training terrain differs from locked shared rough pack")
    return protocol


def verify_map_lock(lock, protocol, overall_sha256):
    require(lock.get("schema") == "g1.claim.map_split_identity.v1" and lock.get("status") == "PASS"
        and lock.get("overall_protocol_sha256") == overall_sha256, "map lock is not PASS for this protocol")
    packs = lock["packs"]
    train = packs["training"]
    require(train["map_seed"] == protocol["paired_training"]["training_terrain"]["map_pack_seed"], "training map seed differs")
    all_hashes = []
    groups = [train]
    for split in ("calibration", "validation", "test"):
        expected_seeds = protocol["map_splits"][split]["map_seeds"]
        require(set(packs[split]) == {str(seed) for seed in expected_seeds}, split + " map lock seeds differ")
        groups.extend(packs[split].values())
    for group in groups:
        values = group["tile_sha256"]
        require(len(values) == 8 and all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in values),
            "exactly eight physical tile hashes per pack required")
        all_hashes.extend(values)
    prior = lock["prior_map_tile_sha256"]
    require(prior and all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in prior),
        "prior physical map hash exclusion inventory is required")
    require(len(set(all_hashes)) == len(all_hashes) and not set(all_hashes) & set(prior),
        "physical map collision/overlap across train, calibration, validation, test or prior maps")
    return lock


def _npz_numeric(path):
    """Read primitive NPY arrays from a trusted NPZ without importing NumPy.

    The source gate has small fixed numeric arrays. Object/complex arrays and
    unexpected byte orders/types are rejected, rather than unpickled/coerced.
    """
    formats = {"f4": "f", "f8": "d", "i8": "q", "u8": "Q", "i4": "i", "u4": "I",
        "i2": "h", "u2": "H", "i1": "b", "u1": "B", "b1": "?"}
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            require(name.endswith(".npy") and "/" not in name, "unexpected source quality NPZ member")
            data = archive.read(name)
            require(data[:6] == b"\x93NUMPY" and data[6] in (1, 2, 3), "invalid source quality NPY header")
            version = data[6]
            header_size = 2 if version == 1 else 4
            length = int.from_bytes(data[8:8 + header_size], "little")
            start = 8 + header_size + length
            header = ast.literal_eval(data[8 + header_size:start].decode("utf-8" if version == 3 else "latin1"))
            descr, shape = header["descr"], header["shape"]
            require(isinstance(descr, str) and descr[0] in "<>=|" and descr[1:] in formats
                and header["fortran_order"] is False and isinstance(shape, tuple), "unsupported source quality array dtype/layout")
            require(all(type(size) is int and size >= 0 for size in shape), "invalid source quality raw shape")
            count = math.prod(shape)
            require(count <= 2_000_000, "source quality raw array exceeds fixed gate size")
            prefix = ">" if descr[0] == ">" else "<"
            fmt = prefix + formats[descr[1:]]
            require(len(data) - start == count * struct.calcsize(fmt), "source quality NPY payload size differs")
            values = [item[0] for item in struct.iter_unpack(fmt, data[start:])]
            key = name[:-4]
            require(key not in arrays, "duplicate source quality NPZ member")
            arrays[key] = dict(shape=shape, values=values)
    return arrays


def recompute_quality_episode(path):
    arrays = _npz_numeric(path)
    require({"time", "forward_velocity", "forward_position", "observation", "actions", "fell", "terminated", "timed_out"} <= set(arrays),
        "source quality raw fields missing")
    n = len(arrays["time"]["values"])
    require(0 < n <= 1000 and arrays["time"]["shape"] == (n,)
        and arrays["forward_velocity"]["shape"] == (n,)
        and arrays["forward_position"]["shape"] == (n,)
        and arrays["observation"]["shape"] == (n, 98) and arrays["actions"]["shape"] == (n, 29)
        and arrays["fell"]["shape"] == () and arrays["terminated"]["shape"] == (n,)
        and arrays["timed_out"]["shape"] == (n,), "invalid source quality raw shapes")
    require(all(abs(value - index * .02) <= 1e-7 for index, value in enumerate(arrays["time"]["values"])),
        "source quality raw time grid is not 50 Hz")
    finite = all(math.isfinite(value) for array in arrays.values() for value in array["values"])
    fell = bool(arrays["fell"]["values"][0])
    require(fell == any(arrays["terminated"]["values"]), "quality fell flag differs from native termination flags")
    if any(arrays["terminated"]["values"]):
        require(not any(arrays["terminated"]["values"][:-1]), "quality raw concatenates a terminated/revived episode")
    velocity, position = arrays["forward_velocity"]["values"], arrays["forward_position"]["values"]
    displacement = position[-1] - position[0] if finite else None
    mae = (sum(abs(value - .5) for value in velocity) + (1000 - n) * .5) / 1000 if finite else None
    criteria = dict(finite=finite, no_fall=not fell, native_no_timeout=not any(arrays["timed_out"]["values"]),
        full_horizon=n == 1000, survival_at_least_19_98s=n * .02 >= 19.98 - 1e-12,
        displacement_at_least_6m=displacement is not None and displacement >= 6.,
        fixed_horizon_mae_at_most_0_25=mae is not None and mae <= .25)
    return dict(status="PASS" if all(criteria.values()) else "FAIL", observed_steps=n,
        survival_seconds=n * .02, forward_displacement_m=displacement,
        fixed_horizon_forward_mae_mps=mae, fell=fell, criteria=criteria)


def _verify_source(row, source_protocol_sha, protocol, source_protocol_path):
    source_id, seed = row["source_id"], row["seed"]
    require(row.get("quality_status") == "PASS" and row.get("quality_episode_pass_count") == 8,
        "cohort member quality gate is not PASS: " + source_id)
    trained = verified_json(row["training_manifest_path"], row["training_manifest_sha256"], source_id + " training manifest")
    require(trained.get("schema") == "g1.claim.independent_source_run.v3"
        and trained.get("status") == "COMPLETED" and trained.get("source_id") == source_id and trained.get("seed") == seed
        and trained.get("initialization") == "fresh_random" and trained.get("ancestor_sha256") == []
        and not trained.get("benchmark", False) and not trained.get("engineering_only", False),
        source_id + " is not a completed independent random source")
    require((trained.get("iterations"), trained.get("num_envs"), trained.get("steps"), trained.get("transitions"),
        trained.get("completed_updates"), trained.get("collected_transitions")) ==
        (9901, 4096, 24, 973307904, 9901, 973307904), source_id + " final source budget differs")
    require(trained.get("protocol_sha256") == source_protocol_sha
        and same_path(trained["protocol_path"], source_protocol_path), source_id + " source training protocol differs")
    runtime_hashes = trained.get("runtime_asset_sha256")
    require(isinstance(runtime_hashes, dict) and runtime_hashes, source_id + " lacks source runtime asset hashes")
    code_hashes = dict(runtime_hashes)
    code_hashes.update(trained.get("code_sha256", {}))
    for relative, expected in code_hashes.items():
        target = Path(relative) if Path(relative).is_absolute() else ROOT / relative
        require(target.is_file() and sha256(target) == expected, source_id + " source runtime/code hash changed: " + relative)
    checkpoint = Path(row["checkpoint_path"]).resolve()
    require(checkpoint.is_file() and checkpoint.name == "model_9900.pt" and sha256(checkpoint) == row["checkpoint_sha256"]
        and same_path(trained["final_checkpoint"], checkpoint)
        and trained["final_checkpoint_sha256"] == row["checkpoint_sha256"], source_id + " final checkpoint path/hash differs")
    policy = Path(trained["policy"]).resolve()
    require(policy.is_file() and sha256(policy) == trained["policy_sha256"], source_id + " final policy hash changed")
    quality = verified_json(row["quality_manifest_path"], row["quality_manifest_sha256"], source_id + " quality manifest")
    result = verified_json(row["quality_result_path"], row["quality_result_sha256"], source_id + " quality result")
    require(quality.get("status") == "COMPLETED" and quality.get("quality_status") == "PASS"
        and result.get("status") == "PASS", source_id + " quality outer/result is not PASS")
    for document in (quality, result):
        require(document.get("source_id") == source_id and document.get("seed") == seed
            and document.get("protocol_sha256") == source_protocol_sha
            and document.get("training_manifest_sha256") == row["training_manifest_sha256"],
            source_id + " quality source/protocol/training identity differs")
    require(same_path(quality["training_manifest"], row["training_manifest_path"])
        and same_path(quality["protocol"], source_protocol_path)
        and quality.get("quality_result_sha256") == row["quality_result_sha256"], source_id + " quality binding differs")
    require(quality.get("training_runtime_asset_sha256") == runtime_hashes, source_id + " quality source runtime hash set differs")
    bound_checkpoint = quality["input_artifacts"]["checkpoint"]
    bound_policy = quality["input_artifacts"]["policy"]
    require(same_path(bound_checkpoint["path"], checkpoint) and bound_checkpoint["sha256"] == row["checkpoint_sha256"]
        and same_path(bound_policy["path"], policy) and bound_policy["sha256"] == trained["policy_sha256"],
        source_id + " quality checkpoint/policy path or hash differs")
    episodes = result.get("episodes", [])
    expected_seeds = protocol["source_cohort"]["quality_gate"]["eval_seeds"]
    require(len(episodes) == 8 and [entry.get("seed") for entry in episodes] == expected_seeds
        and all(entry.get("status") == "PASS" for entry in episodes), source_id + " quality requires all eight fixed episodes")
    raw_files = result.get("raw_files", [])
    require(raw_files == quality.get("raw_files") and len(raw_files) == 8
        and [item.get("seed") for item in raw_files] == expected_seeds, source_id + " quality raw episode set differs")
    base = Path(row["quality_result_path"]).resolve().parent
    for item in raw_files:
        path = Path(item["path"])
        path = path if path.is_absolute() else base / path
        require(path.is_file() and sha256(path) == item["sha256"], source_id + " quality raw file hash changed")
        require(recompute_quality_episode(path)["status"] == "PASS", source_id + " quality raw numerical gate is not PASS")
    return dict(row, training_manifest=trained, quality_manifest=quality, quality_result=result)


def load_locked_job(path, expected_sha256):
    job = verified_json(path, expected_sha256, "paired job")
    require(job.get("status") == "LOCKED", "paired job is not locked")
    require(job.get("schema") == "g1.claim.paired_adaptation_job.v2"
        and job.get("scope") == "PAIRED_ADAPTATION_V2", "wrong paired runtime job scope/schema")
    protocol = validate_overall(verified_json(job["overall_protocol_path"], job["overall_protocol_sha256"], "overall protocol"))
    cohort = verified_json(job["cohort_path"], job["cohort_sha256"], "cohort")
    require(cohort.get("schema") == "g1.claim.source_cohort.v2" and cohort.get("status") == "PASS",
        "all eight-source cohort quality gate must PASS")
    require(same_path(cohort["overall_protocol_path"], job["overall_protocol_path"])
        and cohort["overall_protocol_sha256"] == job["overall_protocol_sha256"], "cohort overall protocol differs")
    source_protocol = verified_json(cohort["source_protocol_path"], cohort["source_protocol_sha256"], "source protocol")
    require(source_protocol.get("schema") == "g1.claim.independent_source_cohort.v2"
        and source_protocol.get("status") == "LOCKED_BEFORE_SOURCE_TRAINING", "source protocol is not locked")
    require(source_protocol.get("source_cohort") == protocol["source_cohort"]
        and source_protocol.get("overall_protocol_sha256") == job["overall_protocol_sha256"]
        and same_path(source_protocol["overall_protocol_path"], job["overall_protocol_path"]),
        "source protocol does not bind the exact locked overall cohort")
    sources = cohort.get("sources", [])
    expected_ids = [f"source_{index:02d}" for index in range(1, 9)]
    require(len(sources) == 8 and [r.get("source_id") for r in sources] == expected_ids
        and [r.get("seed") for r in sources] == protocol["source_cohort"]["source_seeds"],
        "cohort must contain all eight locked sources without replacements")
    require(job.get("source_ids") == expected_ids, "paired job must consume all eight sources")
    verified_sources = [_verify_source(row, cohort["source_protocol_sha256"], protocol,
        cohort["source_protocol_path"]) for row in sources]
    require(len({row["checkpoint_sha256"] for row in sources}) == 8, "duplicate source checkpoint identity")
    require(len({row["training_manifest"].get("initial_actor_sha256") for row in verified_sources}) == 8
        and all(re.fullmatch("[0-9a-f]{64}", row["training_manifest"].get("initial_actor_sha256", ""))
            for row in verified_sources), "duplicate or missing independent source initial actor identity")
    lock = verify_map_lock(verified_json(job["map_lock_path"], job["map_lock_sha256"], "map lock"),
        protocol, job["overall_protocol_sha256"])
    require(FIXED_E_PATH.is_file() and sha256(FIXED_E_PATH) == FIXED_E_SHA256, "fixed E artifact changed")
    hashes = job["code_sha256"]
    require(set(REQUIRED_CODE_ASSETS) <= set(hashes), "paired code hash coverage incomplete")
    for name, expected in hashes.items():
        target = Path(name) if Path(name).is_absolute() else ROOT / name
        require(target.is_file() and sha256(target) == expected, "paired code hash changed: " + name)
    controls = job.get("runtime_controls", {})
    require(controls == dict(learning_rate=1e-5, checkpoint_interval=50,
        wall_cap_seconds=14400, init_at_random_ep_len=False), "paired runtime controls are not explicitly locked")
    require(controls["learning_rate"] == protocol["paired_training"]["initial_learning_rate"]
        and controls["checkpoint_interval"] == protocol["paired_training"]["checkpoint_interval_updates"]
        and controls["wall_cap_seconds"] == protocol["paired_training"]["wall_cap_seconds_per_cell"],
        "runtime controls differ from locked protocol")
    return dict(status="READY_TO_INITIALIZE", job=job, protocol=protocol, cohort=cohort,
        sources=verified_sources, map_lock=lock, job_path=str(Path(path).resolve()), job_sha256=expected_sha256,
        cell_count=32, training_transitions_per_cell=1155072, training_started=False)


def validate_update_trace(rows, losses):
    require(len(rows) == 20 and [row["index"] for row in rows] == list(range(20)),
        "exactly 20 native minibatches per update required")
    def finite(item):
        if isinstance(item, dict):
            return all(finite(value) for value in item.values())
        if isinstance(item, (tuple, list)):
            return all(finite(value) for value in item)
        return not isinstance(item, (int, float)) or math.isfinite(item)
    require(finite(rows) and finite(losses), "nonfinite update/minibatch trace")
    require(all(row["lr"] > 0 and row["source_kl"]["beta"] == .1 for row in rows),
        "invalid learning rate or source anchor beta")
    return True


def validate_checkpoint_progress(saved, *, completed, num_envs):
    require(saved["iter"] == completed - 1, "checkpoint relative iteration differs from completed update count")
    state = saved["infos"]["paired_state"]
    require(state["completed_updates"] == completed
        and state["collected_transitions"] == completed * num_envs * 24
        and saved["infos"]["env_state"]["common_step_counter"] == completed * 24,
        "checkpoint environment/update/transition counters differ")
    adam = saved["optimizer_state_dict"]["state"]
    require((not adam if completed == 0 else bool(adam))
        and all(float(entry["step"]) == completed * 20 for entry in adam.values()),
        "checkpoint Adam steps differ from native minibatch budget")
    return True


def _native():
    # Existing process-level compatibility shims; no legacy setup or trainer.
    from scripts import train as _train_compat  # noqa: F401
    import numpy as np
    import torch
    import src.tasks  # noqa: F401
    from src.tasks.velocity.phasor.mujoco_io import install_mjlab_scene_xml_unicode_compat
    install_mjlab_scene_xml_unicode_compat()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return np, torch


def _seed(seed, np, torch):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng(np, torch):
    return dict(python_rng=random.getstate(), numpy_rng=np.random.get_state(),
        torch_cpu_rng=torch.get_rng_state(),
        torch_cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def _restore_rng(value, np, torch):
    random.setstate(value["python_rng"])
    np.random.set_state(value["numpy_rng"])
    torch.set_rng_state(value["torch_cpu_rng"].cpu())
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all([entry.cpu() for entry in value["torch_cuda_rng"]])


def _array(value):
    import numpy as np
    import torch
    require(not isinstance(value, Mapping), "mapping is not a numeric array; traverse its leaves")
    if isinstance(value, torch.Tensor) or (hasattr(value, "detach") and hasattr(value, "cpu")):
        tensor = value.detach().cpu()
        require(isinstance(tensor, torch.Tensor), "numeric proxy detach/cpu did not return a tensor")
        return tensor.numpy().copy()
    if hasattr(value, "numpy"):
        result = value.numpy()
        require(isinstance(result, np.ndarray), "native numeric array conversion returned a mapping/object")
        return result.copy()
    return np.asarray(value).copy()


def _state_hash(value):
    import numpy as np
    import torch
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, Mapping):
            # TensorDict iteration yields indexed batch TensorDicts; keys() is
            # the mapping interface that selects actor/critic tensor leaves.
            for key in sorted(item.keys(), key=repr):
                digest.update(repr(key).encode("utf-8") + b"\0")
                visit(item[key])
        elif isinstance(item, (torch.Tensor, np.ndarray)) or (hasattr(item, "detach") and hasattr(item, "cpu")):
            array = _array(item)
            require(array.dtype.kind not in "fc" or bool(np.isfinite(array).all()), "nonfinite tensor state")
            digest.update(b"array\0" + str(array.dtype).encode() + repr(array.shape).encode() + array.tobytes())
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode() + b"\0")
            for child in item:
                visit(child)
        else:
            if isinstance(item, float):
                require(math.isfinite(item), "nonfinite scalar state")
            digest.update(repr(item).encode("utf-8") + b"\0")
    visit(value)
    return digest.hexdigest()


def _cpu_state(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _normalizer(state):
    values = {key: value for key, value in state.items() if key.startswith("obs_normalizer.")}
    require(values, "model normalizer buffers missing")
    return values


def _online(env, encoder_path):
    import torch
    from scripts.g1_stateful_phase import PhaseNet
    from scripts.g1_stateful_online import OnlinePhase
    require(same_path(encoder_path, FIXED_E_PATH), "wrong fixed E path")
    runtime = getattr(env, "_paired_online_phase", None)
    if runtime is None:
        require(sha256(encoder_path) == FIXED_E_SHA256, "fixed E hash changed")
        saved = torch.load(encoder_path, map_location="cpu", weights_only=False)
        require((saved["seed"], saved["row"], saved["completed_updates"], saved["channels"], saved["mode"]) ==
            (20261026, "observer_sensors_mixed", 2000, 64, "observer"), "unexpected E model identity")
        with torch.random.fork_rng(devices=[]):
            model = PhaseNet(64, "observer")
            model.load_state_dict(saved["model"], strict=True)
        runtime = OnlinePhase(model, saved["mean"], saved["std"], num_envs=env.num_envs, device=env.device)
        env._paired_online_phase = runtime
    require(abs(float(env.step_dt) - .02) < 1e-9, "frozen E requires 50 Hz")
    return runtime


def _reset_phase_cache(env, env_ids, encoder_path):
    # The identical reset housekeeping is present in all four arms.
    _online(env, encoder_path).reset(env_ids)


def _phase_observation(env, method, period, encoder_path):
    if method == "clock":
        from src.tasks.velocity.mdp.observations import phase
        return phase(env, period=period, command_name="twist")
    require(method == "phasor" and period is None, "invalid phase method")
    from src.tasks.velocity.mdp.observations import _joint_positions_in_order
    from src.tasks.velocity.phasor.data import G1_JOINT_ORDER
    robot = env.scene["robot"]
    q = _joint_positions_in_order(robot, robot.data.joint_pos, G1_JOINT_ORDER)
    return _online(env, encoder_path).observe(q, robot.data.root_link_quat_w, env.common_step_counter)


def _assign_training_tiles(env, env_ids=None):
    import torch
    terrain = env.scene.terrain
    require(tuple(terrain.terrain_origins.shape[:2]) == (2, 4), "expected shared 2x4 terrain pack")
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    tile = ids % 8
    rows, columns = tile // 4, tile % 4
    terrain.terrain_levels[ids] = rows
    terrain.terrain_types[ids] = columns
    terrain.env_origins[ids] = terrain.terrain_origins[rows, columns]


def _native_configs(loaded, seed_row, cell_id):
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    method, period = ARMS[cell_id]
    protocol, controls = loaded["protocol"], loaded["job"]["runtime_controls"]
    cfg = load_env_cfg("Unitree-G1-Flat", play=False)
    require(tuple(cfg.observations["actor"].terms) == ACTOR_TERMS, "source actor 98-dimensional layout changed")
    require(list(cfg.observations["critic"].terms).index("phase") == 3, "critic phase layout changed")
    cfg.seed, cfg.scene.num_envs = seed_row["ppo_seed"], protocol["paired_training"]["num_envs_per_cell"]
    native_rough = load_env_cfg("Unitree-G1-Rough", play=False)
    cfg.scene.terrain = deepcopy(native_rough.scene.terrain)
    terrain = protocol["paired_training"]["training_terrain"]
    generator = cfg.scene.terrain.terrain_generator
    generator.seed = terrain["map_pack_seed"]
    generator.curriculum, generator.num_rows, generator.num_cols = False, 2, 4
    generator.size = tuple(terrain["size_m"])
    rough = deepcopy(generator.sub_terrains["random_rough"])
    rough.proportion = 1.
    rough.noise_range, rough.noise_step = tuple(terrain["noise_range_m"]), terrain["noise_step_m"]
    rough.horizontal_scale, rough.vertical_scale = terrain["horizontal_scale_m"], terrain["vertical_scale_m"]
    rough.border_width = terrain["border_width_m"]
    generator.sub_terrains = {"random_rough": rough}
    cfg.sim.mujoco.ccd_iterations, cfg.sim.contact_sensor_maxmatch = 500, 500
    cfg.sim.njmax, cfg.sim.nconmax = 1500, 128
    cfg.curriculum = {}
    cfg.rewards.pop("foot_gait", None)
    cfg.events = {"randomize_terrain": EventTermCfg(func=_assign_training_tiles, mode="reset"),
        **{key: value for key, value in cfg.events.items() if key != "randomize_terrain"}}
    cfg.events["paired_phase_cache_reset"] = EventTermCfg(func=_reset_phase_cache, mode="reset",
        params=dict(encoder_path=str(FIXED_E_PATH)))
    for group in ("actor", "critic"):
        cfg.observations[group].terms["phase"] = replace(cfg.observations[group].terms["phase"],
            func=_phase_observation, params=dict(method=method, period=period, encoder_path=str(FIXED_E_PATH)))
    command = cfg.commands["twist"]
    command.heading_command, command.ranges.heading, command.rel_standing_envs = False, None, 0.
    command.ranges.lin_vel_x, command.ranges.lin_vel_y, command.ranges.ang_vel_z = (.3, .8), (0., 0.), (0., 0.)
    agent = load_rl_cfg("Unitree-G1-Flat")
    agent.seed, agent.max_iterations = seed_row["ppo_seed"], 752
    agent.resume, agent.upload_model, agent.logger, agent.save_interval = False, False, "tensorboard", 10**9
    agent_config = asdict(agent)
    agent_config["algorithm"].update(class_name=ANCHOR_CLASS, anchor_coefficient=.1, learning_rate=controls["learning_rate"])
    require(agent.num_steps_per_env == 24 and agent_config["algorithm"]["num_learning_epochs"] == 5
        and agent_config["algorithm"]["num_mini_batches"] == 4, "native PPO update budget changed")
    common = asdict(cfg)
    term_order = {}
    for group in ("actor", "critic"):
        term_order[group] = list(common["observations"][group]["terms"])
        common["observations"][group]["terms"].pop("phase")
    common["observation_term_order"] = term_order
    return cfg, agent_config, canonical_sha256(common), canonical_sha256(agent_config)


def terrain_tile_identity(raw):
    """Physical shape identity independent of a tile's world translation."""
    import numpy as np
    import mujoco
    model = raw.sim.mj_model
    terrain_geoms = [int(value) for value in raw.scene.terrain.indexing.geom_ids.tolist()]
    geoms = [index for index in terrain_geoms if model.geom_type[index] == mujoco.mjtGeom.mjGEOM_HFIELD]
    geoms.sort(key=lambda index: tuple(float(x) for x in model.geom_pos[index, :2]))
    require(len(geoms) == 8, "shared rough pack must contain eight physical hfield tiles")
    tiles = []
    for geom in geoms:
        field = int(model.geom_dataid[geom])
        row, col, start = (int(model.hfield_nrow[field]), int(model.hfield_ncol[field]), int(model.hfield_adr[field]))
        arrays = dict(nrow=np.asarray(row, dtype=np.int64), ncol=np.asarray(col, dtype=np.int64),
            size=np.asarray(model.hfield_size[field]).copy(),
            data=np.asarray(model.hfield_data[start:start + row * col]).reshape(row, col).copy())
        tiles.append(dict(geom_id=geom, hfield_id=field, position=np.asarray(model.geom_pos[geom]).tolist(),
            tile_sha256=_state_hash(arrays)))
    return dict(tile_sha256=[entry["tile_sha256"] for entry in tiles], tiles=tiles)


def _startup_arrays(raw, obs):
    import numpy as np
    model = raw.sim.mj_model
    physics = {key: np.asarray(getattr(model, key)).copy() for key in PHYSICAL_FIELDS}
    for key in ("body_mass", "body_ipos", "body_inertia", "geom_friction", "dof_damping", "dof_armature"):
        physics["runtime." + key] = _array(getattr(raw.sim.model, key))
    physics["env_origins"] = _array(raw.scene.env_origins)
    physics["terrain_levels"] = _array(raw.scene.terrain.terrain_levels)
    physics["terrain_types"] = _array(raw.scene.terrain.terrain_types)
    state = {key: _array(getattr(raw.sim.wp_data, key)) for key in
        ("time", "qpos", "qvel", "act", "qacc_warmstart", "ctrl", "qfrc_applied", "xfrc_applied")}
    robot = raw.scene["robot"]
    state.update({"robot." + key: _array(getattr(robot.data, key)) for key in
        ("root_link_pos_w", "root_link_quat_w", "root_link_vel_w", "joint_pos", "joint_vel")})
    state["episode_length_buf"] = _array(raw.episode_length_buf)
    body = {key: np.concatenate((_array(value)[:, :9], _array(value)[:, 11:]), axis=1)
            for key, value in obs.items()}
    return physics, state, body


def _optimizer_membership(alg, runtime):
    members = {id(parameter) for group in alg.optimizer.param_groups for parameter in group["params"]}
    require(not members & {id(p) for p in runtime.encoder.parameters()}, "fixed E entered optimizer")
    require(not members & {id(p) for p in alg.source_teacher.parameters()}, "source teacher entered optimizer")
    require(all(not p.requires_grad for p in runtime.encoder.parameters()) and not runtime.encoder.training,
        "fixed E is not frozen/eval")
    require(all(not p.requires_grad for p in alg.source_teacher.parameters()) and not alg.source_teacher.training,
        "source teacher is not frozen/eval")


def _source_components(loaded, source_id):
    rows = [row for row in loaded["sources"] if row["source_id"] == source_id]
    require(len(rows) == 1, "source is outside locked cohort")
    source = rows[0]
    if loaded["job"].get("scope") == "BENCHMARK_NOT_SOURCE":
        return source, loaded["job"]["seed_schedule"], Path(loaded["job"]["output"]).resolve()
    seeds = next(row for row in loaded["protocol"]["paired_training"]["per_source_seed_schedule"]
                 if row["source_seed"] == source["seed"])
    folder = Path(loaded["job"]["output_root"]).resolve() / f"{source_id}_seed{source['seed']}"
    return source, seeds, folder


def _build_initialized(loaded, source_id, cell_id, folder, device, template=None):
    np, torch = _native()
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    source, seeds, _ = _source_components(loaded, source_id)
    _seed(seeds["ppo_seed"], np, torch)
    cfg, agent, env_hash, agent_hash = _native_configs(loaded, seeds, cell_id)
    class AlignedEnvironment(ManagerBasedRlEnv):
        def load_managers(self):
            _seed(seeds["ppo_seed"], np, torch)
            return super().load_managers()
    raw = AlignedEnvironment(cfg=cfg, device=device)
    env = RslRlVecEnvWrapper(raw, clip_actions=agent["clip_actions"])
    try:
        _seed(seeds["critic_seed"], np, torch)
        runner = MjlabOnPolicyRunner(env, deepcopy(agent), str(folder), device=device)
        saved = torch.load(source["checkpoint_path"], map_location="cpu", weights_only=False)
        require(saved["iter"] == 9900, "source checkpoint iteration is not completed 9901-update final")
        require(saved["actor_state_dict"]["mlp.0.weight"].shape[1] == 98
            and saved["critic_state_dict"]["mlp.0.weight"].shape[1] == 113, "source actor/critic architecture changed")
        # Deliberately bypass Runner.load: source env counters/RNG/critic/Adam are not adaptation state.
        runner.alg.load({"actor_state_dict": saved["actor_state_dict"]}, {"actor": True}, strict=True)
        if template is not None:
            runner.alg.critic.load_state_dict(template["critic_state_dict"], strict=True)
        require(not runner.alg.optimizer.state, "adaptation Adam is not empty")
        runner.current_learning_iteration, raw.common_step_counter = 0, 0
        runtime = _online(raw, str(FIXED_E_PATH))
        _optimizer_membership(runner.alg, runtime)
        obs = env.get_observations()
        require(tuple(obs["actor"].shape) == (raw.num_envs, 98)
            and tuple(obs["critic"].shape) == (raw.num_envs, 113), "adaptation observations must remain 98/113")
        physics, state, body = _startup_arrays(raw, obs)
        identity = terrain_tile_identity(raw)
        if loaded["job"].get("scope") != "BENCHMARK_NOT_SOURCE":
            require(identity["tile_sha256"] == loaded["map_lock"]["packs"]["training"]["tile_sha256"],
                "generated training tile physical hash differs from pre-outcome map lock")
        _seed(seeds["rollout_seed"], np, torch)
        rng = _rng(np, torch)
        if template is not None:
            require(_state_hash(rng) == template["rng_sha256"], "initial rollout RNG differs from template")
            _restore_rng(template["rng"], np, torch)
        actor_state, critic_state = _cpu_state(runner.alg.actor), _cpu_state(runner.alg.critic)
        actor_normalizer, critic_normalizer = _normalizer(actor_state), _normalizer(critic_state)
        require("obs_normalizer.count" in critic_normalizer
            and float(critic_normalizer["obs_normalizer.count"]) == 0., "fresh critic normalizer count is not zero")
        receipt = dict(cell_id=cell_id, source_id=source_id, ppo_seed=seeds["ppo_seed"],
            source_sha256=source["checkpoint_sha256"], source_actor_sha256=_state_hash(saved["actor_state_dict"]),
            initial_actor_sha256=_state_hash(actor_state), source_normalizer_sha256=_state_hash(_normalizer(saved["actor_state_dict"])),
            initial_actor_normalizer_sha256=_state_hash(actor_normalizer), teacher_sha256=_state_hash(runner.alg.source_teacher.state_dict()),
            teacher_normalizer_sha256=_state_hash(_normalizer(runner.alg.source_teacher.state_dict())),
            initial_critic_sha256=_state_hash(critic_state), initial_critic_normalizer_sha256=_state_hash(critic_normalizer),
            initial_optimizer_sha256=_state_hash(runner.alg.optimizer.state_dict()), initial_rng_sha256=_state_hash(rng),
            body_observation_sha256=_state_hash(body), initial_state_sha256=_state_hash(state), physics_sha256=_state_hash(physics),
            common_environment_sha256=env_hash, common_agent_sha256=agent_hash, fixed_e_sha256=FIXED_E_SHA256,
            optimizer_state_entries=0, source_critic_loaded=False, source_optimizer_loaded=False, source_rng_loaded=False,
            fresh_critic=True, teacher_frozen=True, encoder_frozen=True, encoder_in_optimizer=False, teacher_in_optimizer=False,
            anchor_coefficient=.1, training_transitions=0, critic_normalizer_count=0, relative_iteration=0, common_step_counter=0)
        payload = dict(actor_state_dict=actor_state, critic_state_dict=critic_state,
            optimizer_state_dict=runner.alg.optimizer.state_dict(), rng=rng, rng_sha256=_state_hash(rng),
            teacher_state_dict=_cpu_state(runner.alg.source_teacher), encoder_state_sha256=_state_hash(runtime.encoder.state_dict()))
        return dict(env=env, raw=raw, runner=runner, runtime=runtime, cfg=cfg, agent=agent, receipt=receipt,
            payload=payload, physics=physics, state=state, body=body, tile_identity=identity, np=np, torch=torch)
    except BaseException:
        env.close()
        raise


def initialize_source(loaded, source_id, device):
    from scripts.g1_claim_confirmation_20261126.paired import validate_initialization_pairing
    source, _, root = _source_components(loaded, source_id)
    output = root / "initialization"
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema="g1.claim.paired_initialization.v2", status="RUNNING", source_id=source_id,
        source_checkpoint_sha256=source["checkpoint_sha256"], job_sha256=loaded["job_sha256"],
        overall_protocol_sha256=loaded["job"]["overall_protocol_sha256"], started_at=now(),
        training_transitions=0, receipts={}, template=None)
    write_json(output / "manifest.json", manifest)
    template = None
    try:
        for cell_id in ARMS:
            arm_dir = output / cell_id
            arm_dir.mkdir()
            built = _build_initialized(loaded, source_id, cell_id, arm_dir, device, template)
            try:
                np, torch = built["np"], built["torch"]
                if template is None:
                    template = built["payload"]
                    path = output / "fresh_template.pt"
                    torch.save(template, path)
                    manifest["template"] = dict(path=str(path), sha256=sha256(path))
                np.savez_compressed(arm_dir / "startup_physics.npz", **built["physics"])
                np.savez_compressed(arm_dir / "initial_state.npz", **built["state"])
                np.savez_compressed(arm_dir / "initial_body_observation.npz", **built["body"])
                torch.save(built["payload"], arm_dir / "initial_state.pt")
                receipt_path = arm_dir / "receipt.json"
                write_json(receipt_path, built["receipt"])
                write_json(arm_dir / "environment.json", canonical(asdict(built["cfg"])))
                write_json(arm_dir / "agent.json", canonical(built["agent"]))
                write_json(arm_dir / "tile_identity.json", built["tile_identity"])
                manifest["receipts"][cell_id] = dict(path=str(receipt_path), sha256=sha256(receipt_path))
                write_json(output / "manifest.json", manifest)
            finally:
                built["env"].close()
                del built
        receipts = [verified_json(entry["path"], entry["sha256"], "initialization receipt")
                    for entry in manifest["receipts"].values()]
        manifest["pairing_gate"] = validate_initialization_pairing(receipts)
        manifest.update(status="PASS", ended_at=now(), training_transitions=0)
    except BaseException as error:
        manifest.update(status="FAILED", ended_at=now(), error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        write_json(output / "manifest.json", manifest)
    return manifest


def _load_initialization(loaded, source_id):
    from scripts.g1_claim_confirmation_20261126.paired import validate_initialization_pairing
    source, _, root = _source_components(loaded, source_id)
    path = root / "initialization/manifest.json"
    require(path.is_file(), "all-four-arm initialization manifest missing; run initialize first")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    require(manifest.get("status") == "PASS" and manifest.get("training_transitions") == 0
        and manifest.get("source_id") == source_id
        and manifest.get("source_checkpoint_sha256") == source["checkpoint_sha256"]
        and manifest.get("job_sha256") == loaded["job_sha256"]
        and manifest.get("overall_protocol_sha256") == loaded["job"]["overall_protocol_sha256"],
        "initialization manifest is not PASS for this locked source/job")
    require(set(manifest["receipts"]) == set(ARMS), "initialization requires all four arm receipts")
    receipts = {cell: verified_json(entry["path"], entry["sha256"], "initialization receipt")
                for cell, entry in manifest["receipts"].items()}
    validate_initialization_pairing(list(receipts.values()))
    template = manifest["template"]
    require(Path(template["path"]).is_file() and sha256(template["path"]) == template["sha256"],
        "fresh initialization template hash changed")
    return manifest, receipts


def _contact_boundary(raw):
    import numpy as np
    data = raw.sim.wp_data
    count = int(_array(data.nacon)[0])
    nefc = _array(data.nefc)
    require(0 <= count < data.contact.geom.shape[0] and int(nefc.max()) < 1500,
        "native contact/constraint capacity saturated; refusing truncation")
    return dict(nacon=np.asarray(count), nefc=nefc,
        **{key: _array(getattr(data.contact, key))[:count] for key in
           ("geom", "worldid", "pos", "dist", "includemargin", "efc_address")})


def _capacity_guard(raw):
    data = raw.sim.wp_data
    count = int(_array(data.nacon)[0])
    require(0 <= count < data.contact.geom.shape[0] and int(_array(data.nefc).max()) < 1500,
        "native contact/constraint capacity saturated; refusing truncation")


def assigned_contact_exposure(contacts, *, feet, terrain, assigned, bounds):
    """Count active foot-terrain contacts and those inside each assigned tile."""
    total, interior = [0] * len(assigned), [0] * len(assigned)
    require(len(bounds) == len(assigned) and all(len(row) == 4 for row in bounds), "invalid assigned contact bounds")
    selected = []
    for index, (geoms, world, point, distance, margin, address) in enumerate(zip(
            contacts["geom"], contacts["worldid"], contacts["pos"], contacts["dist"],
            contacts["includemargin"], contacts["efc_address"], strict=True)):
        require(len(geoms) == 2 and len(point) == 3 and hasattr(address, "__iter__") and len(address) > 0,
            "native contact requires geom2/pos3/vector constraint addresses")
        require(all(math.isfinite(float(value)) for value in (*geoms, world, *point, distance, margin, *address)),
            "nonfinite native contact telemetry")
        world, left, right = int(world), int(geoms[0]), int(geoms[1])
        require(0 <= world < len(assigned), "native contact world outside training worlds")
        ground = right if left in feet and right in terrain else left if right in feet and left in terrain else None
        if ground is None or distance >= margin or not any(int(value) >= 0 for value in address):
            continue
        total[world] += 1
        selected.append(index)
        xmin, xmax, ymin, ymax = bounds[world]
        if ground == assigned[world] and xmin < point[0] < xmax and ymin < point[1] < ymax:
            interior[world] += 1
    return dict(foot_terrain_total=total, assigned_interior_total=interior, selected_indices=selected)


def _contact_assignment(raw, tile_identity):
    import numpy as np
    model = raw.sim.mj_model
    feet = {index for index in range(model.ngeom) if any((model.geom(index).name or "").split("/")[-1] ==
        f"{side}_foot{foot}_collision" for side in ("left", "right") for foot in range(1, 8))}
    require(len(feet) == 14, "native fourteen foot contact geometries missing")
    terrain = {int(value) for value in raw.scene.terrain.indexing.geom_ids.tolist()}
    origins = _array(raw.scene.env_origins)
    assigned, bounds = [], []
    for origin in origins:
        matches = [tile for tile in tile_identity["tiles"] if np.allclose(tile["position"][:2], origin[:2], atol=1e-5, rtol=0)]
        require(len(matches) == 1, "world origin does not match exactly one physical hfield")
        tile = matches[0]
        x, y = tile["position"][:2]
        sx, sy = model.hfield_size[tile["hfield_id"], :2]
        assigned.append(tile["geom_id"])
        bounds.append([float(x - sx + .25), float(x + sx - .25), float(y - sy + .25), float(y + sy - .25)])
    return dict(feet=feet, terrain=terrain, assigned=assigned, bounds=bounds, origins=origins.tolist(),
        mapping="world index i -> tile row=(i%8)//4, column=(i%8)%4")


def train_cell(loaded, source_id, cell_id, device):
    # This check must precede imports of NumPy, Torch, Warp or mjlab.
    initial, receipts = _load_initialization(loaded, source_id)
    source, _, root = _source_components(loaded, source_id)
    output = root / "training" / cell_id
    output.mkdir(parents=True, exist_ok=False)
    controls, budget = loaded["job"]["runtime_controls"], loaded["protocol"]["paired_training"]
    record = dict(schema="g1.claim.paired_adaptation_run.v2", status="RUNNING", source_id=source_id,
        source_seed=source["seed"], cell_id=cell_id, method=ARMS[cell_id][0], period=ARMS[cell_id][1],
        job_sha256=loaded["job_sha256"], overall_protocol_sha256=loaded["job"]["overall_protocol_sha256"],
        cohort_sha256=loaded["job"]["cohort_sha256"], map_lock_sha256=loaded["job"]["map_lock_sha256"],
        initialization_manifest_sha256=sha256(root / "initialization/manifest.json"),
        source_checkpoint_sha256=source["checkpoint_sha256"], fixed_e_sha256=FIXED_E_SHA256,
        planned_updates=budget["updates_per_cell"], planned_transitions=budget["transitions_per_cell"],
        completed_updates=0, collected_transitions=0, native_minibatches=0, finite_checks="PASS", missing_updates=[],
        training_started=False, started_at=now(), checkpoints={}, failures=[], runtime_controls=controls,
        code_sha256=loaded["job"]["code_sha256"], device=device, argv=sys.argv)
    write_json(output / "manifest.json", record)
    built, start = None, time.perf_counter()
    try:
        require(shutil.disk_usage(output).free >= 10 * 1024**3, "disk below locked 10 GiB floor")
        np, torch = _native()
        template = torch.load(initial["template"]["path"], map_location="cpu", weights_only=False)
        built = _build_initialized(loaded, source_id, cell_id, output, device, template)
        require(built["receipt"] == receipts[cell_id], "rebuilt initialization differs from four-arm reviewed receipt")
        runner, env, raw, runtime = built["runner"], built["env"], built["raw"], built["runtime"]
        assignment = _contact_assignment(raw, built["tile_identity"])
        write_json(output / "assigned_terrain.json", canonical({key: value for key, value in assignment.items()
            if key not in ("feet", "terrain")}))
        record.update(foot_terrain_contact_total=0, assigned_contact_interior_total=0, exposure_boundary_samples=0)
        encoder_before, teacher_before = _state_hash(runtime.encoder.state_dict()), _state_hash(runner.alg.source_teacher.state_dict())
        write_json(output / "initialization_receipt.json", built["receipt"])
        write_json(output / "environment.json", canonical(asdict(built["cfg"])))
        write_json(output / "agent.json", canonical(built["agent"]))
        def budget_guard():
            require(time.perf_counter() - start <= controls["wall_cap_seconds"], "PAIRED_CELL_WALL_TIME_LIMIT")
            require(shutil.disk_usage(output).free >= 10 * 1024**3, "disk below locked 10 GiB floor")
        native_step = env.step
        def step(action):
            budget_guard()
            _state_hash(action)
            command = raw.command_manager.get_command("twist")
            require(bool(((command[:, 0] >= .3 - 1e-6) & (command[:, 0] <= .8 + 1e-6)
                & (command[:, 1:].abs().amax(dim=1) < 1e-6)).all()), "training command left locked forward domain")
            record["step_in_flight"] = True
            result = native_step(action)
            record["collected_transitions"] += raw.num_envs
            record["step_in_flight"] = False
            _state_hash(result[0]); _state_hash(result[1])
            _capacity_guard(raw)
            return result
        env.step = step
        def checkpoint(completed, *, failure=False):
            from mjlab.rl import MjlabOnPolicyRunner
            require(_state_hash(runtime.encoder.state_dict()) == encoder_before
                and _state_hash(runner.alg.source_teacher.state_dict()) == teacher_before, "frozen E/source teacher changed")
            path = output / ("partial_model.pt" if failure else f"model_{completed}.pt")
            previous_iteration = runner.current_learning_iteration
            # update() is called before native Runner assigns this iteration.
            # Point zero is an untrained checkpoint; iter=-1 encodes zero updates.
            runner.current_learning_iteration = completed - 1
            try:
                MjlabOnPolicyRunner.save(runner, str(path), infos=dict(paired_state=dict(
                    completed_updates=completed, collected_transitions=record["collected_transitions"],
                    job_sha256=loaded["job_sha256"], source_id=source_id, cell_id=cell_id,
                    learning_rate=runner.alg.learning_rate, rng=_rng(np, torch))))
            finally:
                runner.current_learning_iteration = previous_iteration
            if not failure:
                validate_checkpoint_progress(torch.load(path, map_location="cpu", weights_only=False),
                    completed=completed, num_envs=raw.num_envs)
            result = dict(path=str(path), sha256=sha256(path), completed_updates=completed,
                collected_transitions=record["collected_transitions"])
            if not failure:
                policy = output / f"policy_{completed}.onnx"
                runner.export_policy_to_onnx(str(output), filename=policy.name)
                result.update(policy=str(policy), policy_sha256=sha256(policy))
                record["checkpoints"][str(completed)] = result
            else:
                record["failure_checkpoint"] = result
            write_json(output / "manifest.json", record)
        native_update = runner.alg.update
        def update():
            budget_guard()
            expected_update = record["completed_updates"] + 1
            require(record["collected_transitions"] == expected_update * raw.num_envs * 24, "rollout transition budget drift")
            trace = []
            native_optimizer_step = runner.alg.optimizer.step
            def optimizer_step(*args, **kwargs):
                _state_hash(runner.alg.actor.state_dict()); _state_hash(runner.alg.critic.state_dict())
                gradient_square = 0.
                for model in (runner.alg.actor, runner.alg.critic):
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            require(bool(torch.isfinite(parameter.grad).all()), "nonfinite PPO gradient")
                            gradient_square += float(parameter.grad.detach().square().sum())
                require(runner.alg.last_source_kl, "missing source KL minibatch trace")
                trace.append(dict(index=len(trace), lr=float(runner.alg.optimizer.param_groups[0]["lr"]),
                    gradient_norm=math.sqrt(gradient_square), source_kl=dict(runner.alg.last_source_kl[-1])))
                return native_optimizer_step(*args, **kwargs)
            runner.alg.optimizer.step = optimizer_step
            before, update_start = runner.alg.learning_rate, time.perf_counter()
            try:
                losses = native_update()
            finally:
                runner.alg.optimizer.step = native_optimizer_step
            validate_update_trace(trace, losses)
            require(len(runner.alg.last_source_kl) == 20, "native source KL minibatch count differs")
            _state_hash(runner.alg.actor.state_dict()); _state_hash(runner.alg.critic.state_dict())
            _state_hash(runner.alg.optimizer.state_dict())
            require(all(float(state["step"]) == expected_update * 20 for state in runner.alg.optimizer.state.values()),
                "fresh Adam step count differs from 20 minibatches per update")
            _optimizer_membership(runner.alg, runtime)
            contact = _contact_boundary(raw)
            exposure = assigned_contact_exposure(contact, feet=assignment["feet"], terrain=assignment["terrain"],
                assigned=assignment["assigned"], bounds=assignment["bounds"])
            contact_path = output / f"contacts_boundary_{expected_update}.npz"
            np.savez_compressed(contact_path, **contact,
                foot_terrain_total=np.asarray(exposure["foot_terrain_total"]),
                assigned_interior_total=np.asarray(exposure["assigned_interior_total"]))
            record["foot_terrain_contact_total"] += sum(exposure["foot_terrain_total"])
            record["assigned_contact_interior_total"] += sum(exposure["assigned_interior_total"])
            record["exposure_boundary_samples"] += 1
            record.update(completed_updates=expected_update, native_minibatches=expected_update * 20)
            row = dict(update=expected_update, transitions=record["collected_transitions"],
                minibatches=trace, losses=losses, learning_rate_before=before, learning_rate_after=runner.alg.learning_rate,
                update_seconds=time.perf_counter() - update_start, elapsed_seconds=time.perf_counter() - start,
                contacts_boundary_path=contact_path.name, contacts_boundary_sha256=sha256(contact_path),
                finite=True, missing=False)
            with (output / "updates.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            write_json(output / "progress.json", dict(completed_updates=expected_update,
                collected_transitions=record["collected_transitions"], native_minibatches=record["native_minibatches"],
                learning_rate=runner.alg.learning_rate, elapsed_seconds=time.perf_counter() - start))
            if expected_update % controls["checkpoint_interval"] == 0 or expected_update == budget["updates_per_cell"]:
                checkpoint(expected_update)
            return losses
        runner.alg.update = update
        runner.save = lambda *args, **kwargs: None  # explicit relative-update checkpoints above
        checkpoint(0)
        _restore_rng(template["rng"], np, torch)
        record["training_started"] = True
        write_json(output / "manifest.json", record)
        runner.learn(num_learning_iterations=budget["updates_per_cell"], init_at_random_ep_len=False)
        require(record["completed_updates"] == budget["updates_per_cell"]
            and record["collected_transitions"] == budget["transitions_per_cell"]
            and record["native_minibatches"] == budget["updates_per_cell"] * 20, "incomplete paired training budget")
        require(record["assigned_contact_interior_total"] > 0, "training boundary samples never contact assigned rough tile interior")
        load_locked_job(loaded["job_path"], loaded["job_sha256"])
        record.update(status="COMPLETED", ended_at=now(), elapsed_seconds=time.perf_counter() - start,
            encoder_frozen=True, teacher_frozen=True, final_checkpoint=record["checkpoints"]["752"])
    except BaseException as error:
        record.update(status="PARTIAL" if "WALL_TIME_LIMIT" in str(error) else "FAILED", ended_at=now(),
            elapsed_seconds=time.perf_counter() - start, error=repr(error), traceback=traceback.format_exc(),
            missing_updates=list(range(record["completed_updates"] + 1, budget["updates_per_cell"] + 1)))
        if "nonfinite" in str(error).lower():
            record["finite_checks"] = "FAILED"
        record["failures"].append(dict(at=now(), error=repr(error), completed_updates=record["completed_updates"],
            collected_transitions=record["collected_transitions"]))
        if built is not None:
            try:
                checkpoint(record["completed_updates"], failure=True)
            except BaseException as save_error:
                record["failure_checkpoint_error"] = repr(save_error)
        raise
    finally:
        write_json(output / "manifest.json", record)
        if built is not None:
            built["env"].close()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check-job", "initialize", "train"))
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--job-sha256", required=True)
    parser.add_argument("--source-id")
    parser.add_argument("--cell-id", choices=tuple(ARMS))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    try:
        loaded = load_locked_job(args.job, args.job_sha256)
        if args.stage == "check-job":
            print(json.dumps({key: loaded[key] for key in ("status", "job_sha256", "cell_count",
                "training_transitions_per_cell", "training_started")}))
        else:
            require(args.source_id in loaded["job"]["source_ids"], "explicit locked --source-id required")
            if args.stage == "initialize":
                initialize_source(loaded, args.source_id, args.device)
            else:
                require(args.cell_id in ARMS, "explicit --cell-id required")
                train_cell(loaded, args.source_id, args.cell_id, args.device)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
