"""Two-update native capacity test; permanently BENCHMARK_NOT_SOURCE.

The mature historical actor is an engineering loading asset only. This entry
does not read or forge source-cohort quality PASS and cannot produce formal
paired initialization. It shares the formal native environment/runner builder.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import traceback

from scripts.g1_claim_confirmation_20261126 import paired_runtime as paired

ROOT = paired.ROOT
sha256, write_json = paired.sha256, paired.write_json
HISTORICAL = ROOT / "logs/rsl_rl/g1_velocity/2026-08-10_09-35-45_baseline_full/model_9900.pt"
HISTORICAL_SHA256 = "949fae33632b9a3592e6346a6155eea059ee2fd39487207a0a0cea5d35edd8b4"
BENCHMARK_CODE = "scripts/g1_claim_confirmation_20261126/paired_benchmark.py"


def build_job(overall_path, overall_sha256, output):
    paired.validate_overall(paired.verified_json(overall_path, overall_sha256, "benchmark overall protocol"))
    paired.require(HISTORICAL.is_file() and sha256(HISTORICAL) == HISTORICAL_SHA256,
        "mature historical engineering actor hash differs")
    return dict(schema="g1.claim.paired_engineering_job.v1", status="LOCKED", scope="BENCHMARK_NOT_SOURCE",
        source_eligible=False, confirmatory_eligible=False,
        overall_protocol_path=str(Path(overall_path).resolve()), overall_protocol_sha256=overall_sha256,
        source_asset=dict(path=str(HISTORICAL.resolve()), sha256=HISTORICAL_SHA256,
            use="engineering loading asset only; not an independent source or eligible paired input"),
        budget=dict(updates=2, num_envs=64, steps=24, transitions=3072),
        runtime_controls=dict(learning_rate=1e-5, checkpoint_interval=50, wall_cap_seconds=600,
            init_at_random_ep_len=False),
        seed_schedule=dict(ppo_seed=20293701, critic_seed=20293702, rollout_seed=20293703),
        output=str(Path(output).resolve()),
        code_sha256={name: sha256(ROOT / name) for name in (*paired.REQUIRED_CODE_ASSETS, BENCHMARK_CODE)},
        fixed_e_sha256=paired.FIXED_E_SHA256, phase_arm="phasor",
        scientific_interpretation="Capacity, finite values, initialization and export only; no efficacy/source evidence")


def load_job(path, expected_sha256):
    job = paired.verified_json(path, expected_sha256, "paired benchmark job")
    paired.require(job.get("schema") == "g1.claim.paired_engineering_job.v1" and job.get("status") == "LOCKED"
        and job.get("scope") == "BENCHMARK_NOT_SOURCE" and job.get("source_eligible") is False
        and job.get("confirmatory_eligible") is False, "wrong benchmark scope/eligibility")
    expected = build_job(job["overall_protocol_path"], job["overall_protocol_sha256"], job["output"])
    paired.require(job == expected, "benchmark job budget/code/asset identity differs from locked engineering contract")
    protocol = paired.validate_overall(paired.verified_json(job["overall_protocol_path"],
        job["overall_protocol_sha256"], "benchmark overall protocol"))
    return dict(job=job, protocol=protocol, job_path=str(Path(path).resolve()), job_sha256=expected_sha256,
        sources=[dict(source_id="engineering_historical_source9900", seed=None,
            checkpoint_path=job["source_asset"]["path"], checkpoint_sha256=job["source_asset"]["sha256"])])


def begin_cuda_measurement(torch, device):
    """Initialize this process's selected device before allocator-stat APIs."""
    initialized_before = torch.cuda.is_initialized()
    target = torch.device(device)
    paired.require(target.type == "cuda" and torch.cuda.is_available(), "CUDA engineering device unavailable")
    torch.cuda.set_device(target)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(target)
    return dict(cuda_initialized_before=initialized_before, cuda_initialized_after=torch.cuda.is_initialized(),
        cuda_device=str(target), cuda_free_total_before_bytes=list(torch.cuda.mem_get_info(target)))


def cuda_measurement_result(torch, device):
    """Capture even when native environment construction raised/OOMed."""
    if not torch.cuda.is_initialized():
        return dict(cuda_statistics_error="CUDA_NOT_INITIALIZED")
    try:
        return dict(cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
            cuda_free_total_after_bytes=list(torch.cuda.mem_get_info(device)))
    except BaseException as error:
        # Diagnostics must not mask the original construction exception.
        return dict(cuda_statistics_error=repr(error))


def run(loaded, device="cuda:0"):
    job = loaded["job"]
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=False)
    record = dict(schema="g1.claim.paired_engineering_run.v1", status="RUNNING", scope="BENCHMARK_NOT_SOURCE",
        source_eligible=False, confirmatory_eligible=False, job_sha256=loaded["job_sha256"],
        source_asset=job["source_asset"], planned_budget=job["budget"], completed_updates=0,
        collected_transitions=0, minibatches=0, started_at=paired.now(), device=device,
        scientific_interpretation=job["scientific_interpretation"], failures=[])
    write_json(output / "manifest.json", record)
    built, torch, start = None, None, time.perf_counter()
    try:
        np, torch = paired._native()
        if device.startswith("cuda"):
            record.update(begin_cuda_measurement(torch, device))
        built = paired._build_initialized(loaded, "engineering_historical_source9900", "phasor", output, device)
        raw, env, runner, runtime = built["raw"], built["env"], built["runner"], built["runtime"]
        write_json(output / "initialization_receipt.json", built["receipt"])
        write_json(output / "environment.json", paired.canonical(asdict(built["cfg"])))
        write_json(output / "agent.json", paired.canonical(built["agent"]))
        write_json(output / "tile_identity.json", built["tile_identity"])
        assignment = paired._contact_assignment(raw, built["tile_identity"])
        write_json(output / "assigned_terrain.json", paired.canonical({key: value for key, value in assignment.items()
            if key not in ("feet", "terrain")}))
        np.savez_compressed(output / "startup_physics.npz", **built["physics"])
        np.savez_compressed(output / "initial_state.npz", **built["state"])
        record["initialization_seconds"] = time.perf_counter() - start
        teacher_hash = paired._state_hash(runner.alg.source_teacher.state_dict())
        encoder_hash = paired._state_hash(runtime.encoder.state_dict())
        native_step = env.step
        def step(action):
            paired.require(time.perf_counter() - start <= job["runtime_controls"]["wall_cap_seconds"],
                "BENCHMARK_WALL_TIME_LIMIT")
            paired._state_hash(action)
            result = native_step(action)
            record["collected_transitions"] += raw.num_envs
            paired._state_hash(result[0]); paired._state_hash(result[1])
            paired._capacity_guard(raw)
            return result
        env.step = step
        native_update = runner.alg.update
        def update():
            native_optimizer_step = runner.alg.optimizer.step
            trace, update_start = [], time.perf_counter()
            def optimizer_step(*args, **kwargs):
                gradient_square = 0.
                for model in (runner.alg.actor, runner.alg.critic):
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            paired.require(bool(torch.isfinite(parameter.grad).all()), "nonfinite engineering gradient")
                            gradient_square += float(parameter.grad.detach().square().sum())
                trace.append(dict(index=len(trace), lr=float(runner.alg.optimizer.param_groups[0]["lr"]),
                    gradient_norm=math.sqrt(gradient_square), source_kl=dict(runner.alg.last_source_kl[-1])))
                return native_optimizer_step(*args, **kwargs)
            runner.alg.optimizer.step = optimizer_step
            try:
                losses = native_update()
            finally:
                runner.alg.optimizer.step = native_optimizer_step
            paired.validate_update_trace(trace, losses)
            record["completed_updates"] += 1
            record["minibatches"] += len(trace)
            paired.require(record["collected_transitions"] == record["completed_updates"] * 64 * 24,
                "engineering rollout/update budget drift")
            contacts = paired._contact_boundary(raw)
            exposure = paired.assigned_contact_exposure(contacts, feet=assignment["feet"], terrain=assignment["terrain"],
                assigned=assignment["assigned"], bounds=assignment["bounds"])
            path = output / f"contacts_boundary_{record['completed_updates']}.npz"
            np.savez_compressed(path, **contacts,
                foot_terrain_total=np.asarray(exposure["foot_terrain_total"]),
                assigned_interior_total=np.asarray(exposure["assigned_interior_total"]))
            row = dict(update=record["completed_updates"], transitions=record["collected_transitions"],
                losses=losses, minibatches=trace, update_seconds=time.perf_counter() - update_start,
                contacts_path=path.name, contacts_sha256=sha256(path),
                assigned_interior_contacts=sum(exposure["assigned_interior_total"]))
            with (output / "updates.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            write_json(output / "manifest.json", record)
            return losses
        runner.alg.update = update
        runner.save = lambda *args, **kwargs: None
        runner.learn(num_learning_iterations=2, init_at_random_ep_len=False)
        paired.require(record["completed_updates"] == 2 and record["collected_transitions"] == 3072
            and record["minibatches"] == 40, "incomplete engineering budget")
        paired.require(teacher_hash == paired._state_hash(runner.alg.source_teacher.state_dict())
            and encoder_hash == paired._state_hash(runtime.encoder.state_dict()), "engineering frozen model changed")
        from mjlab.rl import MjlabOnPolicyRunner
        checkpoint = output / "engineering_model_2.pt"
        MjlabOnPolicyRunner.save(runner, str(checkpoint), infos=dict(benchmark_not_source=True, job_sha256=loaded["job_sha256"]))
        runner.export_policy_to_onnx(str(output), filename="engineering_policy_2.onnx")
        record.update(status="COMPLETED", checkpoint_path=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
            policy_path=str(output / "engineering_policy_2.onnx"), policy_sha256=sha256(output / "engineering_policy_2.onnx"),
            source_teacher_frozen=True, encoder_frozen=True)
    except BaseException as error:
        record.update(status="FAILED", error=repr(error), traceback=traceback.format_exc())
        record["failures"].append(dict(at=paired.now(), error=repr(error)))
        if built is not None:
            try:
                built["torch"].save(dict(algorithm=built["runner"].alg.save(), rng=paired._rng(built["np"], built["torch"])),
                    output / "engineering_failure_state.pt")
            except BaseException as save_error:
                record["failure_state_error"] = repr(save_error)
        raise
    finally:
        record.update(ended_at=paired.now(), elapsed_seconds=time.perf_counter() - start)
        if torch is not None and device.startswith("cuda"):
            record.update(cuda_measurement_result(torch, device))
        if built is not None:
            built["env"].close()
        write_json(output / "manifest.json", record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check-job", "run"))
    parser.add_argument("--overall-protocol", type=Path)
    parser.add_argument("--overall-protocol-sha256")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--job-sha256")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    try:
        if args.stage == "prepare":
            paired.require(args.overall_protocol is not None and args.overall_protocol_sha256 and args.output is not None,
                "prepare requires explicit overall protocol/hash and new output")
            paired.require(not args.job.exists(), "preserve existing engineering job")
            write_json(args.job, build_job(args.overall_protocol, args.overall_protocol_sha256, args.output))
            print(json.dumps(dict(status="PREPARED_NOT_STARTED", job=str(args.job.resolve()), job_sha256=sha256(args.job))))
        else:
            paired.require(args.job_sha256, "explicit engineering job hash required")
            loaded = load_job(args.job, args.job_sha256)
            result = run(loaded, args.device) if args.stage == "run" else dict(status="CHECKED_NOT_STARTED", scope="BENCHMARK_NOT_SOURCE")
            print(json.dumps(result, ensure_ascii=False))
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
