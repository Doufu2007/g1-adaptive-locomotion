"""Durable serial source training and qualification for the locked v2 cohort.

The queue stops on the first failed source. It does not retry technical errors,
replace seeds, launch paid compute, or start paired adaptation automatically.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import signal
import time

ROOT = Path(__file__).resolve().parents[2]
OVERALL_SHA256 = "1f627316677f0601d84ba3b6da8f2fa5ac1d681828a2df2d6eceaa92de2af8a9"
SOURCE_PROTOCOL_SHA256 = "08f33255e913ee888b78a80072f7ab7b8d71db715f6a631ad0ef822d2d021e96"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_execution_code(quality_path, quality_sha, pipeline_path, pipeline_sha):
    expected_quality = ROOT / "scripts/g1_claim_confirmation_20261126/source_quality_v2.py"
    if Path(quality_path).resolve() != expected_quality.resolve():
        raise ValueError("quality module path differs from the module actually launched")
    if Path(pipeline_path).resolve() != Path(__file__).resolve():
        raise ValueError("wrong pipeline code identity")
    if sha256(quality_path) != quality_sha or sha256(pipeline_path) != pipeline_sha:
        raise ValueError("execution code hash changed")


def wait_owned_process(process, timeout):
    try:
        return process.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
        # The PID comes directly from our Popen, never from an external listing.
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            process.kill()
        except OSError:
            pass
        process.wait(timeout=10)
        raise RuntimeError("owned quality process tree stopped after timeout or interruption; no retry") from error


def capture_dependencies(pids):
    import psutil
    result = []
    for pid in sorted(set(pids)):
        try:
            process = psutil.Process(pid)
            result.append(dict(pid=pid, create_time=process.create_time(),
                command_sha256=hashlib.sha256(json.dumps(process.cmdline()).encode("utf-8")).hexdigest()))
        except psutil.NoSuchProcess:
            continue
    return result


def active_dependencies(records):
    import psutil
    active = []
    for row in records:
        try:
            process = psutil.Process(row["pid"])
            if process.is_running() and abs(process.create_time() - row["create_time"]) < .001:
                active.append(row["pid"])
        except psutil.NoSuchProcess:
            pass
    return active


def wait_dependencies(records, persist, *, active=active_dependencies, pause=time.sleep):
    while True:
        pids = active(records)
        persist(dict(schema="g1.claim.source_dependency_wait.v1",
            status="WAITING_FOR_EXISTING_GPU_JOBS" if pids else "GPU_DEPENDENCIES_FINISHED",
            active_dependency_pids=pids, dependencies=records, updated_at=now(), training_transitions=0))
        if not pids:
            return
        pause(10)


def run_sequence(sources, train, qualify, persist):
    state = dict(schema="g1.claim.serial_source_pipeline.v1", status="RUNNING", source_count=len(sources),
        trained_source_count=0, qualified_source_count=0, completed_sources=[], started_at=now(),
        current_source=None, current_stage=None, no_replacements=True, automatic_technical_retry=False)
    def save():
        state["updated_at"] = now()
        persist(deepcopy(state))
    save()
    try:
        for source in sources:
            state.update(current_source=source, current_stage="source_training")
            save()
            trained = train(source)
            if (trained.get("status") != "COMPLETED" or trained.get("completed_updates") != 9901
                    or trained.get("collected_transitions") != 973307904):
                state.update(status="TRAINING_FAILED", failed_training=trained, ended_at=now())
                save()
                return state
            state["trained_source_count"] += 1
            state["current_stage"] = "development_quality"
            save()
            quality = qualify(source, trained)
            if quality.get("status") != "COMPLETED":
                state.update(status="TECHNICAL_FAILURE", failed_quality=quality, ended_at=now())
                save()
                return state
            if quality.get("quality_status") != "PASS":
                state.update(status="SOURCE_QUALITY_GATE_FAILED", failed_quality=quality, ended_at=now())
                save()
                return state
            state["qualified_source_count"] += 1
            state["completed_sources"].append(source)
            save()
        state.update(status="ALL_SOURCES_QUALIFIED", current_stage="cohort_receipt", ended_at=now())
        save()
        return state
    except BaseException as error:
        state.update(status="TECHNICAL_FAILURE", error=repr(error), traceback=traceback.format_exc(), ended_at=now())
        save()
        raise


def verify_job_set(path, expected):
    if sha256(path) != expected:
        raise ValueError("job-set manifest hash changed")
    index = json.loads(Path(path).read_text(encoding="utf-8"))
    if index.get("status") != "LOCKED" or index.get("source_count") != 8 or index.get("job_count") != 8:
        raise ValueError("exactly eight locked source jobs required")
    entries = index["jobs"]
    if ([row["source_id"] for row in entries] != [f"source_{i:02d}" for i in range(1, 9)]
            or [row["seed"] for row in entries] != list(range(20262711, 20262719))):
        raise ValueError("source order/seed identity changed")
    for entry in entries:
        if sha256(entry["path"]) != entry["sha256"]:
            raise ValueError("source job file hash changed")
    return index


def finalize_receipt(state, aggregate, persist):
    try:
        result, receipt_path, receipt_sha = aggregate()
        state.update(status="COHORT_QUALITY_PASS" if result["status"] == "PASS" else "COHORT_QUALITY_FAILED",
            cohort_quality_path=str(receipt_path), cohort_quality_sha256=receipt_sha, ended_at=now())
        persist(deepcopy(state))
        return state
    except BaseException as error:
        state.update(status="COHORT_RECEIPT_FAILED", error=repr(error),
            traceback=traceback.format_exc(), ended_at=now())
        persist(deepcopy(state))
        raise


def run_actual(args):
    index = verify_job_set(args.jobs, args.jobs_sha256)
    verify_execution_code(args.quality_code, args.quality_code_sha256,
        args.pipeline_code, args.pipeline_code_sha256)
    from scripts.g1_claim_confirmation_20261126 import source_cohort_v2 as cohort
    for entry in index["jobs"]:
        job = cohort.load_job(entry["path"], entry["sha256"])
        if job["overall_protocol_sha256"] != OVERALL_SHA256 or job["protocol_sha256"] != SOURCE_PROTOCOL_SHA256:
            raise ValueError("wrong frozen source or overall protocol")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    dependencies = capture_dependencies(args.defer_until_pid)
    write_json(output / "launch.json", dict(pid=os.getpid(), started_at=now(), argv=sys.argv,
        jobs_path=str(args.jobs.resolve()), jobs_sha256=args.jobs_sha256,
        quality_code_sha256=args.quality_code_sha256, pipeline_code_sha256=args.pipeline_code_sha256,
        overall_protocol_sha256=OVERALL_SHA256, source_protocol_sha256=SOURCE_PROTOCOL_SHA256,
        existing_gpu_job_dependencies=dependencies))
    wait_dependencies(dependencies, lambda value: write_json(output / "status.json", value))
    entries = {entry["source_id"]: entry for entry in index["jobs"]}
    receipts = []
    def unchanged():
        verify_job_set(args.jobs, args.jobs_sha256)
        verify_execution_code(args.quality_code, args.quality_code_sha256,
            args.pipeline_code, args.pipeline_code_sha256)
    def train(source_id):
        unchanged()
        entry = entries[source_id]
        return cohort.run_source(entry["path"], entry["sha256"], device="cuda:0")
    def qualify(source_id, training):
        unchanged()
        entry = entries[source_id]
        training_path = Path(entry["output"]) / "source_manifest.json"
        quality_output = output / "quality" / source_id
        command = [sys.executable, "-u", "-m", "scripts.g1_claim_confirmation_20261126.source_quality_v2",
            "--stage", "run", "--training-manifest", str(training_path),
            "--training-manifest-sha256", sha256(training_path), "--protocol", index["protocol_path"],
            "--protocol-sha256", SOURCE_PROTOCOL_SHA256, "--output", str(quality_output), "--device", "cuda:0"]
        with (output / f"{source_id}_quality_supervisor.log").open("x", encoding="utf-8") as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                start_new_session=os.name != "nt")
            write_json(output / "quality_process.json", dict(pid=process.pid, argv=command, started_at=now()))
            exit_code = wait_owned_process(process, 660)
        if exit_code != 0:
            raise RuntimeError(f"{source_id} quality subprocess exit {exit_code}; no retry")
        manifest_path = quality_output / "manifest.json"
        quality = json.loads(manifest_path.read_text(encoding="utf-8"))
        if quality.get("source_id") != source_id:
            raise ValueError("quality result source identity differs")
        receipts.append(dict(training_manifest_path=str(training_path),
            quality_manifest_path=str(manifest_path), quality_result_path=str(quality_output / "quality_result.json")))
        write_json(output / "quality_entries.json", receipts)
        return quality
    state = run_sequence(list(entries), train, qualify, lambda result: write_json(output / "status.json", result))
    if state["status"] == "ALL_SOURCES_QUALIFIED":
        def aggregate():
            unchanged()
            overall_path = ROOT / "results/g1_claim_confirmation_20261126/original_claim_protocol_v3.json"
            result = cohort.aggregate_quality(receipts, overall_path, OVERALL_SHA256,
                index["protocol_path"], SOURCE_PROTOCOL_SHA256)
            receipt_path = output / "cohort_quality_v2.json"
            write_json(receipt_path, result)
            return result, receipt_path, sha256(receipt_path)
        state = finalize_receipt(state, aggregate, lambda result: write_json(output / "status.json", result))
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", required=True, type=Path)
    parser.add_argument("--jobs-sha256", required=True)
    parser.add_argument("--quality-code", required=True, type=Path)
    parser.add_argument("--quality-code-sha256", required=True)
    parser.add_argument("--pipeline-code", required=True, type=Path)
    parser.add_argument("--pipeline-code-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--defer-until-pid", action="append", type=int, default=[])
    args = parser.parse_args()
    state = run_actual(args)
    print(json.dumps(state, ensure_ascii=False, allow_nan=False))
    raise SystemExit(0 if state["status"] == "COHORT_QUALITY_PASS" else 2)


if __name__ == "__main__":
    main()
