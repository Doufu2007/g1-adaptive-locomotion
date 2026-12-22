"""Frozen source-by-map analyses for the original-claim v2 protocol.

This module consumes complete episode records, never frames as replicates.
No simulator, training code, model fitting or outcome-dependent selection runs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

CONDITIONS = ("steady", "push_y_positive_0.3", "push_y_negative_0.3",
              "push_y_positive_0.6", "push_y_negative_0.6")
CLOCK_ARMS = ("clock_055", "clock_060", "clock_070")
TEST_ARMS = ("phasor_live", "phasor_constant", "phasor_replay", "validation_selected_clock")
SOURCES = tuple(f"source_{index:02d}" for index in range(1, 9))
PROTOCOL_SHA256 = "1f627316677f0601d84ba3b6da8f2fa5ac1d681828a2df2d6eceaa92de2af8a9"
DEFAULT_BOOTSTRAP_SEED = 20262791
PERIODS = {"clock_055": .55, "clock_060": .6, "clock_070": .7}


def artifact_bytes(value):
    """The exact canonical JSON bytes used for frozen selection artifacts."""
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _digest(value, label):
    if (not isinstance(value, str) or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)):
        raise ValueError(label + " must be a lowercase SHA256 digest")
    return value


def _timestamp(value, label):
    if not isinstance(value, str):
        raise ValueError(label + " must be an explicit timezone-aware timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(label + " is not an ISO timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(label + " must include a timezone")
    return parsed.astimezone(timezone.utc)


def signflip_p(values):
    """Two-sided paired sign-flip test under source-difference sign symmetry."""
    values = np.asarray(values, dtype=float)
    if values.shape != (8,) or not np.isfinite(values).all():
        raise ValueError("exactly eight finite independent source differences required")
    signs = np.asarray(list(itertools.product((-1., 1.), repeat=8)))
    observed = abs(values.mean())
    null = np.abs((signs * values).mean(axis=1))
    return float(np.mean(null >= observed - 1e-12))


def holm(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("finite probability vector required")
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    previous = 0.
    for rank, index in enumerate(order):
        previous = max(previous, min(1., float(values[index]) * (len(values) - rank)))
        adjusted[index] = previous
    return adjusted.tolist()


def compare_matrix(matrix, *, bootstrap_replicates=10000, bootstrap_seed=DEFAULT_BOOTSTRAP_SEED):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (8, 8) or not np.isfinite(matrix).all():
        raise ValueError("complete finite eight-source by eight-map matrix required")
    if type(bootstrap_replicates) is not int or bootstrap_replicates < 100:
        raise ValueError("at least 100 bootstrap replicates required")
    rng = np.random.default_rng(bootstrap_seed)
    source_indices = rng.integers(0, 8, size=(bootstrap_replicates, 8))
    map_indices = rng.integers(0, 8, size=(bootstrap_replicates, 8))
    boot = matrix[source_indices[:, :, None], map_indices[:, None, :]].mean(axis=(1, 2))
    per_source, per_map = matrix.mean(axis=1), matrix.mean(axis=0)
    return dict(difference=float(matrix.mean()), source_by_map_difference=matrix.tolist(),
        per_source_difference=per_source.tolist(), per_map_difference=per_map.tolist(),
        independent_source_count=8, map_pack_count=8,
        source_signflip_p_two_sided=signflip_p(per_source),
        map_signflip_p_two_sided=signflip_p(per_map),
        crossed_ci95=np.quantile(boot, [.025, .975]).tolist(),
        bootstrap_replicates=bootstrap_replicates, bootstrap_seed=bootstrap_seed,
        positive_source_count=int(np.sum(per_source > 1e-12)),
        positive_map_count=int(np.sum(per_map > 1e-12)),
        inference_assumptions=["source-level sign symmetry for the exact sign-flip test",
            "exchangeable independently trained sources and independently generated map packs",
            "finite-sample percentile interval from two-way source/map bootstrap"])


def _index(rows, split, arms, maps, initials):
    expected = set(itertools.product(SOURCES, maps, initials, CONDITIONS, arms))
    indexed = {}
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"only {split} outcomes are permitted in this analysis")
        if row.get("evaluation_status") != "COMPLETED" or row.get("technical_failure") is not False:
            raise ValueError("technical failure or incomplete evaluation cannot fill a confirmatory factorial cell")
        key = (row["source_id"], row["map_seed"], row["initial_state_seed"], row["condition"], row["arm"])
        if key in indexed:
            raise ValueError("duplicate factorial cell")
        for endpoint in ("completed", "fell"):
            if type(row.get(endpoint)) is not bool:
                raise ValueError("native completed/fell endpoints must be boolean; missing data is not success")
        if row["completed"] and row["fell"]:
            raise ValueError("a native fall cannot be a completed task")
        indexed[key] = row
    if set(indexed) != expected:
        raise ValueError(f"missing or extra {split} factorial cells; expected {len(expected)}, got {len(indexed)}")
    return indexed


def select_clock(rows, *, validation_input_sha256):
    _digest(validation_input_sha256, "validation input hash")
    maps, initials = tuple(range(20281751, 20281754)), tuple(range(20281761, 20281769))
    indexed = _index(rows, "validation", CLOCK_ARMS, maps, initials)
    scores, source_policies = {}, {}
    for source in SOURCES:
        for arm in CLOCK_ARMS:
            values = [row for row in indexed.values() if row["source_id"] == source and row["arm"] == arm]
            policies = {_digest(row.get("policy_sha256"), "validation policy hash") for row in values}
            if len(policies) != 1:
                raise ValueError("validation source/clock arm used multiple policies")
            if any(row.get("clock_arm") != arm or row.get("clock_period_seconds") != PERIODS[arm] for row in values):
                raise ValueError("validation actual clock arm/period differs from its factorial label")
            source_policies[source, arm] = policies.pop()
    for arm in CLOCK_ARMS:
        values = [row for row in indexed.values() if row["arm"] == arm]
        scores[arm] = dict(completion_rate=float(np.mean([row["completed"] for row in values])),
            fall_rate=float(np.mean([row["fell"] for row in values])), episodes=len(values))
    selected = max(CLOCK_ARMS, key=lambda arm: (scores[arm]["completion_rate"],
        -scores[arm]["fall_rate"], -CLOCK_ARMS.index(arm)))
    return dict(schema="g1.claim.validation_clock_selection.v2", selected_arm=selected,
        period_seconds=PERIODS[selected],
        scores=scores, split="validation", scope="single global choice; test outcomes not consulted",
        protocol_sha256=PROTOCOL_SHA256, validation_input_sha256=validation_input_sha256,
        selected_policy_sha256_by_source={source: source_policies[source, selected] for source in SOURCES},
        created_at=datetime.now(timezone.utc).isoformat())


def validate_selection(selection, selection_sha256):
    _digest(selection_sha256, "selection hash")
    # The pure function has parsed data rather than the original file bytes.
    # Its caller must verify those bytes; the CLI does so before parsing.
    if (selection.get("schema") != "g1.claim.validation_clock_selection.v2"
            or selection.get("protocol_sha256") != PROTOCOL_SHA256 or selection.get("split") != "validation"):
        raise ValueError("clock selection does not bind the frozen validation protocol")
    arm = selection.get("selected_arm")
    if arm not in CLOCK_ARMS or selection.get("period_seconds") != PERIODS[arm]:
        raise ValueError("selected clock arm/period is inconsistent")
    _digest(selection.get("validation_input_sha256"), "validation input hash")
    policies = selection.get("selected_policy_sha256_by_source")
    if not isinstance(policies, dict) or set(policies) != set(SOURCES):
        raise ValueError("clock selection must bind one policy for each of eight sources")
    for policy in policies.values():
        _digest(policy, "selected source policy hash")
    created = _timestamp(selection.get("created_at"), "selection created_at")
    return created


def _validate_test_selection(rows, selection, selection_sha256):
    created = validate_selection(selection, selection_sha256)
    for row in rows:
        started = _timestamp(row.get("started_at"), "test started_at")
        if started <= created:
            raise ValueError("test evaluation must start after the clock selection was frozen")
        if row.get("arm") == "validation_selected_clock":
            source = row.get("source_id")
            if (row.get("clock_arm") != selection["selected_arm"]
                    or row.get("clock_period_seconds") != selection["period_seconds"]
                    or row.get("policy_sha256") != selection["selected_policy_sha256_by_source"].get(source)
                    or row.get("clock_selection_sha256") != selection_sha256):
                raise ValueError("test clock does not match the frozen validation selection policy/period/hash")


def _difference(indexed, other, endpoint, conditions):
    output = np.empty((8, 8), dtype=float)
    for i, source in enumerate(SOURCES):
        for j, terrain in enumerate(range(20281801, 20281809)):
            differences = []
            for initial in range(20281811, 20281819):
                for condition in conditions:
                    live = indexed[source, terrain, initial, condition, "phasor_live"][endpoint]
                    control = indexed[source, terrain, initial, condition, other][endpoint]
                    differences.append(int(live) - int(control))
            output[i, j] = np.mean(differences)
    return output


def _supported(result, adjusted_p=None):
    p = result["source_signflip_p_two_sided"] if adjusted_p is None else adjusted_p
    return (result["difference"] > 0 and p < .05 and result["crossed_ci95"][0] > 0
            and result["positive_map_count"] >= 6)


def analyze_test(rows, *, selection, selection_sha256, bootstrap_replicates=10000, bootstrap_seed=DEFAULT_BOOTSTRAP_SEED):
    maps, initials = tuple(range(20281801, 20281809)), tuple(range(20281811, 20281819))
    indexed = _index(rows, "test", TEST_ARMS, maps, initials)
    _validate_test_selection(rows, selection, selection_sha256)
    options = dict(bootstrap_replicates=bootstrap_replicates, bootstrap_seed=bootstrap_seed)
    primary = compare_matrix(_difference(indexed, "validation_selected_clock", "completed", CONDITIONS), **options)
    primary.update(contrast="phasor_live_minus_validation_selected_clock", endpoint="rough_task_completion",
        conditions=list(CONDITIONS), episode_count_per_arm=8 * 8 * 8 * 5, supported=_supported(primary))
    mechanism = {}
    for other in ("phasor_constant", "phasor_replay"):
        result = compare_matrix(_difference(indexed, other, "completed", CONDITIONS[1:]), **options)
        result.update(endpoint="rough_task_completion", conditions=list(CONDITIONS[1:]),
            episode_count_per_arm=8 * 8 * 8 * 4)
        mechanism["live_minus_" + other.removeprefix("phasor_")] = result
    for result, p in zip(mechanism.values(), holm([r["source_signflip_p_two_sided"] for r in mechanism.values()])):
        result.update(source_signflip_p_holm=p, supported=_supported(result, p))
    mechanism_supported = all(result["supported"] for result in mechanism.values())
    falls = {}
    for other in ("validation_selected_clock", "phasor_constant", "phasor_replay"):
        conditions = CONDITIONS if other == "validation_selected_clock" else CONDITIONS[1:]
        result = compare_matrix(_difference(indexed, other, "fell", conditions), **options)
        result.update(endpoint="native_fall", conditions=list(conditions), lower_is_better=True)
        falls["live_minus_" + other.removeprefix("phasor_")] = result
    for result, p in zip(falls.values(), holm([r["source_signflip_p_two_sided"] for r in falls.values()])):
        result["source_signflip_p_holm"] = p
    rates = {}
    for arm in TEST_ARMS:
        values = [row for row in indexed.values() if row["arm"] == arm]
        rates[arm] = dict(episodes=len(values), completion_rate=float(np.mean([r["completed"] for r in values])),
            fall_rate=float(np.mean([r["fell"] for r in values])))
    return dict(schema="g1.claim.confirmatory_analysis.v2", protocol_sha256=PROTOCOL_SHA256,
        clock_selection_sha256=selection_sha256, validation_input_sha256=selection["validation_input_sha256"],
        selected_clock_arm=selection["selected_arm"], selected_clock_period_seconds=selection["period_seconds"],
        selected_policy_sha256_by_source=dict(selection["selected_policy_sha256_by_source"]),
        selection_created_at=selection["created_at"],
        primary=primary, mechanism=dict(comparisons=mechanism, supported=mechanism_supported),
        secondary_falls=falls, arm_rates=rates, scored_episode_count=len(indexed),
        observer_tracking_gate="separate contact-reference analysis; not inferred from control outcome",
        full_claim_chain_confirmed=None,
        full_claim_chain_note="Combine with the separately locked observer-tracking endpoint before any full-chain conclusion.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select-clock", "analyze-test"))
    parser.add_argument("--rows", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    args = parser.parse_args()
    if hashlib.sha256(args.protocol.read_bytes()).hexdigest() != PROTOCOL_SHA256:
        parser.error("frozen overall protocol hash changed")
    if args.output.exists():
        parser.error("preserve previous analysis and selection artifacts")
    input_sha256 = hashlib.sha256(args.rows.read_bytes()).hexdigest()
    rows = json.loads(args.rows.read_text(encoding="utf-8"))
    if args.stage == "select-clock":
        if args.selection is not None or args.selection_sha256 is not None:
            parser.error("select-clock creates a new selection; it cannot consume another selection")
        result = select_clock(rows, validation_input_sha256=input_sha256)
    else:
        if args.selection is None or args.selection_sha256 is None:
            parser.error("analyze-test requires --selection and --selection-sha256 frozen before test")
        if hashlib.sha256(args.selection.read_bytes()).hexdigest() != args.selection_sha256:
            parser.error("frozen selection file hash changed")
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        result = analyze_test(rows, selection=selection, selection_sha256=args.selection_sha256)
        result["clock_selection_path"] = str(args.selection.resolve())
    result["input_sha256"] = input_sha256
    result["input_path"] = str(args.rows.resolve())
    result["analysis_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(artifact_bytes(result))
    print(json.dumps(dict(output=str(args.output), status="ANALYZED_COMPLETE_FACTORIAL")))


if __name__ == "__main__":
    main()
