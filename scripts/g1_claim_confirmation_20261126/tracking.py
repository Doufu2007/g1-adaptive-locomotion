"""Exploratory, offline contact-reference diagnostics on previously seen rollouts.

The native simulation contact flags are independent of the encoder input.  A
three-frame *causal* debounce emits touchdown at confirmation, never backfills,
and establishes the initial stable state without inventing a startup touchdown.
The resulting piecewise phase is an OFFLINE left-to-left contact interpolation,
not an online oracle.  Incomplete and invalid cycles remain in coverage totals.

Only calibration/live fits a fixed phase zero and right-event phase per training
seed.  Test trajectories never fit, tune or select a zero.  The primary paired
comparison uses E and a counterfactual 0.60 s clock on the SAME live body trace;
it does not compare separate policies' body trajectories as a tracking test.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import re
import subprocess
import sys
import tarfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TAU = 2. * np.pi
CLOCK_PERIOD_SECONDS = .60
DEBOUNCE_FRAMES = 3
CONTROL_DT_SECONDS = .02
RESPONSE_WINDOWS = (("pre_1s", -1., 0.), ("post_0_0.5s", 0., .5),
                    ("post_0.5_1s", .5, 1.), ("post_1_2s", 1., 2.))
SCHEDULED_PUSH_SECONDS = (5., 10.)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "results/g1_claim_confirmation_20261126/tracking"
EPISODE_RE = re.compile(
    r"(?:^|/)rollouts/(?P<split>calibration|validation|test)/"
    r"(?P<mode>live|constant|replay|clock60)_map(?P<map_id>\d+)_seed(?P<folder_seed>\d+)/"
    r"(?P<scenario>steady|push03|push06)_train(?P<train_seed>\d+)_eval(?P<eval_seed>\d+)\.npz$"
)
SCOPE = {
    "exploratory": True,
    "previously_seen_old_trajectories": True,
    "new_training_or_simulation": False,
    "primary": "E versus calibrated clock60 on identical live-policy body time series",
    "other_modes": "secondary phase-input diagnostics, not independent encoder tests",
    "reference": "offline native-contact left-left interpolation; not online ground truth",
    "contact_independence": "native simulation sensor contact, not E phase or E input reconstruction",
    "cycle_coverage_is_walking_completion": False,
    "selection_or_confirmatory_claim": False,
}


def _finite(value, name):
    array = np.asarray(value)
    if not np.isfinite(array).all():
        raise ValueError(f"nonfinite {name}")
    return array


def _time(value):
    time = _finite(value, "time").astype(np.float64)
    if time.ndim != 1 or len(time) < 1 or np.any(np.diff(time) <= 0):
        raise ValueError("time must be a nonempty strictly increasing vector")
    return time


def _wrap(value):
    return np.arctan2(np.sin(value), np.cos(value))


def _cmean(values):
    values = _finite(values, "circular mean samples")
    if values.size == 0:
        raise ValueError("circular mean requires samples")
    z = np.mean(np.exp(1j * values))
    if abs(z) < 1e-10:
        raise ValueError("circular mean is undefined: zero resultant")
    return float(np.angle(z))


def debounce_contacts(contact, frames=DEBOUNCE_FRAMES):
    """Confirm both transitions after k equal samples; return stable flags, TDs."""
    x = np.asarray(contact)
    if x.ndim != 2 or x.shape[1] != 2 or x.dtype != np.dtype(bool):
        raise ValueError("contact must be a [T,2] bool native sensor array")
    if not isinstance(frames, int) or frames < 1:
        raise ValueError("debounce frames must be a positive integer")
    stable = np.zeros_like(x)
    touchdown = np.zeros_like(x)
    for foot in range(2):
        state, initialized, run_length, candidate = False, False, 0, False
        for i, raw in enumerate(x[:, foot]):
            raw = bool(raw)
            if i == 0 or raw != candidate:
                candidate, run_length = raw, 1
            else:
                run_length += 1
            if run_length >= frames:
                if not initialized:
                    state, initialized = candidate, True
                elif state != candidate:
                    state = candidate
                    touchdown[i, foot] = state
            stable[i, foot] = state if initialized else False
    return stable, touchdown


def reference_cycles(time, contact, terminated=None):
    """Build each episode's offline phase; invalid intervals never interpolate."""
    time = _time(time)
    if len(contact) != len(time):
        raise ValueError("time/contact length mismatch")
    stable, touchdown = debounce_contacts(contact)
    if terminated is None:
        terminated = np.zeros(len(time), dtype=bool)
    terminated = np.asarray(terminated)
    if terminated.shape != time.shape or terminated.dtype != np.dtype(bool):
        raise ValueError("terminated must be a [T] bool vector")
    left, right = (np.flatnonzero(touchdown[:, k]) for k in range(2))
    phase = np.full(len(time), np.nan)
    valid = np.zeros(len(time), dtype=bool)
    invalid_frames = np.zeros(len(time), dtype=bool)
    cycles = []
    for start, end in zip(left[:-1], left[1:]):
        inside = right[(right > start) & (right < end)]
        simultaneous = bool(touchdown[start, 1] or touchdown[end, 1])
        reasons = []
        if len(inside) == 0:
            reasons.append("missing_right")
        if len(inside) > 1:
            reasons.append("multiple_right")
        if simultaneous:
            reasons.append("simultaneous_touchdown")
        accepted = not reasons
        cycle = dict(start=int(start), end=int(end),
                     start_time_s=float(time[start]), end_time_s=float(time[end]),
                     duration_s=float(time[end] - time[start]),
                     right_indices=inside.tolist(), valid=accepted,
                     invalid_reasons=reasons)
        cycles.append(cycle)
        if accepted:
            interval = slice(start, end + 1)
            phase[interval] = TAU * (time[interval] - time[start]) / (time[end] - time[start])
            phase[end] = 0.
            valid[interval] = True
        else:
            invalid_frames[start:end + 1] = True
    n = len(time)
    fell = bool(terminated.any())
    prefix = int(left[0]) if len(left) else 0
    tail = n - int(left[-1]) - 1 if len(left) else n
    unreferenced = int((~valid).sum())
    invalid_count = int((invalid_frames & ~valid).sum())
    coverage = dict(
        total_frames=n, reference_frames=int(valid.sum()),
        reference_frame_fraction=float(valid.mean()), unreferenced_frames=unreferenced,
        candidate_complete_left_left_cycles=len(cycles),
        valid_cycles=sum(c["valid"] for c in cycles),
        invalid_cycles=sum(not c["valid"] for c in cycles),
        valid_complete_contact_cycle_fraction=(sum(c["valid"] for c in cycles) / len(cycles)
                                               if cycles else None),
        prefix_before_first_left_frames=prefix,
        invalid_cycle_unreferenced_frames=invalid_count,
        fall_unclosed_tail_frames=tail if fell else 0,
        nonterminal_unclosed_tail_frames=0 if fell else tail,
        unreferenced_boundary_frames=unreferenced - prefix - tail - invalid_count,
        fell=fell, no_complete_valid_cycle=not bool(valid.any()),
        left_touchdown_count=len(left), right_touchdown_count=len(right),
    )
    return dict(phase=phase, valid=valid, cycles=cycles, coverage=coverage,
                left_touchdowns=left, right_touchdowns=right, debounced_contact=stable)


def circular_errors(predicted, reference):
    """Signed residual is predicted-reference in [-pi,pi].  Empty is not zero."""
    predicted = _finite(predicted, "predicted phase").astype(np.float64)
    reference = _finite(reference, "reference phase").astype(np.float64)
    if predicted.shape != reference.shape or predicted.ndim != 1:
        raise ValueError("phase arrays must have equal vector shapes")
    if not predicted.size:
        return dict(n=0, mae_rad=None, rmse_rad=None, bias_rad=None,
                    resultant_length=None, median_abs_rad=None, p95_abs_rad=None)
    error = _wrap(predicted - reference)
    z = np.mean(np.exp(1j * error))
    return dict(n=len(error), mae_rad=float(np.abs(error).mean()),
                rmse_rad=float(np.sqrt(np.mean(error ** 2))),
                bias_rad=float(np.angle(z)) if abs(z) >= 1e-10 else None,
                resultant_length=float(abs(z)), median_abs_rad=float(np.median(np.abs(error))),
                p95_abs_rad=float(np.quantile(np.abs(error), .95)))


def _validate_episode(arrays):
    time = _time(arrays["time"])
    n = len(time)
    shapes = {"contact": (n, 2), "phase_used": (n, 2), "live_phase": (n, 2),
              "angle": (n,), "terminated": (n,), "velocity": (n, 3),
              "gravity": (n, 3), "position": (n, 3), "push_delta": (n,)}
    for key, shape in shapes.items():
        if key not in arrays:
            raise ValueError(f"missing raw field {key}")
        value = _finite(arrays[key], key)
        if value.shape != shape:
            raise ValueError(f"bad {key} shape {value.shape}; expected {shape}")
        if key in ("contact", "terminated") and value.dtype != np.dtype(bool):
            raise ValueError(f"{key} must be bool")
        if key in ("phase_used", "live_phase"):
            if not np.allclose(np.linalg.norm(value, axis=1), 1., atol=5e-3, rtol=0):
                raise ValueError(f"{key} is not a unit [sin,cos] phase vector")
    if np.any(arrays["terminated"][:-1]):
        raise ValueError("episode includes states after a terminal transition")
    return time


def _phase(array):
    return np.arctan2(array[:, 0], array[:, 1]).astype(np.float64)


def fit_calibration(records):
    """Fit once per training seed; reject any non-calibration/live record."""
    groups = defaultdict(lambda: dict(encoder=[], clock=[], right=[], paths=[], frames=0))
    for meta, arrays in records:
        if meta["split"] != "calibration" or meta["mode"] != "live":
            raise ValueError("phase fit accepts calibration/live only")
        time = _validate_episode(arrays)
        ref = reference_cycles(time, arrays["contact"], arrays["terminated"])
        mask = ref["valid"]
        g = groups[str(meta["train_seed"])]
        encoder = _phase(arrays["live_phase"])
        clock = TAU * (time - time[0]) / CLOCK_PERIOD_SECONDS
        g["encoder"].extend((ref["phase"][mask] - encoder[mask]).tolist())
        g["clock"].extend((ref["phase"][mask] - clock[mask]).tolist())
        right = ref["right_touchdowns"]
        right = right[mask[right]]
        g["right"].extend(ref["phase"][right].tolist())
        g["paths"].append(meta["source_path"])
        g["frames"] += len(time)
    if not groups:
        raise ValueError("no calibration/live episodes")
    by_seed = {}
    for seed, group in sorted(groups.items()):
        by_seed[seed] = dict(
            encoder_offset_rad=_cmean(group["encoder"]),
            clock_offset_rad=_cmean(group["clock"]),
            right_reference_phase_rad=float(_cmean(group["right"]) % TAU),
            left_reference_phase_rad=0., n_episodes=len(group["paths"]),
            n_reference_frames=len(group["encoder"]), total_frames=group["frames"],
            n_right_reference_events=len(group["right"]), source_paths=sorted(group["paths"]),
            encoder_zero_resultant=float(abs(np.mean(np.exp(1j * np.array(group["encoder"]))))),
            clock_zero_resultant=float(abs(np.mean(np.exp(1j * np.array(group["clock"]))))),
            right_phase_resultant=float(abs(np.mean(np.exp(1j * np.array(group["right"]))))),
        )
    return dict(schema="g1.claim_tracking_calibration.v1", split="calibration", mode="live",
                fit_unit="one fixed offset per continued-training seed; pooled valid calibration frames",
                right_phase_fit="circular mean of valid-cycle right touchdowns, per training seed",
                debounce_frames=DEBOUNCE_FRAMES, clock_period_s=CLOCK_PERIOD_SECONDS,
                by_training_seed=by_seed, validation_used=False, test_used=False)


def push_windows(time, push_delta):
    """Observed interventions only; windows are [start,end), in physical seconds."""
    time = _time(time)
    push_delta = _finite(push_delta, "push_delta")
    if push_delta.shape != time.shape:
        raise ValueError("push_delta/time shape mismatch")
    windows = []
    for index in np.flatnonzero(push_delta):
        elapsed = np.round(time - time[index], 12)
        windows.append({name: (elapsed >= start) & (elapsed < end)
                        for name, start, end in RESPONSE_WINDOWS})
    return windows


def _scheduled_events(time, push_delta, scenario, fell):
    """Keep both planned event times even if termination prevented exposure."""
    if scenario not in ("steady", "push03", "push06"):
        raise ValueError(f"unknown scheduled scenario: {scenario}")
    magnitude = {"steady": 0., "push03": .3, "push06": .6}[scenario]
    absolute_times = [float(time[0] + elapsed) for elapsed in SCHEDULED_PUSH_SECONDS]
    actual_indices = np.flatnonzero(push_delta)
    for index in actual_indices:
        if not any(np.isclose(time[index], at, atol=1e-8, rtol=0) for at in absolute_times):
            raise ValueError("push_delta outside frozen 5/10-second schedule")
    records = []
    for number, at in enumerate(absolute_times):
        matching = np.flatnonzero(np.isclose(time, at, atol=1e-8, rtol=0))
        if len(matching) > 1 or (not len(matching) and time[0] <= at <= time[-1]):
            raise ValueError("recorded time grid does not contain the frozen push schedule")
        index = int(matching[0]) if len(matching) else None
        actual = float(push_delta[index]) if index is not None else None
        planned = magnitude if number == 0 else -magnitude
        # push_delta is a sparse intervention flag; a recorded zero is no push.
        exposed = actual is not None and bool(actual)
        if exposed and not np.isclose(actual, planned, atol=1e-7, rtol=0):
            raise ValueError("push_delta magnitude/sign differs from frozen schedule")
        kind = "push" if magnitude else "sham"
        if exposed:
            reason = None
        elif index is not None:
            reason = "sham_no_push" if kind == "sham" else "scheduled_time_observed_but_push_delta_zero"
        else:
            reason = ("terminated_before_scheduled_" if fell else "trajectory_ended_before_scheduled_") + kind
        records.append(dict(
            index=index, time_s=at, scheduled_elapsed_s=SCHEDULED_PUSH_SECONDS[number],
            kind=kind, planned_delta=planned, actual_delta=actual, delta=actual,
            actual_exposure=exposed, event_time_observed=index is not None,
            unexposed_reason=reason, windows={},
        ))
    return records


def analyze_episode(meta, arrays, calibration):
    """Score frozen E/clock zeros on one unchanged body trace, retaining coverage."""
    time = _validate_episode(arrays)
    seed = str(meta["train_seed"])
    if seed not in calibration["by_training_seed"]:
        raise ValueError(f"no frozen calibration for training seed {seed}")
    params = calibration["by_training_seed"][seed]
    ref = reference_cycles(time, arrays["contact"], arrays["terminated"])
    source = "live_phase" if meta["mode"] == "live" else "phase_used"
    phase_key = "encoder" if meta["mode"] == "live" else "phase_input"
    predictions = {
        phase_key: _phase(arrays[source]) + params["encoder_offset_rad"],
        "clock60": TAU * (time - time[0]) / CLOCK_PERIOD_SECONDS + params["clock_offset_rad"],
    }
    estimators = {}
    for key, predicted in predictions.items():
        td = {}
        for foot, events, target in (
            ("left", ref["left_touchdowns"], 0.),
            ("right", ref["right_touchdowns"], params["right_reference_phase_rad"]),
        ):
            target_array = np.full(len(events), target)
            td[foot] = circular_errors(predicted[events], target_array)
            td[foot]["indices"] = events.tolist()
            td[foot]["times_s"] = time[events].tolist()
            td[foot]["residual_rad"] = _wrap(predicted[events] - target_array).tolist()
        estimators[key] = dict(
            full_reference=circular_errors(predicted[ref["valid"]], ref["phase"][ref["valid"]]),
            touchdown=td,
            full_trajectory_phase_frames=len(time),
            note="finite phase exists throughout; reference error exists only on valid complete contact cycles",
        )
    dt = float(np.median(np.diff(time))) if len(time) > 1 else CONTROL_DT_SECONDS
    if not np.allclose(np.diff(time), CONTROL_DT_SECONDS, atol=1e-8, rtol=0):
        raise ValueError("time grid differs from the frozen 50 Hz raw schedule")
    push_records = _scheduled_events(time, arrays["push_delta"], meta["scenario"], bool(arrays["terminated"].any()))
    for record in push_records:
        elapsed = np.round(time - record["time_s"], 12)
        for name, start, end in RESPONSE_WINDOWS:
            mask = (elapsed >= start) & (elapsed < end)
            valid = mask & ref["valid"]
            expected = int(round((end - start) / CONTROL_DT_SECONDS))
            full = (time[0] <= record["time_s"] + start + 1e-10 and
                    time[-1] + dt >= record["time_s"] + end - 1e-10)
            record["windows"][name] = dict(
                expected_frames=expected, missing_frames=expected - int(mask.sum()),
                observed_frames=int(mask.sum()), reference_frames=int(valid.sum()),
                reference_frame_fraction=float(valid.sum() / mask.sum()) if mask.any() else None,
                observed_frame_fraction=float(mask.sum() / expected),
                reference_expected_frame_fraction=float(valid.sum() / expected),
                complete_observation_window=bool(full),
                estimators={key: circular_errors(predicted[valid], ref["phase"][valid])
                            for key, predicted in predictions.items()},
            )
    mae = estimators[phase_key]["full_reference"]["mae_rad"]
    clock_mae = estimators["clock60"]["full_reference"]["mae_rad"]
    last_half_second = time >= time[-1] - .5
    return dict(
        schema="g1.claim_tracking_episode.v1", **meta,
        primary_same_body_comparison=meta["mode"] == "live",
        phase_source=source, phase_estimator_key=phase_key,
        calibration_training_seed=int(seed), clock_period_s=CLOCK_PERIOD_SECONDS,
        coverage=ref["coverage"], cycles=ref["cycles"], estimators=estimators,
        paired_encoder_minus_clock_mae_rad=(mae - clock_mae if mae is not None and meta["mode"] == "live" else None),
        push_events=push_records,
        observed_duration_s=float(time[-1] - time[0] + dt),
        tail_mean_horizontal_speed_mps=float(np.linalg.norm(arrays["velocity"][last_half_second, :2], axis=1).mean()),
        nonterminal_unclosed_tail_interpretation="may include stopping; no phase extrapolation or post-hoc stop threshold",
    )


def _mean(values):
    valid = sorted(float(value) for value in values if value is not None)
    if not np.isfinite(valid).all():
        raise ValueError("nonfinite aggregate metric")
    return float(np.mean(valid)) if valid else None


def _hierarchical_metric(rows, getter):
    """Episodes -> scenario cells -> equal maps -> equal training seeds.

    Fixed-scenario tables collapse the scenario layer.  Broader tables weight
    scenario cells equally within a seed/map.  Every all-null layer remains
    explicit; it never contributes a fabricated zero to its parent mean.
    """
    cells = defaultdict(list)
    for row in rows:
        key = (row["train_seed"], row["map_id"], row["scenario"])
        cells[key].append(getter(row))
    cell_values = {key: _mean(values) for key, values in sorted(cells.items())}
    maps = defaultdict(list)
    for (seed, map_id, _), value in cell_values.items():
        maps[(seed, map_id)].append(value)
    map_values = {key: _mean(values) for key, values in sorted(maps.items())}
    seeds = defaultdict(list)
    for (seed, _), value in map_values.items():
        seeds[seed].append(value)
    seed_values = {seed: _mean(values) for seed, values in sorted(seeds.items())}
    support = dict(
        n_episode_units=len(rows), n_valid_episode_units=sum(getter(row) is not None for row in rows),
        n_training_seeds=len(seed_values),
        n_valid_training_seeds=sum(value is not None for value in seed_values.values()),
        training_seed_values={str(seed): value for seed, value in seed_values.items()},
        n_seed_map_cells=len(map_values),
        n_valid_seed_map_cells=sum(value is not None for value in map_values.values()),
        seed_map_values=[dict(train_seed=seed, map_id=map_id, value=value)
                         for (seed, map_id), value in map_values.items()],
        empty_seed_map_cells=[dict(train_seed=seed, map_id=map_id)
                              for (seed, map_id), value in map_values.items() if value is None],
        n_seed_map_scenario_cells=len(cell_values),
        n_valid_seed_map_scenario_cells=sum(value is not None for value in cell_values.values()),
        empty_seed_map_scenario_cells=[dict(train_seed=seed, map_id=map_id, scenario=scenario)
                                       for (seed, map_id, scenario), value in cell_values.items() if value is None],
    )
    return _mean(seed_values.values()), support


def _metric_summary(rows, getters):
    values, support = {}, {}
    for name, getter in getters.items():
        values[name], support[name] = _hierarchical_metric(rows, getter)
    return dict(**values, metric_support=support)


def aggregate_episodes(records):
    """Hierarchical equal weights; counts retain every episode and planned event."""
    def summarize(rows, identity):
        phase_metrics = [r["estimators"][r["phase_estimator_key"]]["full_reference"] for r in rows]
        live = [r for r in rows if r["primary_same_body_comparison"]]
        getters = {
            "reference_frame_fraction": lambda r: r["coverage"]["reference_frame_fraction"],
            "phase_input_mae_rad": lambda r: r["estimators"][r["phase_estimator_key"]]["full_reference"]["mae_rad"],
            "encoder_mae_rad": lambda r: r["estimators"]["encoder"]["full_reference"]["mae_rad"] if r["primary_same_body_comparison"] else None,
            "clock_mae_rad": lambda r: r["estimators"]["clock60"]["full_reference"]["mae_rad"],
            "paired_encoder_minus_clock_mae_rad": lambda r: r["paired_encoder_minus_clock_mae_rad"],
            "left_touchdown_mae_rad": lambda r: r["estimators"][r["phase_estimator_key"]]["touchdown"]["left"]["mae_rad"],
            "right_touchdown_mae_rad": lambda r: r["estimators"][r["phase_estimator_key"]]["touchdown"]["right"]["mae_rad"],
        }
        return dict(
            **identity, n_episodes=len(rows), n_live_primary_episodes=len(live),
            n_episodes_with_reference=sum(m["n"] > 0 for m in phase_metrics),
            total_frames=sum(r["coverage"]["total_frames"] for r in rows),
            reference_frames=sum(r["coverage"]["reference_frames"] for r in rows),
            fell_episodes=sum(r["coverage"]["fell"] for r in rows),
            no_complete_valid_cycle_episodes=sum(r["coverage"]["no_complete_valid_cycle"] for r in rows),
            fall_unclosed_tail_frames=sum(r["coverage"]["fall_unclosed_tail_frames"] for r in rows),
            nonterminal_unclosed_tail_frames=sum(r["coverage"]["nonterminal_unclosed_tail_frames"] for r in rows),
            valid_contact_cycles=sum(r["coverage"]["valid_cycles"] for r in rows),
            invalid_contact_cycles=sum(r["coverage"]["invalid_cycles"] for r in rows),
            **_metric_summary(rows, getters),
        )
    result = dict(schema="g1.claim_tracking_aggregates.v2",
                  weighting="equal episodes within mode/seed/map/scenario; equal scenario cells within seed/map; equal maps within seed; equal seeds. Windows first average planned events within each episode. Null layers remain null; no episode-level significance tests.",
                  scope=SCOPE)
    definitions = {
        "by_mode": ("mode",),
        "by_training_seed": ("mode", "train_seed"), "by_map": ("mode", "map_id"),
        "by_scenario": ("mode", "scenario"),
        "by_seed_map_scenario": ("mode", "train_seed", "map_id", "scenario"),
    }
    for name, keys in definitions.items():
        groups = defaultdict(list)
        for record in records:
            groups[tuple(record[key] for key in keys)].append(record)
        result[name] = [summarize(rows, dict(zip(keys, identity)))
                        for identity, rows in sorted(groups.items())]
    # Reduce event windows within each episode before any cross-episode mean.
    # Planned but unexposed events stay in counts; missing errors stay null.
    windows = defaultdict(list)
    for record in records:
        episode_windows = defaultdict(list)
        for event in record["push_events"]:
            for name, window in event["windows"].items():
                episode_windows[name].append((event, window))
        for name, pairs in episode_windows.items():
            key = record["phase_estimator_key"]
            unit = {field: record[field] for field in ("mode", "train_seed", "map_id", "scenario")}
            unit.update(
                pairs=pairs,
                reference_frame_fraction=_mean([w["reference_frame_fraction"] for _, w in pairs]),
                observed_frame_fraction=_mean([w["observed_frame_fraction"] for _, w in pairs]),
                reference_expected_frame_fraction=_mean([w["reference_expected_frame_fraction"] for _, w in pairs]),
                phase_input_mae_rad=_mean([w["estimators"][key]["mae_rad"] for _, w in pairs]),
                encoder_mae_rad=_mean([w["estimators"][key]["mae_rad"] for _, w in pairs]) if record["primary_same_body_comparison"] else None,
                clock_mae_rad=_mean([w["estimators"]["clock60"]["mae_rad"] for _, w in pairs]),
                paired_encoder_minus_clock_mae_rad=_mean([
                    w["estimators"][key]["mae_rad"] - w["estimators"]["clock60"]["mae_rad"]
                    for _, w in pairs if record["primary_same_body_comparison"] and
                    w["estimators"][key]["mae_rad"] is not None and w["estimators"]["clock60"]["mae_rad"] is not None]),
            )
            windows[(record["mode"], record["scenario"], name)].append(unit)

    def summarize_windows(identity, units):
        pairs = [pair for unit in units for pair in unit["pairs"]]
        metrics = ("reference_frame_fraction", "observed_frame_fraction", "reference_expected_frame_fraction",
                   "phase_input_mae_rad", "encoder_mae_rad", "clock_mae_rad", "paired_encoder_minus_clock_mae_rad")
        reasons = defaultdict(int)
        for event, _ in pairs:
            if event["kind"] == "push" and not event["actual_exposure"]:
                reasons[event["unexposed_reason"]] += 1
        return dict(
            **identity, n_episodes=len(units), n_scheduled_events=len(pairs),
            n_scheduled_pushes=sum(e["kind"] == "push" for e, _ in pairs),
            n_scheduled_shams=sum(e["kind"] == "sham" for e, _ in pairs),
            n_actual_exposures=sum(e["actual_exposure"] for e, _ in pairs),
            n_observed_pushes=sum(e["actual_exposure"] for e, _ in pairs),
            n_unexposed_pushes=sum(e["kind"] == "push" and not e["actual_exposure"] for e, _ in pairs),
            unexposed_reason_counts=dict(sorted(reasons.items())),
            n_complete_observation_windows=sum(w["complete_observation_window"] for _, w in pairs),
            n_windows_with_reference=sum(w["reference_frames"] > 0 for _, w in pairs),
            expected_frames=sum(w["expected_frames"] for _, w in pairs),
            missing_frames=sum(w["missing_frames"] for _, w in pairs),
            observed_frames=sum(w["observed_frames"] for _, w in pairs),
            reference_frames=sum(w["reference_frames"] for _, w in pairs),
            **_metric_summary(units, {name: lambda row, metric=name: row[metric] for name in metrics}),
        )
    result["push_windows"] = [summarize_windows(dict(mode=key[0], scenario=key[1], window=key[2]), units)
                              for key, units in sorted(windows.items())]
    for table, extra_key in (("push_windows_by_training_seed", "train_seed"), ("push_windows_by_map", "map_id")):
        groups = defaultdict(list)
        for key, units in sorted(windows.items()):
            for unit in units:
                groups[(*key, unit[extra_key])].append(unit)
        result[table] = [summarize_windows(dict(mode=key[0], scenario=key[1], window=key[2], **{extra_key: key[3]}), units)
                         for key, units in sorted(groups.items())]
    return result


def parse_episode_path(path):
    match = EPISODE_RE.search(path)
    if not match:
        return None
    result = match.groupdict()
    for key in ("map_id", "folder_seed", "train_seed", "eval_seed"):
        result[key] = int(result[key])
    if result.pop("folder_seed") != result["train_seed"]:
        raise ValueError(f"folder/train seed mismatch: {path}")
    result["source_path"] = path
    return result


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _catalog(archive_root):
    root = Path(archive_root)
    catalog, all_paths = [], set()
    for stem in ("gpu_raw_main", "gpu_raw_tail"):
        archive, index_path = root / f"{stem}.tar", root / f"{stem}.index.json"
        index = json.loads(index_path.read_text(encoding="utf-8-sig"))
        entries = {}
        for entry in index["files"]:
            path = entry["path"]
            if path in all_paths:
                raise ValueError(f"duplicate archive/index member: {path}")
            all_paths.add(path)
            if not isinstance(entry["size"], int) or entry["size"] < 0 or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
                raise ValueError(f"invalid size/SHA256 index entry: {path}")
            entries[path] = entry
        if not archive.is_file():
            raise FileNotFoundError(archive)
        catalog.append((archive, index_path, index, entries))
    return catalog


def iter_archive_episodes(archive_root, splits=None):
    """Read each selected NPZ's bytes, check indexed SHA256, load from BytesIO."""
    splits = {"calibration", "test"} if splits is None else set(splits)
    for archive, _, _, entries in _catalog(archive_root):
        wanted = {path: parse_episode_path(path) for path in entries}
        wanted = {path: meta for path, meta in wanted.items() if meta and meta["split"] in splits}
        seen = set()
        with tarfile.open(archive, mode="r|") as tar:
            for member in tar:
                if member.name not in wanted:
                    continue
                if member.name in seen or not member.isfile():
                    raise ValueError(f"duplicate/nonfile selected member: {member.name}")
                seen.add(member.name)
                expected = entries[member.name]
                if member.size != expected["size"]:
                    raise ValueError(f"indexed size mismatch: {member.name}")
                stream = tar.extractfile(member)
                if stream is None:
                    raise ValueError(f"missing member payload: {member.name}")
                body = stream.read()
                sha = hashlib.sha256(body).hexdigest()
                if len(body) != expected["size"] or sha != expected["sha256"]:
                    raise ValueError(f"SHA256 mismatch: {member.name}")
                with np.load(io.BytesIO(body), allow_pickle=False) as raw:
                    required = ("time", "contact", "phase_used", "live_phase", "angle", "terminated",
                                "velocity", "gravity", "position", "push_delta")
                    arrays = {key: raw[key].copy() for key in required}
                meta = dict(wanted[member.name], archive=archive.name, size=member.size, sha256=sha)
                yield meta, arrays
        if seen != set(wanted):
            raise ValueError(f"indexed episodes missing from {archive.name}: {sorted(set(wanted) - seen)[:5]}")


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def _expected_matrix(split):
    modes = ("live",) if split == "calibration" else ("live", "constant", "replay", "clock60")
    maps = range(20271101, 20271104) if split == "calibration" else range(20271601, 20271607)
    evals = range(20271111, 20271116) if split == "calibration" else range(20271611, 20271616)
    scenarios = ("steady",) if split == "calibration" else ("steady", "push03", "push06")
    return {(mode, map_id, seed, ev, scenario)
            for mode in modes for map_id in maps for seed in range(20271301, 20271309)
            for ev in evals for scenario in scenarios}


def _identity(meta):
    return tuple(meta[key] for key in ("mode", "map_id", "train_seed", "eval_seed", "scenario"))


def run(archive_root, output=DEFAULT_OUTPUT, protocol_path=None, *, require_full_matrix=True):
    """Immutable run; protocol must already exist.  No extraction, training or sim."""
    output = Path(output).resolve()
    protocol = Path(protocol_path).resolve() if protocol_path else output.parent / "protocol.json"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite output: {output}")
    if not protocol.is_file():
        raise FileNotFoundError(f"required frozen protocol not found: {protocol}")
    # Validate JSON and freeze bytes before any input archive read.
    json.loads(protocol.read_text(encoding="utf-8-sig"))
    protocol_info = dict(path=str(protocol), sha256=_sha(protocol))
    catalog = _catalog(archive_root)
    selected = {"calibration": [], "test": []}
    for archive, _, _, entries in catalog:
        for entry in entries.values():
            meta = parse_episode_path(entry["path"])
            if meta and meta["split"] in selected:
                selected[meta["split"]].append(dict(meta, archive=archive.name, **entry))
    for split, rows in selected.items():
        identities = [_identity(meta) for meta in rows]
        if len(identities) != len(set(identities)):
            raise ValueError(f"duplicate episode identity in {split}")
        if require_full_matrix and set(identities) != _expected_matrix(split):
            missing = len(_expected_matrix(split) - set(identities))
            extra = len(set(identities) - _expected_matrix(split))
            raise ValueError(f"{split} matrix mismatch: missing={missing}, extra={extra}")
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    manifest = dict(
        schema="g1.claim_tracking_inputs.v1", started_at=started, status="RUNNING",
        protocol=protocol_info, scope=SCOPE, validation_used_for_phase_fit=False,
        config=dict(debounce_frames=DEBOUNCE_FRAMES, clock_period_s=CLOCK_PERIOD_SECONDS,
                    dtype="float64 scoring; original raw phase float32 retained on load", device="CPU",
                    require_full_matrix=require_full_matrix, randomization="none; deterministic offline analysis"),
        environment=dict(python=sys.version, numpy=np.__version__, platform=platform.platform()),
        code=dict(path=str(Path(__file__).resolve()), sha256=_sha(__file__)),
        archives=[dict(path=str(archive.resolve()), size=archive.stat().st_size,
                       index_path=str(index_path.resolve()), index_sha256=_sha(index_path),
                       declared_archive_sha256=index.get("archive_sha256"),
                       archive_sha256_verified=False,
                       verification="every loaded calibration/test NPZ checked against indexed size and SHA256")
                  for archive, index_path, index, _ in catalog],
        episodes=selected,
    )
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False)
        manifest["code"].update(git_commit=git.stdout.strip() if git.returncode == 0 else None,
                                dirty_status=dirty.stdout.splitlines() if dirty.returncode == 0 else None)
        _write_json(output / "input_manifest.json", manifest)
        calibration = fit_calibration(iter_archive_episodes(archive_root, splits={"calibration"}))
        calibration["protocol_sha256"] = protocol_info["sha256"]
        _write_json(output / "calibration_params.json", calibration)
        records = []
        with (output / "episode_metrics.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for meta, arrays in iter_archive_episodes(archive_root, splits={"test"}):
                record = analyze_episode(meta, arrays, calibration)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                records.append(record)
        _write_json(output / "summary.json", aggregate_episodes(records))
        if _sha(protocol) != protocol_info["sha256"]:
            raise ValueError("protocol changed during analysis")
        manifest.update(status="COMPLETED", ended_at=datetime.now(timezone.utc).isoformat(),
                        n_calibration_episodes=len(selected["calibration"]), n_test_episodes=len(records),
                        scope=SCOPE)
        manifest["outputs"] = {name: _sha(output / name)
                               for name in ("calibration_params.json", "episode_metrics.jsonl", "summary.json")}
        _write_json(output / "input_manifest.json", manifest)
        return manifest
    except Exception as error:
        manifest.update(status="FAILED", ended_at=datetime.now(timezone.utc).isoformat(), error=repr(error))
        _write_json(output / "input_manifest.json", manifest)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--protocol", type=Path, default=None)
    args = parser.parse_args(argv)
    manifest = run(args.archive_root, args.output, args.protocol)
    print(json.dumps(dict(status=manifest["status"], output=str(args.output.resolve()),
                          n_test_episodes=manifest["n_test_episodes"]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
