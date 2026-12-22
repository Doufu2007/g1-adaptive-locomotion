"""POST_RUN_EXPLORATORY descriptive metrics for the single locked branch pilot.

Pure NumPy analysis: never imports the simulator or changes branch trajectories.
Metric details were chosen AFTER this pilot completed. No statistical inference.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'results/g1_claim_confirmation_20261126'
PILOT = OUTPUT / 'branch_preflight/pilot_20261126T094241Z'
BRANCHES = ('live_sham', 'replay_sham', 'live_push', 'replay_push')
POLICY_SHA = '9ac7f266d993886961ee98b87013806aedc973763d8355879fb958f5b9622388'
ENCODER_SHA = '8e6b15dcf409f51948f49c18fc04b686ba502e53586476db9c78d8c35a0fc346'
METRICS = {
    'vx_abs_integral_m': ('前向速度绝对误差积分', 'm'),
    'vy_abs_integral_m': ('侧向速度绝对误差积分', 'm'),
    'planar_l2_integral_m': ('平面速度 L2 误差积分', 'm'),
    'tilt_integral_rad_s': ('倾斜角积分', 'rad·s'),
    'tilt_peak_rad': ('倾斜角峰值', 'rad'),
}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def body_velocity(world_velocity, quaternion_wxyz):
    """Rotate WORLD linear velocity into BODY axes using inverse WXYZ rotation.

    The first three entries of root_link_vel_w are WORLD linear velocity; any
    trailing angular velocity entries are excluded. Normalize measured quaternions
    only for floating-point norm drift, preserving their WXYZ convention.
    """
    velocity = np.asarray(world_velocity, dtype=np.float64)
    quaternion = np.asarray(quaternion_wxyz, dtype=np.float64)
    require(velocity.ndim >= 2 and velocity.shape[-1] >= 3 and quaternion.shape == (*velocity.shape[:-1], 4),
            'world velocity and WXYZ quaternion must have aligned leading dimensions')
    norm = np.linalg.norm(quaternion, axis=-1, keepdims=True)
    require(np.isfinite(velocity).all() and np.isfinite(quaternion).all() and bool((norm > 1e-12).all()),
            'nonfinite velocity or invalid quaternion')
    quaternion = quaternion / norm
    vector = velocity[..., :3]
    axis = quaternion[..., 1:]
    cross = np.cross(axis, vector)
    return vector - 2*quaternion[..., :1]*cross + 2*np.cross(axis, cross)


def motion_losses(time, body_linear_velocity, projected_gravity):
    time = np.asarray(time, dtype=np.float64)
    velocity = np.asarray(body_linear_velocity, dtype=np.float64)
    gravity = np.asarray(projected_gravity, dtype=np.float64)
    require(time.ndim == 1 and len(time) >= 2 and bool((np.diff(time) > 0).all()), 'time must increase')
    require(velocity.shape == gravity.shape == (len(time), 3), 'velocity/gravity must be [time,3]')
    require(np.isfinite(time).all() and np.isfinite(velocity).all() and np.isfinite(gravity).all(),
            'nonfinite motion input')
    forward = np.abs(velocity[:, 0] - .5)
    lateral = np.abs(velocity[:, 1])
    planar = np.hypot(velocity[:, 0] - .5, velocity[:, 1])
    # Actor columns 3:6 are projected gravity. z is therefore actor column 5.
    tilt = np.arccos(np.clip(-gravity[:, 2], -1., 1.))
    return dict(vx_abs_integral_m=float(np.trapezoid(forward, time)),
                vy_abs_integral_m=float(np.trapezoid(lateral, time)),
                planar_l2_integral_m=float(np.trapezoid(planar, time)),
                tilt_integral_rad_s=float(np.trapezoid(tilt, time)), tilt_peak_rad=float(tilt.max()))


def extra_costs(losses):
    require(set(losses) == set(BRANCHES), 'all four branches are required')
    keys = set(losses['live_sham'])
    require(all(set(row) == keys for row in losses.values()), 'metric sets differ across branches')
    live = {key: float(losses['live_push'][key] - losses['live_sham'][key]) for key in keys}
    replay = {key: float(losses['replay_push'][key] - losses['replay_sham'][key]) for key in keys}
    return dict(live_push_minus_sham=live, replay_push_minus_sham=replay,
                replay_extra_minus_live_extra={key: replay[key] - live[key] for key in keys})


def phase_response(time, live_phase, donor_phase):
    time = np.asarray(time, dtype=np.float64)
    live, donor = np.asarray(live_phase, dtype=np.float64), np.asarray(donor_phase, dtype=np.float64)
    require(live.shape == donor.shape == (len(time), 2), 'phase vectors must be [time,2]')
    require(np.isfinite(live).all() and np.isfinite(donor).all(), 'nonfinite phase input')
    require(np.allclose(np.linalg.norm(live, axis=1), 1., atol=2e-6)
            and np.allclose(np.linalg.norm(donor, axis=1), 1., atol=2e-6), 'nonunit phase input')
    delta = np.arctan2(live[:, 0], live[:, 1]) - np.arctan2(donor[:, 0], donor[:, 1])
    wrapped = np.arctan2(np.sin(delta), np.cos(delta))
    absolute = np.abs(wrapped)
    nonzero = np.flatnonzero(absolute > 0.)
    above_tolerance = np.flatnonzero(absolute > 1e-6)
    return dict(sample_mae_rad=float(absolute.mean()), peak_abs_rad=float(absolute.max()),
                first_nonzero_wrapped_difference_seconds=float(time[nonzero[0]]) if len(nonzero) else None,
                first_difference_above_1e_6_rad_seconds=float(time[above_tolerance[0]]) if len(above_tolerance) else None,
                interpretation='phase response relative to the unperturbed donor; not true-phase error or response latency',
                mae_definition='unweighted mean across all 151 stored states, including both endpoints',
                first_difference_definition='first stored wrapped difference strictly >0; additionally report a 1e-6 rad numerical tolerance')


def _load(path, expected_hash):
    require(Path(path).is_file() and sha(path) == expected_hash, 'raw/asset hash mismatch: ' + str(path))
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key].copy() for key in saved.files}


def _equal(first, second, label):
    require(set(first) == set(second), label + ': field set mismatch')
    for key in first:
        require(np.array_equal(first[key], second[key]), label + ': ' + key + ' differs')


def _state_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        digest.update(str(value.shape).encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def verify_pilot(folder):
    """Fail closed on raw, hash, full sham and audited-prefix gates BEFORE metrics."""
    folder = Path(folder)
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    require(manifest['status'] == 'PASS' and manifest['transitions'] == 1600, 'pilot incomplete')
    require((manifest['num_envs'], manifest['warmup_steps'], manifest['window_steps'], manifest['terrain_seed'],
             manifest['eval_seed'], manifest['delta_vy']) == (1, 250, 150, 20262651, 20262661, .3), 'pilot identity changed')
    entries = manifest['branches']
    require(set(entries) == set(BRANCHES), 'four branches missing')
    require(all(row['status'] == 'PASS' and row['prefix_states_checked'] == 251
                and row['prefix_field_count'] == 458 for row in entries.values()), 'prefix gate incomplete')
    require(len({row['fork_digest'] for row in entries.values()}) == 1, 'prefix fork digest mismatch')
    require(manifest['sham_replay_exact'] is True, 'sham gate failed')
    require(manifest['policy_sha256'] == POLICY_SHA and manifest['encoder_sha256'] == ENCODER_SHA,
            'fixed learned_20271301 policy / sealed E identity hash differs')
    for key in ('policy', 'encoder'):
        path = Path(manifest[key])
        require(path.is_file() and sha(path) == manifest[key + '_sha256'], 'asset hash mismatch: ' + key)
    require(sha(ROOT / 'scripts/g1_claim_confirmation_20261126/branch.py') == manifest['script_sha256'],
            'branch source hash differs from completed pilot')
    physical_path = folder / 'physical_state.npz'
    require(sha(physical_path) == manifest['physical_state_sha256'], 'physical state hash mismatch')
    raws, fulls, hashes = {}, {}, {}
    for name in BRANCHES:
        entry = entries[name]
        raw_path, full_path = folder / (name + '.npz'), folder / entry['full_raw']['path']
        raw, full = _load(raw_path, entry['raw_sha256']), _load(full_path, entry['full_raw']['sha256'])
        for saved, count in ((raw, 151), (full, 401)):
            require(saved['observation'].shape == (count, 1, 98), 'actor shape changed')
            require(np.allclose(saved['observation'][..., 6:9], [.5, 0., 0.], atol=1e-7, rtol=0), 'command columns differ')
            require(np.array_equal(saved['observation'][..., 9:11], saved['phase']), 'phase columns differ')
            require(np.allclose(saved['time'], np.arange(count)*.02, atol=1e-14, rtol=0), 'time grid changed')
            require(all(np.isfinite(value).all() for value in saved.values()), 'raw contains nonfinite values')
            offsets = saved['contact_offsets']
            require(len(offsets) == count+1 and offsets[0] == 0 and bool((np.diff(offsets) >= 0).all()), 'contact offsets invalid')
            for key in ('geom', 'worldid', 'pos', 'dist', 'includemargin', 'efc_address'):
                require(len(saved['contacts_' + key]) == int(offsets[-1]), 'native contact length differs')
        # Bind the short window to the very same full trajectory after the fork.
        start = int(full['contact_offsets'][250])
        for key in raw:
            if key == 'time':
                require(np.allclose(raw[key], full[key][250:]-5., atol=1e-14, rtol=0), 'window time differs from full')
            elif key == 'contact_offsets':
                require(np.array_equal(raw[key], full[key][250:]-start), 'window contact offsets differ from full')
            elif key.startswith('contacts_'):
                require(np.array_equal(raw[key], full[key][start:]), 'window native contacts differ from full')
            else:
                require(np.array_equal(raw[key], full[key][250:]), 'window field differs from full: ' + key)
        raws[name], fulls[name] = raw, full
        hashes[name] = dict(window_sha256=entry['raw_sha256'], full_sha256=entry['full_raw']['sha256'])
    _equal(raws['live_sham'], raws['replay_sham'], 'window sham')
    _equal(fulls['live_sham'], fulls['replay_sham'], 'full sham')
    dense = ('observation', 'phase', 'action', 'qpos', 'qvel', 'root_position', 'root_quaternion',
             'root_velocity_world', 'episode_step', 'contact_nefc')
    mother = fulls['live_sham']
    for name, full in fulls.items():
        for key in dense:
            require(np.array_equal(full[key][:250], mother[key][:250]), 'prefix raw differs: ' + name + '/' + key)
        require(np.array_equal(full['contact_offsets'][:251], mother['contact_offsets'][:251]), 'prefix contact offsets differ')
        count = int(mother['contact_offsets'][250])
        for key in ('geom', 'worldid', 'pos', 'dist', 'includemargin', 'efc_address'):
            require(np.array_equal(full['contacts_'+key][:count], mother['contacts_'+key][:count]), 'prefix contacts differ')
    fork_path = folder / 'fork_audit_state.npz'
    with np.load(fork_path, allow_pickle=False) as saved:
        fork = {key: saved[key].copy() for key in saved.files}
    require(len(fork) == 458 and _state_digest(fork) == entries['live_sham']['fork_digest'], 'prefix saved fork inventory differs')
    donor_path = folder / 'locked_donor_phase.npz'
    donor = _load(donor_path, manifest['donor_phase_sha256'])['phase']
    require(np.array_equal(donor, raws['live_sham']['phase']), 'donor phase differs from mother')
    for name in ('replay_sham', 'replay_push'):
        require(entries[name]['live_phase_calls_after_fork'] == 0, 'recipient read live phase')
        require(np.array_equal(raws[name]['phase'], donor), 'recipient phase differs from locked donor')
    for name in BRANCHES:
        delta = raws[name]['root_velocity_world'][0] - raws['live_sham']['root_velocity_world'][0]
        expected = np.zeros_like(delta)
        if name.endswith('push'):
            expected[:, 1] = .3
        require(np.allclose(delta, expected, atol=2e-6, rtol=0), 'actual push delta differs')
    gate = dict(status='PASS', prefix_states=251, prefix_fields=458, window_samples=151, full_samples=401,
                full_and_window_sham_exact=True, donor_replay_exact=True, zero_live_phase_calls_in_recipients=True,
                manifest_sha256=sha(manifest_path), raw_hashes=hashes, physical_sha256=sha(physical_path),
                saved_fork_sha256=sha(fork_path), donor_phase_sha256=sha(donor_path),
                branch_source_sha256=manifest['script_sha256'])
    gate.update(window_bound_to_full_tail=True, actor_command_and_phase_columns_checked=True,
                fixed_policy_and_encoder_identity_checked=True)
    return dict(gate=gate, manifest=manifest, raws=raws, fork=fork)


def analyze(folder):
    verified = verify_pilot(folder)
    losses = {}
    for name, raw in verified['raws'].items():
        velocity = body_velocity(raw['root_velocity_world'], raw['root_quaternion'])[:, 0]
        losses[name] = motion_losses(raw['time'], velocity, raw['observation'][:, 0, 3:6])
    raw = verified['raws']
    response = phase_response(raw['live_push']['time'], raw['live_push']['phase'][:, 0], raw['live_sham']['phase'][:, 0])
    before_world = verified['fork']['sim.qvel'][:, :3]
    before_quaternion = verified['fork']['sim.qpos'][:, 3:7]
    before_body = body_velocity(before_world, before_quaternion)
    after = {}
    for name in BRANCHES:
        world = raw[name]['root_velocity_world'][0, :, :3]
        body = body_velocity(world, raw[name]['root_quaternion'][0])
        after[name] = dict(world_linear_mps=world[0].tolist(), body_linear_mps=body[0].tolist())
    velocity_context = dict(before_source='audited fork sim.qvel linear XYZ and sim.qpos WXYZ quaternion, before intervention',
        before_world_linear_mps=before_world[0].tolist(), before_body_linear_mps=before_body[0].tolist(),
        before_quaternion_wxyz=before_quaternion[0].tolist(), after_intervention=after,
        positive_push_reduces_instantaneous_abs_world_vy=bool(abs(after['live_push']['world_linear_mps'][1]) < abs(before_world[0, 1])),
        positive_push_reduces_instantaneous_abs_body_vy=bool(abs(after['live_push']['body_linear_mps'][1]) < abs(before_body[0, 1])),
        interpretation='instantaneous signed velocities only; no case replacement or general claim')
    return dict(schema='g1.claim_confirmation.pilot_descriptive_metrics.v1', status='POST_RUN_EXPLORATORY',
        computed_at=datetime.now(timezone.utc).isoformat(), results_available_at=verified['manifest']['ended_at'],
        analysis_decision='metric details chosen after the completed pilot; not preregistered',
        source_pilot=str(Path(folder).resolve()), analysis_source_sha256=sha(__file__), gate=verified['gate'],
        n_independent_pilot_cases=1, source_policy='learned_20271301', terrain_seed=20262651, eval_seed=20262661,
        window_seconds=[0., 3.], samples=151, integration='trapezoids over all 151 original states, including both endpoints',
        velocity_frame='inverse WXYZ root-quaternion rotation of world linear velocity (first 3 of root_velocity_world)',
        tilt_definition='arccos(clip(-observation[...,5], -1, 1)); actor projected gravity occupies columns 3:6',
        command_body_velocity_mps=[.5, 0.], metric_units={key: unit for key, (_, unit) in METRICS.items()},
        branch_losses=losses, contrasts=extra_costs(losses), phase_response_live_push_vs_unperturbed_donor=response,
        fork_velocity_context=velocity_context,
        contrast_definition='(replay_push-replay_sham)-(live_push-live_sham)',
        contrast_sign='positive means smaller additional loss under live phase; negative means larger additional loss under live phase',
        inference='descriptive n=1 only; no p-values, confidence intervals, significance or generalization claims')


def explanation(report):
    losses, contrasts = report['branch_losses'], report['contrasts']
    lines = ['# 单案例描述性机制指标', '', '**POST_RUN_EXPLORATORY**：指标细节在 pilot 完成后确定，不是预注册分析。', '',
        '已先通过原始文件哈希、251 个前缀状态×458 个字段、sham 全轨迹精确一致、锁定 donor 回放及实际扰动量检查。', '',
        '0–3 秒使用全部 151 个原始状态做梯形积分。世界坐标线速度由 WXYZ 根四元数逆旋转至机体坐标；前向指令为 0.5 m/s、侧向为 0。倾斜角来自 actor 的投影重力 z 分量。', '',
        '| 指标 | live sham | live push | replay sham | replay push | live 额外 | replay 额外 | 差中之差 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, (label, unit) in METRICS.items():
        values = [losses[name][key] for name in ('live_sham', 'live_push', 'replay_sham', 'replay_push')]
        values += [contrasts['live_push_minus_sham'][key], contrasts['replay_push_minus_sham'][key],
                   contrasts['replay_extra_minus_live_extra'][key]]
        lines.append('| ' + label + ' (' + unit + ') | ' + ' | '.join(f'{value:.6f}' for value in values) + ' |')
    phase = report['phase_response_live_push_vs_unperturbed_donor']
    context = report['fork_velocity_context']
    lines += ['', '额外代价 = push−sham；差中之差 = replay 额外−live 额外。正值表示本案例 live 的额外损失较小，负值表示较大；负的额外代价保留原符号。', '',
        '本单案例五项差中之差均为负，未显示 live 更低的扰动额外损失。部分 push−sham 本身为负，表示该固定扰动后的三秒损失小于对应 sham；该符号照实保留。', '',
        f"live push 相对无扰 donor 的 wrapped 相位响应：151 状态的采样 MAE={phase['sample_mae_rad']:.6f} rad，峰值={phase['peak_abs_rad']:.6f} rad；首次非零记录为 {phase['first_nonzero_wrapped_difference_seconds']} s，超过 1e-6 rad 的首条记录为 {phase['first_difference_above_1e_6_rad_seconds']} s。这描述相位响应，不是真相位误差，也不是响应延迟估计。", '',
        f"扰动前 world vy={context['before_world_linear_mps'][1]:+.6f} m/s、body vy={context['before_body_linear_mps'][1]:+.6f} m/s；+0.3 m/s 世界 y 扰动后，两 push 分支均为 world vy={context['after_intervention']['live_push']['world_linear_mps'][1]:+.6f} m/s、body vy={context['after_intervention']['live_push']['body_linear_mps'][1]:+.6f} m/s。该扰动即时增加已有正向侧向速度，没有抵消初始 vy。这里只描述数值，不据此换案例。", '',
        '只有 1 个策略×地图×初始化案例。151 个相关状态不构成 151 次独立重复；不计算显著性，不作普适结论。全部指标及相反方向的结果均保留，完整精度见 pilot_metrics.json。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=PILOT)
    parser.add_argument('--output', type=Path, default=OUTPUT / 'pilot_metrics.json')
    args = parser.parse_args()
    report = analyze(args.pilot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf8')
    args.output.with_name('pilot_metrics_说明.md').write_text(explanation(report), encoding='utf8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
