"""Same-prefix engineering probe; no training or efficacy analysis.

mjlab 1.2 has no complete environment snapshot API.  Each branch constructs a
fresh environment and replays the donor's exact actions to the fork.  Equality
is checked at EVERY prefix state, including the fork, before intervention.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/g1_claim_confirmation_20261126/branch_preflight'
ENCODER_SHA = '8e6b15dcf409f51948f49c18fc04b686ba502e53586476db9c78d8c35a0fc346'
ONLINE_FIELDS = ('previous_q', 'previous_quat', 'phase', 'output', 'last_stamp',
                 'update_counts', 'initialized')


def array(value):
    if hasattr(value, 'detach'):
        return value.detach().cpu().numpy().copy()
    if hasattr(value, 'numpy'):
        return value.numpy().copy()
    return np.asarray(value).copy()


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def online_phase_state(runtime):
    result = {name: array(getattr(runtime, name)) for name in ONLINE_FIELDS}
    result.update({f'history.{i}': array(value) for i, value in enumerate(runtime.history)})
    return result


class PhaseRouter:
    """Replay reads only donor values and a control-step index after activation."""
    def __init__(self, live):
        self.live = live
        self.table = None
        self.start_stamp = None
        self.live_calls = 0
        self.replay_calls = 0

    def __deepcopy__(self, memo):
        # mjlab deep-copies each observation group; all phase terms must share
        # the same intervention switch rather than privately copied switches.
        memo[id(self)] = self
        return self

    def activate(self, table, *, start_stamp):
        value = np.asarray(table, dtype=np.float32)
        if value.ndim != 3 or value.shape[-1] != 2 or not np.isfinite(value).all():
            raise ValueError('replay requires finite [time,world,2] donor values')
        if not np.allclose(np.linalg.norm(value, axis=-1), 1., atol=2e-6):
            raise ValueError('donor phase must have unit norm')
        self.table = value.copy()
        self.table.flags.writeable = False
        self.start_stamp = int(start_stamp)

    def __call__(self, env, encoder_path):
        if self.table is None:
            self.live_calls += 1
            return self.live(env, encoder_path)
        index = int(env.common_step_counter) - self.start_stamp
        if index < 0 or index >= len(self.table):
            raise ValueError('replay index outside locked donor; refusing padding')
        if self.table.shape[1] != env.num_envs:
            raise ValueError('donor world count changed')
        self.replay_calls += 1
        return torch.tensor(self.table[index], device=env.device)


def assert_state_equal(expected, actual):
    if set(expected) != set(actual):
        raise AssertionError(f'prefix inventory changed: {sorted(set(expected) ^ set(actual))}')
    changed = [key for key in expected if not np.array_equal(
        expected[key], actual[key], equal_nan=np.asarray(expected[key]).dtype.kind in 'fc')]
    if changed:
        raise AssertionError('prefix state mismatch: ' + ', '.join(changed))
    return {'equal': True, 'field_count': len(expected)}


def native_contacts(env):
    data = env.sim.wp_data
    count = int(data.nacon.numpy()[0])
    capacity = data.contact.geom.shape[0]
    nefc = data.nefc.numpy().copy()
    if count < 0 or count >= capacity or int(nefc.max()) >= int(data.njmax):
        raise ValueError('native contact/constraint capacity reached; refusing truncation')
    result = {name: getattr(data.contact, name).numpy()[:count].copy()
              for name in ('geom', 'worldid', 'pos', 'dist', 'includemargin', 'efc_address')}
    result.update(nacon=np.asarray(count), nefc=nefc)
    return result


def raw_arrays(rows, contacts):
    if not rows or len(rows) != len(contacts):
        raise ValueError('raw states and native contact frames must be nonempty and aligned')
    arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    arrays['contact_offsets'] = np.r_[0, np.cumsum([int(row['nacon']) for row in contacts])]
    arrays['contact_nefc'] = np.stack([row['nefc'] for row in contacts])
    for key in ('geom', 'worldid', 'pos', 'dist', 'includemargin', 'efc_address'):
        arrays['contacts_' + key] = np.concatenate([row[key] for row in contacts])
    return arrays


def save_raw(path, rows, contacts):
    np.savez_compressed(path, **raw_arrays(rows, contacts))
    return dict(path=Path(path).name, sha256=sha(path), samples=len(rows))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _leaves(value, prefix, result, depth=0):
    """Inventory selected manager-owned buffers; never used to restore objects."""
    if isinstance(value, torch.Tensor) or isinstance(value, np.ndarray):
        result[prefix] = array(value)
    elif isinstance(value, torch.Generator):
        result[prefix + '.state'] = array(value.get_state())
    elif value is None or isinstance(value, (str, int, float, bool)):
        result[prefix] = np.asarray('None' if value is None else value)
    elif isinstance(value, dict):
        for key, child in value.items():
            _leaves(child, f'{prefix}.{key}', result, depth + 1)
    elif isinstance(value, (tuple, list)):
        for i, child in enumerate(value):
            _leaves(child, f'{prefix}.{i}', result, depth + 1)
    elif depth < 5 and hasattr(value, '__dict__'):
        for name, child in vars(value).items():
            if name not in ('cfg', '_env', '_entity', 'robot', '_robot', 'encoder'):
                if (isinstance(child, (torch.Tensor, torch.Generator, np.ndarray, dict, tuple, list, int, float, bool))
                        or child is None or (name == '_buffer' and hasattr(child, '__dict__'))):
                    _leaves(child, f'{prefix}.{name}', result, depth + 1)


def simulation_state(data):
    # Native .numpy() handles empty CPU vec3/quat arrays that mjlab's
    # TorchArray bridge cannot convert on the installed Warp version.
    return {'sim.' + name: array(getattr(data, name)) for name in (
        'time', 'qpos', 'qvel', 'act', 'qacc_warmstart', 'ctrl', 'qfrc_applied',
        'xfrc_applied', 'eq_active', 'mocap_pos', 'mocap_quat')}


def environment_counters(env):
    result = {}
    for name in ('episode_length_buf', 'common_step_counter', '_sim_step_counter',
                 'reset_buf', 'reset_terminated', 'reset_time_outs'):
        # mjlab creates reset_* only on its first step, rather than on reset.
        _leaves(getattr(env, name, 'UNSET'), 'env.' + name, result)
    return result


def state_inventory(env, actor):
    """Explicit audited causal state, plus manager, sensor and RNG buffers."""
    result = {'observation.actor': array(actor)}
    result.update(simulation_state(env.sim.wp_data))
    result.update(environment_counters(env))
    for name in ('action_manager', 'command_manager', 'event_manager',
                 'reward_manager', 'termination_manager', 'metrics_manager'):
        _leaves(getattr(env, name), name, result)
    obs = env.observation_manager
    for name in ('_obs_buffer', '_group_obs_term_history_buffer',
                 '_group_obs_term_delay_buffer', '_group_obs_class_instances'):
        _leaves(getattr(obs, name), 'observations.' + name, result)
    for name, sensor in env.scene.sensors.items():
        for field in ('_air_time_state', '_history_state', '_cached_data', '_cache_valid'):
            if hasattr(sensor, field):
                _leaves(getattr(sensor, field), f'sensor.{name}.{field}', result)
    for name in ('encoder_bias', 'joint_pos_target', 'joint_vel_target', 'joint_effort_target'):
        result['robot.' + name] = array(getattr(env.scene['robot'].data, name))
    result.update({'online.' + k: v for k, v in online_phase_state(env._claim_online_phase).items()})
    result.update({'contacts.' + k: v for k, v in native_contacts(env).items()})
    result['rng.python'] = np.asarray(repr(random.getstate()))
    state = np.random.get_state()
    result['rng.numpy'] = np.asarray(repr((state[0], state[1].tolist(), *state[2:])))
    result['rng.torch_cpu'] = array(torch.get_rng_state())
    if torch.cuda.is_available():
        for i, value in enumerate(torch.cuda.get_rng_state_all()):
            result[f'rng.torch_cuda.{i}'] = array(value)
    return result


def physical_inventory(env):
    from scripts.g1_rough_confirmation_experiment_20261028 import physical_snapshot
    result = physical_snapshot(env)
    for name in sorted(env.sim.expanded_fields):
        result['expanded.' + name] = array(getattr(env.sim.model, name))
    result['env_origins'] = array(env.scene.env_origins)
    result['terrain_levels'] = array(env.scene.terrain.terrain_levels)
    result['terrain_types'] = array(env.scene.terrain.terrain_types)
    return result


def configure_runtime():
    # These helpers configure process-local Unicode/Windows compatibility only.
    from scripts import smoke_g1_gpu_env  # noqa: F401
    from src.tasks.velocity.phasor.mujoco_io import install_mjlab_scene_xml_unicode_compat
    install_mjlab_scene_xml_unicode_compat()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_online(encoder, num_envs, device):
    from scripts.g1_stateful_phase import PhaseNet
    from scripts.g1_stateful_online import OnlinePhase
    if sha(encoder) != ENCODER_SHA:
        raise ValueError('sealed E checkpoint hash mismatch')
    saved = torch.load(encoder, map_location='cpu', weights_only=False)
    if (saved['seed'], saved['row'], saved['completed_updates'], saved['mode']) != (
            20261026, 'observer_sensors_mixed', 2000, 'observer'):
        raise ValueError('sealed E identity mismatch')
    with torch.random.fork_rng(devices=[]):
        model = PhaseNet(64, 'observer')
        model.load_state_dict(saved['model'], strict=True)
    return OnlinePhase(model, saved['mean'], saved['std'], num_envs=num_envs, device=device)


def make_cfg(router, encoder, num_envs, terrain_seed, seed, horizon):
    from mjlab.managers.event_manager import EventTermCfg
    from scripts.g1_phase_adaptation_20261024 import make_cfg as original_cfg
    from scripts.g1_rough_confirmation_experiment_20261028 import deterministic_terrain
    # Preserve the original 98-dimensional actor and native rough terrain recipe.
    cfg = original_cfg('flat', 'clock', seed, play=True, num_envs=num_envs, horizon=horizon)
    native = original_cfg('rough', 'clock', seed, play=True, num_envs=num_envs, horizon=horizon)
    cfg.scene.terrain = deepcopy(native.scene.terrain)
    generator = cfg.scene.terrain.terrain_generator
    generator.seed = terrain_seed
    generator.curriculum = False
    generator.num_rows, generator.num_cols, generator.size = 1, 5, (32., 16.)
    rough = deepcopy(generator.sub_terrains['random_rough'])
    rough.proportion, rough.noise_range, rough.noise_step = 1., (.02, .10), .02
    rough.horizontal_scale, rough.vertical_scale, rough.border_width = .1, .005, .25
    generator.sub_terrains = {'random_rough': rough}
    cfg.sim.mujoco.ccd_iterations = cfg.sim.contact_sensor_maxmatch = 500
    cfg.sim.njmax, cfg.sim.nconmax = 1500, 128
    terrain_event = EventTermCfg(func=deterministic_terrain, mode='reset')
    cfg.events = {'randomize_terrain': terrain_event,
                  **{k: v for k, v in cfg.events.items() if k != 'randomize_terrain'}}
    for group in ('actor', 'critic'):
        cfg.observations[group].terms['phase'] = replace(
            cfg.observations[group].terms['phase'], func=router,
            params={'encoder_path': str(encoder)})
    assert list(cfg.observations['actor'].terms) == [
        'base_ang_vel', 'projected_gravity', 'command', 'phase', 'joint_pos', 'joint_vel', 'actions']
    return cfg


def _digest(state):
    value = hashlib.sha256()
    for key, data in sorted(state.items()):
        value.update(key.encode())
        value.update(str(data.shape).encode())
        value.update(str(data.dtype).encode())
        value.update(np.ascontiguousarray(data).tobytes())
    return value.hexdigest()


def probe(*, encoder, policy, output, device='cpu', num_envs=2,
          warmup_steps=10, window_steps=10, terrain_seed=20262651,
          eval_seed=20262661, delta_vy=.3):
    configure_runtime()
    from mjlab.envs import ManagerBasedRlEnv
    from src.tasks.velocity.mdp.observations import _joint_positions_in_order
    from src.tasks.velocity.phasor.data import G1_JOINT_ORDER
    import onnxruntime as ort
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(policy), sess_options=options, providers=['CPUExecutionProvider'])
    if session.get_inputs()[0].shape != [1, 98]:
        raise ValueError('policy must accept the original [1,98] actor')
    record = dict(status='RUNNING', scope='engineering pilot; no efficacy analysis',
                  started_at=datetime.now(timezone.utc).isoformat(), device=device,
                  num_envs=num_envs, warmup_steps=warmup_steps, window_steps=window_steps,
                  terrain_seed=terrain_seed, eval_seed=eval_seed, delta_vy=delta_vy,
                  encoder=str(encoder), encoder_sha256=sha(encoder),
                  policy=str(policy), policy_sha256=sha(policy), script_sha256=sha(__file__),
                  restoration='fresh construction + exact donor prefix actions; no snapshot claim',
                  packages={name: importlib.metadata.version(name) for name in (
                      'torch', 'numpy', 'mujoco', 'mjlab', 'mujoco-warp', 'warp-lang', 'onnxruntime')},
                  transitions=0, branches={}, PPO_updates=0, optimizer_steps=0)
    write(output / 'manifest.json', record)
    prefixes, donor_actions, donor_phases = [], [], []
    physical = None
    donor_window = None
    env = None
    name = None
    trajectory_rows, trajectory_contacts, raw, contacts = [], [], [], []
    state = None
    try:
        for name in ('live_sham', 'replay_sham', 'live_push', 'replay_push'):
            trajectory_rows, trajectory_contacts, raw, contacts = [], [], [], []
            state = None
            seed_all(20261126)
            def live(current, encoder_path):
                runtime = getattr(current, '_claim_online_phase', None)
                if runtime is None:
                    runtime = load_online(encoder_path, num_envs=current.num_envs, device=current.device)
                    current._claim_online_phase = runtime
                robot = current.scene['robot']
                return runtime.observe(_joint_positions_in_order(robot, robot.data.joint_pos, G1_JOINT_ORDER),
                                       robot.data.root_link_quat_w, current.common_step_counter)
            router = PhaseRouter(live)
            cfg = make_cfg(router, encoder, num_envs, terrain_seed, 20261126,
                           (warmup_steps + window_steps) * .02 + .2)
            env = ManagerBasedRlEnv(cfg=cfg, device=device)
            for i in range(num_envs):
                seed_all(eval_seed + i)
                env.reset(seed=eval_seed + i, env_ids=torch.tensor([i], device=device))
            # Manager setup may have called E before reset. Explicitly reset all
            # causal caches once, then recompute the common initial observation.
            env._claim_online_phase.reset()
            env.observation_manager._obs_buffer = None
            current_physical = physical_inventory(env)
            if physical is None:
                physical = current_physical
                np.savez_compressed(output / 'physical_state.npz', **physical)
                record['physical_state_sha256'] = sha(output / 'physical_state.npz')
            else:
                assert_state_equal(physical, current_physical)
            phase_call_start = None
            for step in range(warmup_steps + window_steps + 1):
                env.command_manager.get_command('twist')[:] = torch.tensor([.5, 0., 0.], device=device)
                env.observation_manager._obs_buffer = None
                actor = array(env.observation_manager.compute()['actor']).astype(np.float32)
                phase = array(router(env, str(encoder)))
                np.testing.assert_array_equal(actor[:, 9:11], phase)
                if step <= warmup_steps:
                    state = state_inventory(env, actor)
                    if name == 'live_sham':
                        prefixes.append(state)
                    else:
                        assert_state_equal(prefixes[step], state)
                if step == warmup_steps:
                    if name.startswith('replay'):
                        router.activate(np.stack(donor_phases), start_stamp=env.common_step_counter)
                    phase_call_start = router.live_calls
                    # Sham executes the identical write/forward/sense procedure.
                    robot = env.scene['robot']
                    velocity = robot.data.root_link_vel_w.clone()
                    velocity[:, 1] += delta_vy if name.endswith('push') else 0.
                    robot.write_root_link_velocity_to_sim(velocity)
                    env.sim.forward()
                    env.sim.sense()
                    env.observation_manager._obs_buffer = None
                    actor = array(env.observation_manager.compute()['actor']).astype(np.float32)
                    phase = array(router(env, str(encoder)))
                action = np.concatenate([session.run(None, {session.get_inputs()[0].name: row[None]})[0]
                                         for row in actor]).astype(np.float32)
                if not np.isfinite(actor).all() or not np.isfinite(action).all():
                    raise ValueError('nonfinite policy observation/action')
                if step < warmup_steps:
                    if name == 'live_sham':
                        donor_actions.append(action.copy())
                    else:
                        np.testing.assert_array_equal(action, donor_actions[step])
                        action = donor_actions[step].copy()
                robot = env.scene['robot']
                row = dict(time=step*.02, observation=actor, phase=phase,
                           action=action, qpos=array(env.sim.data.qpos), qvel=array(env.sim.data.qvel),
                           root_position=array(robot.data.root_link_pos_w),
                           root_quaternion=array(robot.data.root_link_quat_w),
                           root_velocity_world=array(robot.data.root_link_vel_w),
                           episode_step=array(env.episode_length_buf))
                contact_frame = native_contacts(env)
                trajectory_rows.append(row)
                trajectory_contacts.append(contact_frame)
                if step >= warmup_steps:
                    if name == 'live_sham':
                        donor_phases.append(phase.copy())
                    raw.append(dict(row, time=(step-warmup_steps)*.02))
                    contacts.append(contact_frame)
                if step == warmup_steps + window_steps:
                    break
                record['step_in_flight'] = True
                outcome = env.step(torch.tensor(action, device=device))
                record['step_in_flight'] = False
                record['transitions'] += num_envs
                if bool(outcome[2].any()) or bool(outcome[3].any()):
                    termination_path = output / (name + '.termination.npz')
                    np.savez_compressed(termination_path, terminated=array(outcome[2]),
                        timed_out=array(outcome[3]), step=np.asarray(step+1),
                        post_step_auto_reset_qpos=array(env.sim.data.qpos),
                        post_step_auto_reset_qvel=array(env.sim.data.qvel))
                    record['termination'] = dict(path=termination_path.name, sha256=sha(termination_path),
                        branch=name, step=step+1, post_step_state_semantics='mjlab has already automatically reset terminated worlds')
                    raise RuntimeError(f'{name} terminated/reset at step {step+1}; invalid fixed-prefix pilot')
            arrays = raw_arrays(raw, contacts)
            if name == 'live_sham':
                donor_window = arrays
                np.savez_compressed(output / 'locked_donor_phase.npz', phase=np.stack(donor_phases))
                record['donor_phase_sha256'] = sha(output / 'locked_donor_phase.npz')
            elif name == 'replay_sham' or delta_vy == 0.:
                assert_state_equal(donor_window, arrays)
            if name.startswith('replay') and router.live_calls != phase_call_start:
                raise AssertionError('replay read recipient body through live phase after fork')
            np.savez_compressed(output / (name + '.npz'), **arrays)
            full_raw = save_raw(output / (name + '.full.npz'), trajectory_rows, trajectory_contacts)
            record['branches'][name] = dict(status='PASS', raw_sha256=sha(output / (name + '.npz')),
                full_raw=full_raw,
                prefix_states_checked=len(prefixes), prefix_field_count=len(prefixes[-1]),
                fork_digest=_digest(prefixes[-1]), live_phase_calls_after_fork=router.live_calls-phase_call_start,
                replay_phase_calls=router.replay_calls, samples=len(raw))
            write(output / 'manifest.json', record)
            print(json.dumps({'branch': name, 'status': 'PASS', 'transitions': record['transitions']}), flush=True)
            env.close()
            env = None
            gc.collect()
        write(output / 'prefix_inventory.json', {key: {'shape': list(value.shape), 'dtype': str(value.dtype)}
                                               for key, value in prefixes[-1].items()})
        np.savez_compressed(output / 'fork_audit_state.npz', **prefixes[-1])
        record.update(status='PASS', sham_replay_exact=True,
                      conclusion='engineering identity only; no treatment effects estimated')
    except BaseException as error:
        record.update(status='FAILED', error=repr(error), traceback=traceback.format_exc())
        if trajectory_rows:
            record['partial_raw'] = save_raw(output / (name + '.partial.npz'),
                                              trajectory_rows, trajectory_contacts)
            record['partial_raw']['semantics'] = 'states/actions before failed or terminating step; terminal auto-reset state is separately labelled'
        if raw:
            record['partial_window_raw'] = save_raw(output / (name + '.window.partial.npz'), raw, contacts)
        if state is not None:
            np.savez_compressed(output / 'last_checked_prefix_state.npz', **state)
        raise
    finally:
        if env is not None:
            env.close()
        record['ended_at'] = datetime.now(timezone.utc).isoformat()
        write(output / 'manifest.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('engineering', 'pilot'))
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--encoder', type=Path)
    parser.add_argument('--policy', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--delta-vy', type=float, default=.3)
    args = parser.parse_args()
    if args.encoder is None or args.policy is None:
        from scripts.g1_claim_confirmation_20261126.assets import resolve_assets
        assets = resolve_assets(policy_id='learned_20271301')
        args.encoder = Path(assets['encoder']) if args.encoder is None else args.encoder
        args.policy = Path(assets['policy']) if args.policy is None else args.policy
    options = dict(num_envs=2, warmup_steps=10, window_steps=10) if args.mode == 'engineering' else dict(
        num_envs=1, warmup_steps=250, window_steps=150)
    output = args.output or OUT / (args.mode + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    print(json.dumps(probe(encoder=args.encoder, policy=args.policy, output=output,
                           device=args.device, delta_vy=args.delta_vy, **options)))


if __name__ == '__main__':
    main()
