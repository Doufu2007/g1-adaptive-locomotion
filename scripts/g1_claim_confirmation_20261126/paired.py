"""Pure preparation/guards for four paired adaptations; NO training runtime.

No Torch, NumPy, simulator, old setup or training queue is imported here.
Native-environment construction and the training worker remain deliberately
unimplemented until budgets, maps/splits and source quality are locked.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
E_SHA = '8e6b15dcf409f51948f49c18fc04b686ba502e53586476db9c78d8c35a0fc346'
ANCHOR_CLASS = 'scripts.g1_source_anchor_ppo_20261027:SourceAnchoredPPO'
METHODS = {'phasor': ('phasor', None), 'clock_055': ('clock', .55),
           'clock_060': ('clock', .60), 'clock_070': ('clock', .70)}
ACTOR_TERMS = ('base_ang_vel', 'projected_gravity', 'command', 'phase',
               'joint_pos', 'joint_vel', 'actions')
CODE_ASSETS = ('scripts/g1_claim_confirmation_20261126/paired.py',
               'tests/test_g1_claim_paired_20261126.py',
               'scripts/g1_source_anchor_ppo_20261027.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(',', ':')).encode('utf8')).hexdigest()


def digest_valid(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def budget_checked(budget):
    value = deepcopy(budget)
    require(type(value.get('iterations')) is int and value['iterations'] > 0, 'explicit positive iterations required')
    require(type(value.get('num_envs')) is int and 1 <= value['num_envs'] <= 4096, 'explicit num_envs required')
    require(value.get('steps') == 24, 'native rollout steps must be 24')
    require(type(value.get('learning_rate')) in (int, float) and 0 < value['learning_rate'] <= .01,
            'explicit finite learning_rate required')
    expected = value['iterations']*value['num_envs']*24
    require(value.get('transitions', expected) == expected, 'budget transitions differ')
    value['transitions'] = expected
    return value


def build_cell_configs(*, source, ppo_seed, critic_seed, rollout_seed, budget,
                      base_environment, base_agent, training_terrain, fixed_e_sha256):
    """Return declarative cells, preserving all body inputs and common rewards.

    environment_common intentionally omits the two phase terms; phase_override
    specifies the only signal injection a later native adapter may perform.
    These JSON cells are not executable mjlab configurations.
    """
    require(fixed_e_sha256 == E_SHA, 'wrong fixed E identity')
    require(source.get('source_id') and digest_valid(source.get('source_sha256')), 'explicit source identity required')
    require(all(type(seed) is int and seed >= 0 for seed in (ppo_seed, critic_seed, rollout_seed)), 'explicit seeds required')
    budget = budget_checked(budget)
    env, agent = deepcopy(base_environment), deepcopy(base_agent)
    require(tuple(env['observations']['actor']['terms']) == ACTOR_TERMS, '98-dimensional actor term order changed')
    phase_terms = {}
    for group in ('actor', 'critic'):
        terms = env['observations'][group]['terms']
        require(list(terms).index('phase') == 3, 'actor/critic phase must follow the first 9 body/command inputs')
        phase_terms[group] = terms.pop('phase')
    observation_order = {group: list(env['observations'][group]['terms']) for group in ('actor', 'critic')}
    env['rewards'].pop('foot_gait', None)
    # No implicit event replacement or legacy install. The later runtime adapter
    # must define common E-cache reset housekeeping identically in all four cells.
    env['seed'] = ppo_seed
    env['scene']['num_envs'] = budget['num_envs']
    env['scene']['terrain'] = deepcopy(training_terrain)
    require(agent.get('num_steps_per_env') == 24, 'native agent rollout length changed')
    agent.update(seed=ppo_seed, max_iterations=budget['iterations'], resume=False, upload_model=False)
    agent['algorithm'].update(class_name=ANCHOR_CLASS, anchor_coefficient=.1,
                              learning_rate=budget['learning_rate'])
    require(agent['algorithm'].get('num_learning_epochs') == 5
            and agent['algorithm'].get('num_mini_batches') == 4, 'native optimizer budget must be 20 minibatches/update')
    cells = []
    for cell_id, (method, period) in METHODS.items():
        phase = dict(groups=['actor', 'critic'], column_slice=[9, 11], term_index=3,
                     method=method, period_seconds=period, fixed_e_sha256=E_SHA,
                     encoder_trainable=False, original_term_shape_and_scale=deepcopy(phase_terms))
        cell = dict(schema='g1.claim.paired_cell_spec.v1', cell_id=cell_id, method=method, period=period,
            source=deepcopy(source), ppo_seed=ppo_seed, critic_seed=critic_seed, rollout_seed=rollout_seed,
            budget=deepcopy(budget), environment_common=deepcopy(env), agent=deepcopy(agent),
            phase_override=phase, common_environment_sha256=canonical_sha256(env),
            observation_term_order=deepcopy(observation_order), phase_template_sha256=canonical_sha256(phase_terms),
            common_agent_sha256=canonical_sha256(agent), terrain_spec_sha256=canonical_sha256(training_terrain),
            fixed_e_sha256=E_SHA, training_ready=False, runtime_adapter='NOT_IMPLEMENTED',
            initialization=dict(actor='explicit source full actor state, including normalizer and distribution std',
                critic='one fresh serialized template per source/PPO seed; never source critic',
                optimizer='new empty Adam; no source optimizer',
                teacher='copy loaded source actor including normalizer; eval/frozen',
                rng='same newly captured rollout RNG state; never source RNG',
                source_kl='0.1 * mean KL(teacher || student), on each arm current observation'))
        cells.append(cell)
    validate_cell_configs(cells)
    return cells


def validate_cell_configs(cells):
    require(len(cells) == 4 and {row['cell_id'] for row in cells} == set(METHODS), 'all four distinct cells required')
    for cell in cells:
        require((cell['method'], cell['period']) == METHODS[cell['cell_id']], 'method/period identity changed')
        require(cell['fixed_e_sha256'] == E_SHA, 'fixed E differs')
        require('foot_gait' not in cell['environment_common']['rewards'], 'phase-specific foot_gait reward present')
        require(canonical_sha256(cell['environment_common']) == cell['common_environment_sha256'], 'body/environment config hash differs')
        require(canonical_sha256(cell['agent']) == cell['common_agent_sha256'], 'agent hash differs')
        for group in ('actor', 'critic'):
            require(list(cell['environment_common']['observations'][group]['terms']) == cell['observation_term_order'][group],
                    'observation term order differs: ' + group)
        require(budget_checked(cell['budget']) == cell['budget'], 'budget changed')
        phase = cell['phase_override']
        require(phase['groups'] == ['actor', 'critic'] and phase['column_slice'] == [9, 11]
                and phase['term_index'] == 3 and phase['method'] == cell['method']
                and phase['period_seconds'] == cell['period'] and phase['fixed_e_sha256'] == E_SHA
                and phase['encoder_trainable'] is False, 'phase injection changed')
        require(canonical_sha256(phase['original_term_shape_and_scale']) == cell['phase_template_sha256'],
                'original phase shape/scale differs')
        require(cell['agent']['algorithm']['class_name'] == ANCHOR_CLASS
                and cell['agent']['algorithm']['anchor_coefficient'] == .1, 'source KL differs')
    common = ('source', 'ppo_seed', 'critic_seed', 'rollout_seed', 'budget',
              'common_environment_sha256', 'common_agent_sha256', 'terrain_spec_sha256', 'fixed_e_sha256')
    common += ('observation_term_order', 'phase_template_sha256')
    for key in common:
        require(len({canonical_sha256(cell[key]) for cell in cells}) == 1, 'paired cell mismatch: ' + key)
    return dict(status='PASS', cells=4, training_started=False)


def validate_initialization_pairing(receipts):
    """Validate worker-produced receipts; this does not create or inspect tensors.

    A real worker must hash actual serialized tensors/buffers before producing
    receipts. Metadata comparison alone is not proof that loading occurred.
    """
    require(len(receipts) == 4 and {row['cell_id'] for row in receipts} == set(METHODS), 'four initialization receipts required')
    common = ('source_id', 'ppo_seed', 'source_sha256', 'source_actor_sha256',
              'initial_actor_sha256', 'source_normalizer_sha256', 'initial_actor_normalizer_sha256',
              'teacher_sha256', 'teacher_normalizer_sha256', 'initial_critic_sha256',
              'initial_critic_normalizer_sha256', 'initial_optimizer_sha256', 'initial_rng_sha256',
              'body_observation_sha256', 'initial_state_sha256', 'physics_sha256',
              'common_environment_sha256', 'common_agent_sha256', 'fixed_e_sha256')
    expected_flags = dict(optimizer_state_entries=0, source_critic_loaded=False,
        source_optimizer_loaded=False, source_rng_loaded=False, fresh_critic=True,
        teacher_frozen=True, encoder_frozen=True, encoder_in_optimizer=False,
        teacher_in_optimizer=False, anchor_coefficient=.1, training_transitions=0,
        critic_normalizer_count=0, relative_iteration=0, common_step_counter=0)
    for row in receipts:
        for key, value in expected_flags.items():
            require(type(row.get(key)) is type(value) and row[key] == value, 'initialization violates ' + key)
        for key in common:
            if key.endswith('_sha256'):
                require(digest_valid(row.get(key)), 'missing/invalid initialization hash: ' + key)
        require(row['initial_actor_sha256'] == row['source_actor_sha256'], 'initial_actor_sha256 differs from source')
        require(row['initial_actor_normalizer_sha256'] == row['source_normalizer_sha256'],
                'initial_actor_normalizer_sha256 differs from source')
        require(row['teacher_sha256'] == row['initial_actor_sha256'], 'teacher_sha256 differs from actor')
        require(row['teacher_normalizer_sha256'] == row['source_normalizer_sha256'], 'teacher_normalizer_sha256 differs')
        require(row['fixed_e_sha256'] == E_SHA, 'fixed_e_sha256 differs')
    for key in common:
        require(len({row[key] for row in receipts}) == 1, 'initialization pair mismatch: ' + key)
    return dict(status='PASS', receipts=4, training_transitions=0,
                scope='receipt comparison only; worker must independently verify actual tensor loading/freeze/optimizer membership')


def _verified_json(path, expected):
    require(Path(path).is_file() and sha256(path) == expected, 'file hash changed: ' + str(path))
    return json.loads(Path(path).read_text(encoding='utf8'))


def load_locked_job(path, expected_sha256):
    job = _verified_json(path, expected_sha256)
    require(job.get('status') == 'LOCKED', 'paired adaptation job is not locked')
    require(job.get('scope') == 'PAIRED_ADAPTATION_PREPARATION', 'wrong job scope')
    protocol = _verified_json(job['protocol_path'], job['protocol_sha256'])
    require(protocol.get('status') == 'LOCKED' and protocol.get('stage') == 'T3_PAIRED_ADAPTATION', 'paired protocol is not locked')
    validate_cell_configs(job['cells'])
    require(protocol.get('cells_sha256') == canonical_sha256(job['cells']), 'cell recipe differs from locked protocol')
    require(set(CODE_ASSETS) <= set(job['code_sha256']), 'paired code hash coverage incomplete')
    for relative, expected in job['code_sha256'].items():
        require(sha256(ROOT / relative) == expected, 'paired source code hash changed: ' + relative)
    source = job['source']
    require(protocol.get('source_checkpoint_sha256') == source['checkpoint_sha256'], 'protocol source checkpoint differs')
    require(sha256(source['checkpoint']) == source['checkpoint_sha256'], 'source checkpoint hash changed')
    manifest = _verified_json(source['manifest'], source['manifest_sha256'])
    require(manifest.get('status') == 'COMPLETED' and manifest.get('initialization') == 'fresh_random'
            and manifest.get('ancestor_sha256') == [] and not manifest.get('benchmark', False), 'source is not completed fresh training')
    require(manifest.get('source_id') == source['source_id']
            and manifest.get('completed_updates') == manifest.get('latest_checkpoint_completed_updates') == manifest.get('iterations')
            and manifest.get('latest_checkpoint_sha256') == source['checkpoint_sha256']
            and manifest.get('collected_transitions') == manifest['iterations']*manifest['num_envs']*24,
            'source checkpoint is not the completed final budget')
    quality = _verified_json(source['quality_receipt'], source['quality_receipt_sha256'])
    require(quality.get('status') == 'PASS' and quality.get('source_checkpoint_sha256') == source['checkpoint_sha256'],
            'source usability quality gate is not PASS for this checkpoint')
    require(all(cell['source']['source_sha256'] == source['checkpoint_sha256']
                and cell['source']['source_id'] == source['source_id'] for cell in job['cells']), 'cell source identity mismatch')
    return dict(status='PREPARATION_PASS', job_sha256=expected_sha256, cells=4,
                training_ready=False, runtime_adapter='NOT_IMPLEMENTED', training_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'check-job', 'train'))
    parser.add_argument('--request', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--job', type=Path)
    parser.add_argument('--job-sha256')
    args = parser.parse_args()
    try:
        if args.stage == 'prepare':
            require(args.request is not None and args.output is not None, 'prepare requires --request and --output')
            cells = build_cell_configs(**json.loads(args.request.read_text(encoding='utf8')))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open('x', encoding='utf8') as stream:
                json.dump(dict(status='DRAFT_REQUIRES_PARENT_LOCK', created_at=datetime.now(timezone.utc).isoformat(),
                    cells=cells, training_started=False, runtime_adapter='NOT_IMPLEMENTED'), stream, ensure_ascii=False, indent=2)
            print(json.dumps(dict(status='PREPARED', output=str(args.output), training_started=False)))
        else:
            require(args.job is not None and args.job_sha256 is not None, 'explicit locked job and hash required')
            receipt = load_locked_job(args.job, args.job_sha256)
            require(args.stage != 'train', 'paired training runtime is not implemented; preparation cannot launch a simulator')
            print(json.dumps(receipt))
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
