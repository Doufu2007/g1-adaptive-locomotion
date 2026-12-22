"""Read sealed legacy assets without changing their directories."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / 'results/g1_claim_confirmation_20261126'
ARCHIVES = ROOT / 'deliveries/g1_phase_supplement_gpu_20261106/raw_archives'
E_RELATIVE = ('deliveries/g1_stateful_phase_20261025/snapshot/results/'
              'g1_stateful_phase_20261025/training/'
              'observer_sensors_mixed_seed20261026/final.pt')
E_SHA = '8e6b15dcf409f51948f49c18fc04b686ba502e53586476db9c78d8c35a0fc346'


def sha256(path: Path) -> str:
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def extract_verified_member(archive: Path, member: str, digest: str, output: Path) -> Path:
    """Copy one regular member by explicit destination, never using tar.extract."""
    output = Path(output)
    if output.exists():
        if output.is_file() and sha256(output) == digest:
            return output
        raise FileExistsError(f'preserving different existing asset: {output}')
    with tarfile.open(archive, 'r:') as source:
        info = source.getmember(member)
        if not info.isfile() or info.size > 128 * 1024**2:
            raise ValueError('asset member must be a bounded regular file')
        with source.extractfile(info) as stream:
            value = stream.read()
    if hashlib.sha256(value).hexdigest() != digest:
        raise ValueError('archive member SHA256 mismatch')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as stream:
        stream.write(value)
    return output


def resolve_assets(policy_id: str = 'learned_20271301', asset_dir: Path | None = None) -> dict:
    if policy_id not in [f'learned_{seed}' for seed in range(20271301, 20271309)]:
        raise ValueError('mechanism pilot policy is outside the archived learned matrix')
    cache = OUTPUT / 'assets' if asset_dir is None else Path(asset_dir)
    index_path = ARCHIVES / 'gpu_raw_main.index.json'
    items = json.loads(index_path.read_text(encoding='utf8'))['files']
    prefix = f'remote_output/formal_recovery_gpu_01/training/{policy_id}/'
    selected = {}
    for filename, key in [('policy_752.onnx', 'policy'), ('model_752.pt', 'checkpoint'),
                          ('manifest.json', 'training_manifest')]:
        matches = [item for item in items if item['path'] == prefix + filename]
        if len(matches) != 1:
            raise ValueError(f'missing or ambiguous archived asset: {prefix + filename}')
        item = matches[0]
        path = extract_verified_member(ARCHIVES / 'gpu_raw_main.tar', item['path'],
                                       item['sha256'], cache / policy_id / filename)
        selected[key], selected[key + '_sha256'] = path, item['sha256']
    encoder = ROOT / E_RELATIVE
    if not encoder.is_file() or sha256(encoder) != E_SHA:
        raise ValueError('sealed E checkpoint missing or changed')
    selected.update(encoder=encoder, encoder_sha256=E_SHA, policy_id=policy_id,
                    archive_index=index_path, archive_index_sha256=sha256(index_path),
                    provenance='November 6 completed supplement; fixed source9900 and fixed E',
                    actor_observation_dim=98, critic_observation_dim=113, phase_slice=[9, 11])
    return selected


def verify_archives() -> dict:
    manifests = []
    for name in ('gpu_raw_main', 'gpu_raw_tail', 'gpu_inputs'):
        index = ARCHIVES / f'{name}.index.json'
        record = json.loads(index.read_text(encoding='utf8'))
        expected = record.get('archive_sha256')
        archive = ARCHIVES / f'{name}.tar'
        actual = sha256(archive)
        if expected is None:
            # Some historical index versions use the generic sha256 key.
            expected = record.get('sha256')
        if expected is None or actual != expected:
            raise ValueError(f'archive hash missing or mismatched: {name}')
        manifests.append(dict(path=str(archive), sha256=actual, bytes=archive.stat().st_size,
                              index=str(index), index_sha256=sha256(index)))
    return dict(status='PASS', checked_at=datetime.now(timezone.utc).isoformat(), archives=manifests)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy-id', default='learned_20271301')
    parser.add_argument('--verify-archives', action='store_true')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.verify_archives:
        report = verify_archives()
        path = OUTPUT / 'archive_verification.json'
        if not path.exists():
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        print(json.dumps(report, ensure_ascii=False))
    else:
        result = resolve_assets(args.policy_id)
        print(json.dumps(result, ensure_ascii=False, default=str, indent=2))


if __name__ == '__main__':
    main()
