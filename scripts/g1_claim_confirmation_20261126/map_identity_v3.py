"""CPU geometry preparation and historical hfield identity inventory.

This module never creates an mjlab environment or advances a simulator. CPU
MjSpec compilation produces candidate physical identities; the split lock
stays DRAFT until the actual runtime has independently matched these arrays.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[2]
PROTOCOL_SHA256="1f627316677f0601d84ba3b6da8f2fa5ac1d681828a2df2d6eceaa92de2af8a9"
PHYSICAL_FIELDS=("hfield_data","hfield_size","hfield_nrow","hfield_ncol","hfield_adr",
    "geom_pos","geom_quat","geom_type","geom_dataid","geom_bodyid","body_pos","body_quat")
REQUIRED=("hfield_data","hfield_size","hfield_nrow","hfield_ncol","hfield_adr",
    "geom_pos","geom_type","geom_dataid")


def sha256(path):
    with Path(path).open("rb")as stream:return hashlib.file_digest(stream,"sha256").hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def load_protocol(path,expected_sha256):
    if sha256(path)!=expected_sha256:raise ValueError("map protocol hash changed")
    protocol=json.loads(Path(path).read_text(encoding="utf-8"))
    if (protocol.get("schema")!="g1.claim.original_claim_confirmation.v2" or protocol.get("protocol_revision")!=3
            or protocol.get("status")!="LOCKED_BEFORE_SOURCE_TRAINING"):
        raise ValueError("expected locked revision-3 original claim protocol")
    terrain=protocol["paired_training"]["training_terrain"]
    if (terrain["map_pack_seed"],terrain["rows"],terrain["columns"],terrain["type"])!=(20281701,2,4,"random_rough"):
        raise ValueError("locked terrain pack shape or training seed differs")
    return protocol


def pack_plan(protocol):
    return [dict(split="training",map_seed=protocol["paired_training"]["training_terrain"]["map_pack_seed"]),
        *[dict(split=split,map_seed=seed)for split in ("calibration","validation","test")
            for seed in protocol["map_splits"][split]["map_seeds"]]]


def identity_from_arrays(values,*,expected_tiles=None):
    """Use exactly the runtime per-tile nrow/ncol/size/data hash convention."""
    import numpy as np
    from scripts.g1_claim_confirmation_20261126.paired_runtime import _state_hash
    if not set(REQUIRED)<=set(values):raise ValueError("physical snapshot lacks complete hfield/geometry arrays")
    arrays={key:np.asarray(values[key])for key in REQUIRED}
    if any(array.dtype.hasobject or not np.isfinite(array).all()for array in arrays.values()):
        raise ValueError("nonfinite or object physical arrays")
    hf_count=len(arrays["hfield_nrow"])
    for key in ("hfield_ncol","hfield_adr"):
        if arrays[key].shape!=(hf_count,):raise ValueError("invalid hfield index array shape")
    if arrays["hfield_nrow"].shape!=(hf_count,) or arrays["hfield_size"].shape!=(hf_count,4):
        raise ValueError("invalid hfield dimensions or size array")
    geom=np.flatnonzero(arrays["geom_type"]==1)  # MuJoCo mjGEOM_HFIELD.
    if expected_tiles is not None and len(geom)!=expected_tiles:
        raise ValueError("expected exactly eight physical hfield tiles" if expected_tiles==8 else "unexpected tile count")
    if not len(geom):return dict(tile_sha256=[],tiles=[],physical_hfield_count=0)
    if arrays["geom_pos"].shape!=(len(arrays["geom_type"]),3) or arrays["geom_dataid"].shape!=(len(arrays["geom_type"]),):
        raise ValueError("invalid geometry-to-hfield mapping shape")
    geom=sorted(geom,key=lambda i:tuple(float(x)for x in arrays["geom_pos"][i,:2]))
    tiles=[]
    for index in geom:
        field=int(arrays["geom_dataid"][index])
        if not 0<=field<hf_count:raise ValueError("geometry references nonexistent hfield")
        rows,columns,start=(int(arrays[key][field])for key in ("hfield_nrow","hfield_ncol","hfield_adr"))
        if rows<2 or columns<2 or start<0 or start+rows*columns>len(arrays["hfield_data"]):
            raise ValueError("hfield data slice is outside stored arrays")
        parts=dict(nrow=np.asarray(rows,dtype=np.int64),ncol=np.asarray(columns,dtype=np.int64),
            size=arrays["hfield_size"][field].copy(),
            data=arrays["hfield_data"][start:start+rows*columns].reshape(rows,columns).copy())
        tiles.append(dict(geom_id=int(index),hfield_id=field,position=arrays["geom_pos"][index].tolist(),
            tile_sha256=_state_hash(parts)))
    return dict(tile_sha256=[row["tile_sha256"]for row in tiles],tiles=tiles,physical_hfield_count=len(tiles))


def inventory_prior(roots,*,excluded_roots):
    """Read actual stored physics NPZ files; never infer a hash from a map seed."""
    import numpy as np
    excluded=[Path(p).resolve()for p in excluded_roots]
    paths=sorted({p.resolve()for root in roots for p in Path(root).rglob("*.npz")
        if ("physic"in p.name.lower()or"physical"in p.name.lower())},key=str)
    records=[];excluded_files=[];tiles=[];cache={};errors=0;non_terrain=0
    archives=[];archive_members=0
    def inspect(source,digest,loader):
        nonlocal errors,non_terrain
        try:
            if digest in cache:identity=cache[digest]
            else:
                with np.load(loader(),allow_pickle=False)as raw:
                    values={key:raw[key]for key in raw.files}
                robot_keys={"body_mass","body_ipos","body_inertia","geom_friction","dof_damping","dof_armature"}
                if "hfield_data"not in values and robot_keys<=set(values):
                    identity=dict(tile_sha256=[],non_terrain_robot_metadata=True)
                else:identity=identity_from_arrays(values)
                cache[digest]=identity
            if identity.get("non_terrain_robot_metadata"):
                non_terrain+=1;status="NON_TERRAIN_ROBOT_ATTRIBUTES"
            else:status="HASHED"if identity["tile_sha256"]else"NO_HFIELD"
            records.append(dict(path=source,sha256=digest,status=status,tile_sha256=identity["tile_sha256"]))
            tiles.extend(identity["tile_sha256"])
        except Exception as error:
            errors+=1
            records.append(dict(path=source,sha256=digest,status="UNRESOLVED",reason=repr(error)))
    for path in paths:
        if any(path.is_relative_to(p)for p in excluded):
            excluded_files.append(str(path));continue
        inspect(str(path),sha256(path),lambda p=path:p)
    archive_paths=sorted({p.resolve()for root in roots for p in Path(root).rglob("*")
        if p.is_file() and p.name.endswith((".tar",".tar.gz",".tgz"))},key=str)
    for path in archive_paths:
        if any(path.is_relative_to(p)for p in excluded):
            excluded_files.append(str(path));continue
        item=dict(path=str(path),sha256=sha256(path),physics_members=0,status="SCANNED")
        try:
            # Streaming avoids extracting or materializing multi-GB archives.
            with tarfile.open(path,mode="r|*")as archive:
                for member in archive:
                    name=Path(member.name).name.lower()
                    if member.isfile()and name.endswith(".npz")and("physic"in name or"physical"in name):
                        stream=archive.extractfile(member)
                        if stream is None:raise ValueError("physical member is not readable")
                        payload=stream.read()
                        digest=hashlib.sha256(payload).hexdigest()
                        inspect(str(path)+"::"+member.name,digest,lambda data=payload:io.BytesIO(data))
                        item["physics_members"]+=1;archive_members+=1
        except Exception as error:
            errors+=1;item.update(status="UNRESOLVED",reason=repr(error))
        archives.append(item)
    return dict(schema="g1.claim.prior_physical_tile_inventory.v1",created_at=datetime.now(timezone.utc).isoformat(),
        roots=[str(Path(p).resolve())for p in roots],candidate_files=len(records),
        readable_physical_files=sum(r["status"]in("HASHED","NO_HFIELD")for r in records),
        non_terrain_metadata_files=non_terrain,unresolved_files=errors,coverage_complete=errors==0,
        coverage_scope="Existing filesystem NPZ files and TAR/TAR.GZ/TGZ members whose filenames contain physic or physical under the explicit roots. This is not a claim that all past experiments saved physical arrays.",
        unrecorded_or_external_physical_maps="UNKNOWN",archived_members_scanned=True,archives=archives,
        archive_physics_members=archive_members,
        excluded_roots=[str(p)for p in excluded],excluded_files=excluded_files,
        tile_sha256=sorted(set(tiles)),tile_occurrences=len(tiles),unique_physics_file_sha256=len(cache),files=records)


def candidate_split_lock(protocol,protocol_sha256,candidates,prior):
    plan=pack_plan(protocol)
    expected={(row["split"],row["map_seed"])for row in plan}
    if len(candidates)!=len(plan)or{(r["split"],r["map_seed"])for r in candidates}!=expected:
        raise ValueError("candidate map packs differ from locked split plan")
    all_hashes=[];packs={"calibration":{},"validation":{},"test":{}}
    for row in candidates:
        hashes=row["tile_sha256"]
        if len(hashes)!=8:raise ValueError("every candidate pack must contain eight tiles")
        all_hashes.extend(hashes)
        item=dict(map_seed=row["map_seed"],tile_sha256=hashes)
        if row["split"]=="training":packs["training"]=item
        else:packs[row["split"]][str(row["map_seed"])]=item
    duplicates=[value for value,count in Counter(all_hashes).items()if count>1]
    overlap=sorted(set(all_hashes)&set(prior["tile_sha256"]))
    status="COLLISION"if duplicates or overlap else"DRAFT_REQUIRES_RUNTIME_VERIFICATION"
    return dict(schema="g1.claim.map_split_identity.v1",status=status,overall_protocol_sha256=protocol_sha256,
        candidate_pack_count=len(candidates),candidate_tile_count=len(all_hashes),packs=packs,
        prior_map_tile_sha256=prior["tile_sha256"],prior_inventory_coverage_complete=prior["coverage_complete"],
        cross_split_or_pack_duplicates=duplicates,historical_overlap=overlap,runtime_verified=False,
        runtime_verification="PENDING: CPU geometry candidate hashes must match the true runtime's terrain_tile_identity output before this can become PASS.",
        prior_coverage_boundary=prior.get("coverage_scope","explicit supplied physical snapshots"))


def _pack_by_key(candidate,pack_key):
    if pack_key=="training":return candidate["packs"]["training"]
    parts=pack_key.split(":")
    if len(parts)!=2 or parts[0]not in("calibration","validation","test")or parts[1]not in candidate["packs"][parts[0]]:
        raise ValueError("pack key is outside the frozen map split")
    return candidate["packs"][parts[0]][parts[1]]


def _json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def verify_runtime_pack(candidate,pack_key,actual_identity):
    """Compare a true runtime identity before its first observation; no rollout."""
    if (candidate.get("status")not in("DRAFT_REQUIRES_RUNTIME_VERIFICATION","PASS")
            or candidate.get("cross_split_or_pack_duplicates")or candidate.get("historical_overlap")):
        raise ValueError("candidate split has not passed physical disjointness")
    pack=_pack_by_key(candidate,pack_key)
    actual=actual_identity.get("tile_sha256")
    if actual!=pack["tile_sha256"] or len(actual or[])!=8:
        raise ValueError("runtime hfield tile identities differ from the locked CPU physical candidate")
    return dict(schema="g1.claim.runtime_pack_identity.v1",status="PASS",pack_key=pack_key,
        map_seed=pack["map_seed"],overall_protocol_sha256=candidate["overall_protocol_sha256"],
        candidate_pack_sha256=_json_hash(pack),actual_identity_sha256=_json_hash(actual_identity),
        tile_sha256=actual.copy(),tiles_verified=8,
        verification_scope="Exact equality of eight nrow/ncol/size/data hashes computed from true runtime physical arrays; caller must bind the actual runtime evidence path and SHA.")


def summarize_runtime_receipts(candidate,receipts):
    expected=["training",*[f"{split}:{seed}"for split in("calibration","validation","test")
        for seed in candidate["packs"][split]]]
    keys=[]
    for receipt in receipts:
        key=receipt["pack_key"]
        if key in keys:raise ValueError("duplicate runtime pack receipt")
        pack=_pack_by_key(candidate,key)
        if (receipt.get("status")!="PASS"or receipt.get("overall_protocol_sha256")!=candidate["overall_protocol_sha256"]
                or receipt.get("candidate_pack_sha256")!=_json_hash(pack)or receipt.get("tile_sha256")!=pack["tile_sha256"]):
            raise ValueError("runtime pack receipt is not bound to this candidate")
        keys.append(key)
    pending=[key for key in expected if key not in keys]
    return dict(schema="g1.claim.runtime_map_verification_progress.v1",status="ALL_PACKS_VERIFIED"if not pending else"PARTIAL",
        verified_pack_keys=keys,pending_pack_keys=pending,training_pack_verified="training"in keys,
        all_packs_runtime_verified=not pending,candidate_status_unchanged=candidate["status"],
        rule="Each pack is checked from true runtime arrays before its first observation; zero-step construction does not expose test outcomes.")


def native_geometry_candidate(protocol,map_seed,output):
    """Compile terrain-only CPU geometry; no Entity, environment or MjData."""
    import numpy as np
    import mujoco
    from mjlab.terrains.config import ROUGH_TERRAINS_CFG
    from mjlab.terrains.terrain_generator import TerrainGenerator
    terrain=protocol["paired_training"]["training_terrain"]
    cfg=deepcopy(ROUGH_TERRAINS_CFG)
    cfg.seed=map_seed;cfg.curriculum=False;cfg.num_rows=2;cfg.num_cols=4
    cfg.size=tuple(terrain["size_m"])
    rough=deepcopy(cfg.sub_terrains["random_rough"])
    rough.proportion=1.;rough.noise_range=tuple(terrain["noise_range_m"]);rough.noise_step=terrain["noise_step_m"]
    rough.horizontal_scale=terrain["horizontal_scale_m"];rough.vertical_scale=terrain["vertical_scale_m"]
    rough.border_width=terrain["border_width_m"]
    cfg.sub_terrains={"random_rough":rough}
    spec=mujoco.MjSpec()
    generator=TerrainGenerator(cfg,device="cpu")
    generator.compile(spec)
    model=spec.compile()
    arrays={key:np.asarray(getattr(model,key)).copy()for key in PHYSICAL_FIELDS}
    identity=identity_from_arrays(arrays,expected_tiles=8)
    path=Path(output);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError("preserve existing CPU geometry candidate")
    np.savez_compressed(path,**arrays,terrain_origins=generator.terrain_origins.copy())
    return dict(identity,geometry_npz=str(path.resolve()),geometry_npz_sha256=sha256(path),
        status="CPU_COMPILED_GEOMETRY_NOT_RUNTIME_VERIFIED",simulator_constructed=False,simulator_steps=0)


def prepare(protocol_path,protocol_sha256,output,*,prior_roots,excluded_roots):
    protocol=load_protocol(protocol_path,protocol_sha256)
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    prior=inventory_prior(prior_roots,excluded_roots=excluded_roots)
    write_json(output/"prior_inventory.json",prior)
    candidates=[]
    for job in pack_plan(protocol):
        identity=native_geometry_candidate(protocol,job["map_seed"],output/"cpu_geometry"/f"pack_{job['map_seed']}.npz")
        candidates.append(dict(job,**identity))
        write_json(output/"candidate_packs.json",candidates)
    lock=candidate_split_lock(protocol,protocol_sha256,candidates,prior)
    lock.update(overall_protocol_path=str(Path(protocol_path).resolve()),prior_inventory_path=str(output/"prior_inventory.json"),
        prior_inventory_sha256=sha256(output/"prior_inventory.json"),candidate_packs_path=str(output/"candidate_packs.json"),
        candidate_packs_sha256=sha256(output/"candidate_packs.json"),generator_code_sha256=sha256(__file__),
        packages={name:importlib.metadata.version(name)for name in ("mjlab","mujoco","numpy","scipy")})
    write_json(output/"candidate_split_lock.json",lock)
    return lock


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--protocol-sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--prior-roots",type=Path,nargs="+",required=True)
    parser.add_argument("--exclude-roots",type=Path,nargs="*",default=[])
    args=parser.parse_args()
    result=prepare(args.protocol,args.protocol_sha256,args.output,prior_roots=args.prior_roots,excluded_roots=args.exclude_roots)
    print(json.dumps({key:result[key]for key in ("status","candidate_pack_count","candidate_tile_count","runtime_verified")},indent=2))


if __name__=="__main__":main()
