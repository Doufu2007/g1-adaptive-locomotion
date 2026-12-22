# Bounded training loop adapted from source_cohort_v2.py. Separate job and protocol identities.
import sys,os,time,shutil,traceback,json,hashlib,random
from datetime import datetime,timezone
from pathlib import Path
from copy import deepcopy
sys.path.insert(0,str(Path.cwd()))
from scripts.g1_claim_confirmation_20261126.source_cohort_v2 import (
 sha256,write_json,environment_seed_for,verify_resume_state,_module_hash,
 _canonical_hash,_restore_rng,segment_plan)
base=Path(__file__).resolve().parent
probe=False
def load_execution_job(path,digest):
    path=Path(path)
    assert path.parent==base and sha256(path)==digest and not (base/'STOP').exists()
    job=json.loads(path.read_text())
    design=json.loads((base/'design.json').read_text())
    assert job['protocol_sha256']==sha256(base/'design.json')
    name=job['source_id']
    assert job['seed']==design['seeds'][name] and job['output']==str(base/('probe_run' if probe else name))
    assert job['iterations']==9901 and job['num_envs']==4096 and job['steps']==24
    assert job['segments']==segment_plan() and job['wall_cap_seconds']==14400 and job['checkpoint_interval']==50
    assert job['engineering_only']==probe and job['code_sha256']==design['code']
    for k,v in design['code'].items():
        assert hashlib.sha256(Path(k).read_text().encode()).hexdigest()==v,k
    return dict(job,job_path=str(path),job_sha256=digest)

def run_segment(job, segment_index, device="cuda:0", *, resume_checkpoint=None, resume_sha256=None,
                attempt_index=0):
    """Execute one bounded update segment. Heavy dependencies load only here."""
    # Validate immutable job/protocol/code before any framework initialization.
    job = load_execution_job(job["job_path"], job["job_sha256"])
    num_envs, steps = job["num_envs"], job["steps"]
    checkpoint_interval, wall_cap = job["checkpoint_interval"], job["wall_cap_seconds"]
    segment = job["segments"][segment_index]
    attempt_dir = Path(job["output"]) / "segments" / segment["segment_id"] / f"attempt_{attempt_index + 1:02d}"
    attempt_dir.mkdir(parents=True, exist_ok=False)
    env = runner = None
    start = time.perf_counter()
    completed = segment["start_update"]
    attempt_transitions = 0
    last_losses = {}
    record = dict(schema="g1.off.parallel_segment.v1", status="RUNNING", source_id=job["source_id"],
        seed=job["seed"], segment_index=segment_index, attempt_index=attempt_index,
        job_path=job["job_path"], job_sha256=job["job_sha256"], protocol_sha256=job["protocol_sha256"],
        overall_protocol_sha256=job["overall_protocol_sha256"], start_update=completed,
        target_end_update=segment["end_update"], completed_updates=completed,
        collected_transitions=completed * num_envs * steps, attempt_collected_transitions=0,
        code_sha256=job["code_sha256"], runtime_asset_sha256=job["code_sha256"],
        resume_checkpoint=str(resume_checkpoint) if resume_checkpoint else None,
        resume_checkpoint_sha256=resume_sha256, environment_state="REINITIALIZED_AT_SEGMENT_BOUNDARY",
        environment_seed=environment_seed_for(job["seed"], segment_index, 10*attempt_index),
        engineering_only=job.get("engineering_only",False),source_eligible=False,
        started_at=datetime.now(timezone.utc).isoformat(), argv=sys.argv)
    write_json(attempt_dir / "manifest.json", record)
    try:
        if shutil.disk_usage(attempt_dir).free < 10 * 1024**3:
            raise RuntimeError("disk below 10 GiB training floor")
        from scripts import train  # noqa: F401
        import src.tasks  # noqa: F401
        import numpy as np
        import torch
        from dataclasses import asdict
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
        from src.tasks.velocity.phasor.mujoco_io import install_mjlab_scene_xml_unicode_compat
        from scripts.g1_claim_confirmation_20261126.sources import _config_value, require_finite, check_training_finite
        install_mjlab_scene_xml_unicode_compat()
        env_seed = record["environment_seed"]
        random.seed(env_seed); np.random.seed(env_seed); torch.manual_seed(env_seed); torch.cuda.manual_seed_all(env_seed)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        cfg = load_env_cfg("Unitree-G1-Flat")
        cfg.scene.num_envs, cfg.seed = num_envs, env_seed
        phase = cfg.observations["actor"].terms["phase"]
        if phase.params != {"period": .6, "command_name": "twist"}:
            raise ValueError("source registry clock differs from the locked 0.6s source clock")
        agent = load_rl_cfg("Unitree-G1-Flat")
        agent.seed, agent.max_iterations = job["seed"], job["iterations"]
        agent.logger, agent.upload_model, agent.resume = "tensorboard", False, False
        agent.save_interval = checkpoint_interval
        if agent.num_steps_per_env != steps:
            raise ValueError("source PPO rollout differs from the locked budget")
        task_config = _config_value(asdict(cfg))
        task_design = deepcopy(task_config); task_design.pop("seed", None)
        ppo_config = _config_value(asdict(agent))
        ppo_digest = hashlib.sha256(json.dumps(ppo_config, sort_keys=True).encode()).hexdigest()
        design_digest = hashlib.sha256(json.dumps(task_design, sort_keys=True).encode()).hexdigest()
        write_json(attempt_dir / "agent_config.json", ppo_config)
        write_json(attempt_dir / "environment_config.json", task_config)
        record.update(ppo_config_sha256=ppo_digest, task_design_sha256=design_digest,
            ppo_config_file_sha256=sha256(attempt_dir / "agent_config.json"),
            task_config_file_sha256=sha256(attempt_dir / "environment_config.json"))
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=device), clip_actions=agent.clip_actions)
        original_step = env.step
        def checked_step(actions):
            nonlocal attempt_transitions
            require_finite(actions, "source actions")
            result = original_step(actions)
            attempt_transitions += num_envs
            require_finite(result[0], "source observations")
            require_finite(result[1], "source rewards")
            return result
        env.step = checked_step
        torch.manual_seed(job["seed"] + 1000); torch.cuda.manual_seed_all(job["seed"] + 1000)
        cls = load_runner_cls("Unitree-G1-Flat") or MjlabOnPolicyRunner
        runner = cls(env, asdict(agent), str(attempt_dir), device=device)
        obs = env.get_observations()
        require_finite(obs, "source initial observations")
        if list(obs["actor"].shape) != [num_envs, 98] or list(obs["critic"].shape) != [num_envs, 113]:
            raise ValueError("source observation architecture differs from actor98/critic113")
        if resume_checkpoint is None:
            if segment_index != 0 or attempt_index != 0 or runner.alg.optimizer.state:
                raise ValueError("only the first segment starts a fresh independent source")
            root_actor = _module_hash(runner.alg.actor)
            root_critic = _module_hash(runner.alg.critic)
            initial = dict(actor=runner.alg.actor.state_dict(), critic=runner.alg.critic.state_dict(),
                           optimizer=runner.alg.optimizer.state_dict(), python_rng=random.getstate(),
                           numpy_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state_all())
            torch.save(initial, attempt_dir / "initial_state.pt")
            record.update(initial_state=str(attempt_dir / "initial_state.pt"),
                          initial_state_sha256=sha256(attempt_dir / "initial_state.pt"))
            env.unwrapped.common_step_counter = 0
        else:
            checkpoint = Path(resume_checkpoint)
            if not resume_sha256 or sha256(checkpoint) != resume_sha256:
                raise ValueError("resume checkpoint hash changed")
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state = saved["infos"]["source_cohort_state"]
            parent=json.loads((base/'design.json').read_text())['original']
            original=(job['source_id']=='new_01' and state['job_sha256']==parent['job_sha256'])
            if original:
                assert state['protocol_sha256']==parent['protocol_sha256']
                assert state['root_initial_actor_sha256']==parent['initial_actor_sha256']
                assert state['root_initial_critic_sha256']==parent['initial_critic_sha256']
                assert state['completed_updates']==(1200 if probe else 1500)
                verify_resume_state(state,dict(job,protocol_sha256=parent['protocol_sha256']),segment_index)
            else:
                verify_resume_state(state,job,segment_index)
            if not original and state["job_sha256"]!=job["job_sha256"]:raise ValueError("job mismatch")
            if saved["iter"] + 1 != state["completed_updates"]:
                raise ValueError("checkpoint iter does not match completed-update metadata")
            if state["ppo_config_sha256"] != ppo_digest or state["task_design_sha256"] != design_digest:
                raise ValueError("source task or PPO configuration changed at resume")
            for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
                require_finite(saved[key], "resume " + key)
            runner.load(str(checkpoint), strict=True, map_location=device)
            completed = state["completed_updates"]
            # RSL save uses the last zero-based iteration; learn must start at
            # the next unexecuted update, hence completed rather than saved iter.
            runner.current_learning_iteration = completed
            runner.alg.learning_rate = float(state["learning_rate"])
            env.unwrapped.common_step_counter = state["common_step_counter"]
            opt_state=runner.alg.optimizer.state_dict()
            if original:
                assert _canonical_hash(saved['optimizer_state_dict'])==state['optimizer_sha256']
                assert isinstance(runner.alg.optimizer,torch.optim.Adam)
                assert len(opt_state['param_groups'])==len(saved['optimizer_state_dict']['param_groups'])
                for current,prior in zip(opt_state['param_groups'],saved['optimizer_state_dict']['param_groups']):
                    extra=set(current)-set(prior)
                    print('ADAM schema extra',extra,flush=True)
                    assert extra=={'decoupled_weight_decay'} and current['decoupled_weight_decay'] is False
                    assert prior['weight_decay']==current['weight_decay']==0
                record['optimizer_extended_hash']=_canonical_hash(opt_state)
                opt_state=dict(opt_state,param_groups=[{k:v for k,v in g.items() if k!='decoupled_weight_decay'} for g in opt_state['param_groups']])
                assert _canonical_hash(opt_state)==_canonical_hash(saved['optimizer_state_dict'])
                record['compatibility']='2.8 Adam decoupled_weight_decay=False, original weight_decay=0. Original fields and tensors verified.'
                print('ADAM_ALL_ORIGINAL_FIELDS_MATCH',flush=True)
            for label, actual in (("actor", _module_hash(runner.alg.actor)),
                                  ("critic", _module_hash(runner.alg.critic)),
                                  ("optimizer", _canonical_hash(opt_state))):
                if actual != state[label + "_sha256"]:
                    raise ValueError("restored " + label + " state differs from the checkpoint")
            root_actor, root_critic = state["root_initial_actor_sha256"], state["root_initial_critic_sha256"]
            _restore_rng(state, random, np, torch)
            restored_rng=dict(python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                              torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
            expected_rng={key:state[key]for key in restored_rng}
            if _canonical_hash(restored_rng)!=_canonical_hash(expected_rng):
                raise ValueError("restored RNG states differ from checkpoint")
            record.update(restored_state_verified=True,restored_rng_verified=True,
                          restored_checkpoint_iter=int(saved["iter"]),restored_completed_updates=completed)
        start_completed = completed
        record.update(start_update=completed, completed_updates=completed,
            initial_actor_sha256=root_actor, initial_critic_sha256=root_critic,
            collected_transitions=completed * num_envs * steps,
            initial_rng_state_sha256=_canonical_hash(dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())))
        check_training_finite({}, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
        last_checkpoint = None
        original_save = runner.save
        def checked_save(path, infos=None):
            nonlocal last_checkpoint
            if completed % checkpoint_interval and completed != segment["end_update"] and record.get("status") != "PARTIAL":
                return
            if last_checkpoint == str(path) and Path(path).is_file():
                return
            check_training_finite(last_losses, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
            current_rng = dict(python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
            state = dict(source_id=job["source_id"], seed=job["seed"], protocol_sha256=job["protocol_sha256"],
                overall_protocol_sha256=job["overall_protocol_sha256"], job_sha256=job["job_sha256"],
                completed_updates=completed, collected_transitions=completed * num_envs * steps,
                common_step_counter=completed * steps, learning_rate=float(runner.alg.learning_rate),
                root_initial_actor_sha256=root_actor, root_initial_critic_sha256=root_critic,
                actor_sha256=_module_hash(runner.alg.actor), critic_sha256=_module_hash(runner.alg.critic),
                optimizer_sha256=_canonical_hash(runner.alg.optimizer.state_dict()),
                ppo_config_sha256=ppo_digest, task_design_sha256=design_digest, **current_rng)
            if env.unwrapped.common_step_counter != state["common_step_counter"]:
                raise ValueError("source global step counter differs from completed PPO updates")
            target = Path(path)
            temp = target.with_suffix(target.suffix + ".tmp")
            original_save(str(temp), dict(infos or {}, source_cohort_state=state))
            temp.replace(target)
            _restore_rng(state, random, np, torch)
            last_checkpoint = str(target)
            record.update(latest_checkpoint=str(target), latest_checkpoint_sha256=sha256(target),
                durable_completed_updates=completed, latest_actor_sha256=state["actor_sha256"],
                latest_critic_sha256=state["critic_sha256"], latest_optimizer_sha256=state["optimizer_sha256"],
                completed_updates=completed, collected_transitions=completed * num_envs * steps,
                attempt_collected_transitions=attempt_transitions,
                latest_policy=str(attempt_dir / "policy.onnx"),
                latest_policy_sha256=sha256(attempt_dir / "policy.onnx"))
            write_json(attempt_dir / "manifest.json", record)
        runner.save = checked_save
        original_update = runner.alg.update
        per_update_seconds = []
        previous_end = time.perf_counter()
        def checked_update(*args, **kwargs):
            nonlocal completed, last_losses, previous_end
            losses = original_update(*args, **kwargs)
            completed += 1
            last_losses = losses
            check_training_finite(losses, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            finished = time.perf_counter()
            per_update_seconds.append(finished - previous_end); previous_end = finished
            if attempt_transitions != (completed - start_completed) * num_envs * steps:
                raise ValueError("actual transitions differ from completed source updates")
            record.update(completed_updates=completed, collected_transitions=completed * num_envs * steps,
                attempt_collected_transitions=attempt_transitions, per_update_wall_seconds=per_update_seconds,
                elapsed_seconds=time.perf_counter() - start)
            write_json(attempt_dir / "manifest.json", record)
            if completed % checkpoint_interval == 0:
                runner.current_learning_iteration = completed - 1
                runner.save(str(attempt_dir / f"model_{completed - 1}.pt"))
            if shutil.disk_usage(attempt_dir).free < 10 * 1024**3:
                raise RuntimeError("disk below 10 GiB training floor")
            if (base/'STOP').exists() and completed<segment["end_update"]:
                raise _GracefulSegmentLimit('cohort stop')
            if time.perf_counter() - start >= wall_cap - 60 and completed < segment["end_update"]:
                raise _GracefulSegmentLimit("source segment reached its wall-clock guard")
            return losses
        runner.alg.update = checked_update
        if probe:
            assert record['restored_state_verified'] and record['restored_rng_verified']
            record.update(status='PROBE_ONLY')
            print('RESTORE_OK',completed,flush=True)
            return record
        runner.learn(num_learning_iterations=segment["end_update"] - completed, init_at_random_ep_len=True)
        if completed != segment["end_update"] or not last_checkpoint:
            raise ValueError("segment did not complete its planned updates/checkpoint")
        check_training_finite(last_losses, runner.alg.actor, runner.alg.critic, runner.alg.optimizer)
        record.update(status="COMPLETED", completed_updates=completed, final_checkpoint=last_checkpoint,
            final_checkpoint_sha256=sha256(last_checkpoint), policy=str(attempt_dir / "policy.onnx"),
            policy_sha256=sha256(attempt_dir / "policy.onnx"))
    except _GracefulSegmentLimit as error:
        record.update(status="PARTIAL", reason="WALL_CAP", error=str(error))
        if runner is not None:
            runner.current_learning_iteration = completed - 1
            runner.save(str(attempt_dir / f"model_{completed - 1}.pt"))
    except BaseException as error:
        record.update(status="FAILED", error=repr(error), traceback=traceback.format_exc(),
            completed_updates=completed, attempt_collected_transitions=attempt_transitions)
        raise
    finally:
        if env is not None:
            try: env.close()
            except Exception as error: record["environment_close_error"] = repr(error)
        record.update(ended_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - start)
        write_json(attempt_dir / "manifest.json", record)
    return record


class _GracefulSegmentLimit(RuntimeError):
    pass




if __name__=='__main__':
    mode,digest,si,ai,ck,h=sys.argv[1:]
    probe=mode=='probe'
    job=load_execution_job(base/'new_01.json',digest)
    if probe:assert job['output']==str(base/'probe_run')
    run_segment(job,int(si),attempt_index=int(ai),resume_checkpoint=ck,resume_sha256=h)
