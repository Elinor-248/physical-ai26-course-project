"""Deterministic *logged scene-factor* replay. Isaac imports are deferred.
No ground-truth coordinates are passed to the policy. No task file is edited.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

OBJECTS = ("green_block", "blue_block", "red_block")
LIGHT = "rect_light"
POS_ATOL = 0.0002  # 0.2 mm in env-local coordinates
LIGHT_ATOL = 0.1   # float32 USD readback tolerance
_ACTIVE = None

def _vector(value, size, label):
    if not isinstance(value, (tuple, list)) or len(value) != size:
        raise ValueError(f"{label}: expected vector of length {size}")
    if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in value):
        raise ValueError(f"{label}: finite numeric vector required")
    return [float(v) for v in value]

def load_manifest(path, subset):
    data = json.loads(Path(path).read_text())
    if data.get("eval_sha256") is None or data.get("episode_length_s") != 60:
        raise ValueError("Expected historical official E3 60 s manifest")
    scenes = data.get("scenes", [])
    if len(scenes) != 20:
        raise ValueError("Expected all 20 historical E3 scenarios")
    by_id = {}
    source_episodes = set()
    for s in scenes:
        key = s["scene_id"]
        if key in by_id or s["source_episode"] in source_episodes:
            raise ValueError(f"Duplicate scene or source episode: {key}")
        source_episodes.add(s["source_episode"])
        if set(s["object_position"]) != set(OBJECTS):
            raise ValueError(f"{key}: wrong object names")
        for obj in OBJECTS:
            _vector(s["object_position"][obj],3,f"{key}:{obj}")
        if set(s["lighting"]) != {LIGHT}:
            raise ValueError(f"{key}: wrong light name")
        _vector(s["lighting"][LIGHT],2,f"{key}:{LIGHT}")
        if not isinstance(s["instruction"],str) or not s["instruction"]:
            raise ValueError(f"{key}: no task text")
        by_id[key] = s
    if subset=="screen":
        keys=data["screen_scene_ids"]
    elif subset=="full":
        keys=[s["scene_id"] for s in scenes]
    else:
        raise ValueError(f"Invalid subset: {subset}")
    if len(set(keys))!=len(keys) or any(k not in by_id for k in keys):
        raise ValueError("Invalid subset IDs")
    if subset=="screen" and len(keys)!=8:
        raise ValueError("Expected 8 screen scenarios")
    return data,[by_id[k] for k in keys]

def checkpoint_bundle_sha256(directory):
    """Content identity of all JSON and safetensors files, before any compatibility patch."""
    root=Path(directory)
    files=sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".json",".safetensors") and ".cache" not in p.relative_to(root).parts)
    digest=hashlib.sha256()
    for p in files:
        h=hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
        local=h.hexdigest()
        digest.update(str(p.relative_to(root)).encode()+b"\0"+local.encode()+b"\n")
    return digest.hexdigest()

def verify_fixed_pose(actual, expected, label):
    p=_vector(actual["pos"],3,label); q=_vector(actual["rot"],4,label)
    e=_vector(expected["pos"],3,label); r=_vector(expected["rot"],4,label)
    if max(abs(a-b) for a,b in zip(p,e))>POS_ATOL:
        raise RuntimeError(f"{label}: fixed position mismatch")
    if min(max(abs(a-b) for a,b in zip(q,r)),max(abs(a+b) for a,b in zip(q,r)))>0.001:
        raise RuntimeError(f"{label}: fixed rotation mismatch")

def check_eval_source(task_path, manifest):
    p=Path(task_path)
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    if digest!=manifest["eval_sha256"]:
        raise RuntimeError(f"Official eval hash mismatch: {p}: {digest}; expected {manifest['eval_sha256']}. Do not silently replay a changed task.")

class ReplayController:
    def __init__(self, manifest_path, subset, num_envs):
        self.manifest_path=Path(manifest_path)
        self.manifest,self.scenes=load_manifest(self.manifest_path,subset)
        self.subset=subset
        self.num_envs=int(num_envs)
        if self.num_envs<1 or len(self.scenes)%self.num_envs:
            raise ValueError("Scene count must be divisible by num_envs, to keep complete batches")
        self.offset=None; self.batch=[]
        self.set_batch(0)
    @property
    def scene_ids(self):
        return [s["scene_id"] for s in self.scenes]
    def set_batch(self, offset):
        if offset<0 or offset%self.num_envs or offset+self.num_envs>len(self.scenes):
            raise ValueError(f"Invalid complete batch offset {offset}")
        self.offset=offset
        self.batch=self.scenes[offset:offset+self.num_envs]
    def scene_for_env(self,e):
        return self.batch[int(e)]
    def verify(self, actual_factors, instructions):
        if len(actual_factors)!=len(self.batch) or not isinstance(instructions,list) or len(instructions)!=len(self.batch):
            raise RuntimeError("Incomplete replay readback")
        records=[]
        for e,(s,actual,instruction) in enumerate(zip(self.batch,actual_factors,instructions)):
            errors=[]
            max_pos=0.; max_light=0.
            for obj in OBJECTS:
                obs=_vector(actual["object_position"][obj],3,"readback:"+obj)
                err=max(abs(a-b) for a,b in zip(obs,s["object_position"][obj]))
                max_pos=max(max_pos,err)
                if err>POS_ATOL: errors.append(f"{obj} max abs error {err:.7g} m")
            obs=_vector(actual["lighting"][LIGHT],2,"readback:light")
            max_light=max(abs(a-b) for a,b in zip(obs,s["lighting"][LIGHT]))
            if max_light>LIGHT_ATOL:errors.append(f"light max abs error {max_light:.7g}")
            if instruction!=s["instruction"]:errors.append("task instruction mismatch")
            if errors:raise RuntimeError(f"Replay readback failed {s['scene_id']}: {'; '.join(errors)}")
            records.append({"scene_id":s["scene_id"],"source_episode":s["source_episode"],
                            "batch_offset":self.offset,"env_id":e,"max_abs_position_error_m":max_pos,
                            "max_abs_light_error":max_light,"instruction_match":True,
                            "actual_factors":actual,"instruction":instruction})
        return records

def _ids(env,env_ids):
    if env_ids is None:return list(range(env.num_envs))
    if hasattr(env_ids,"tolist"):return [int(i) for i in env_ids.tolist()]
    return [int(i) for i in env_ids]

def replay_positions(env,env_ids):
    import torch
    ids=_ids(env,env_ids)
    if not ids:return
    idx=torch.tensor(ids,device=env.device,dtype=torch.long)
    origins=env.scene.env_origins[idx]
    for obj in OBJECTS:
        asset=env.scene[obj]
        # Preserve defaults for orientation and velocity, matching official event.
        root=asset.data.default_root_state[idx].clone()
        p=torch.tensor([_ACTIVE.scene_for_env(e)["object_position"][obj] for e in ids],
                       dtype=root.dtype,device=root.device)
        pose=torch.cat((p+origins,root[:,3:7]),dim=-1)
        asset.write_root_pose_to_sim(pose,env_ids=idx)
        asset.write_root_velocity_to_sim(root[:,7:13],env_ids=idx)

def replay_light(env,env_ids):
    from simulator.utils.scene_factors import env_prims,is_env_scoped
    ids=_ids(env,env_ids)
    if not ids:return
    if env.num_envs>1 and not is_env_scoped(env.scene,LIGHT):
        raise RuntimeError("Cannot replay differing lights when the rect_light is shared across envs")
    for e,prim in zip(ids,env_prims(env.scene,LIGHT,ids)):
        intensity,temp=_ACTIVE.scene_for_env(e)["lighting"][LIGHT]
        for prop,val in (("inputs:intensity",float(intensity)),("inputs:color",(0.75,0.75,0.75)),
                         ("inputs:enableColorTemperature",True),("inputs:colorTemperature",float(temp))):
            prim.GetAttribute(prop).Set(val)

def replay_instruction(env,env_ids):
    if not hasattr(env,"object_reference_forms"):
        env.object_reference_forms=["name"]*env.num_envs
    for e in _ids(env,env_ids):
        expected=_ACTIVE.scene_for_env(e)["instruction"]
        forms=[form for form in env.cfg.reference_weights if env.cfg.reference_text(form)==expected]
        if len(forms)!=1:raise RuntimeError(f"Cannot map task text to official reference form: {expected!r}")
        env.object_reference_forms[e]=forms[0]

def replace_reset_events(env_cfg,controller):
    global _ACTIVE
    events=env_cfg.events
    terms=dict(events) if isinstance(events,dict) else {n:getattr(events,n) for n in dir(events) if not n.startswith("_")}
    mapping={"reset_objects_apart":replay_positions,
             "randomize_light":replay_light,
             "choose_object_references":replay_instruction}
    matches={k:[] for k in mapping}
    for name,term in terms.items():
        if getattr(term,"mode",None)!="reset":continue
        key=getattr(getattr(term,"func",None),"__name__",None)
        if key in mapping:matches[key].append((name,term))
    if any(len(v)!=1 for v in matches.values()):
        raise RuntimeError(f"Expected exactly three known randomization events; found { {k:[n for n,t in v] for k,v in matches.items()} }")
    for key,items in matches.items():
        name,term=items[0]
        term.func=mapping[key];term.params={}
    _ACTIVE=controller
    return {key:items[0][0] for key,items in matches.items()}
