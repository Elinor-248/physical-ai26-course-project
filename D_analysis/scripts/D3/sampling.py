import json
from pathlib import Path
from replay_support import load_manifest, POS_ATOL, OBJECTS
def validate(path, old):
    data,scenes=load_manifest(path,'full')
    if data['source_seed']!=2026 or data['source_num_envs']!=4:
        raise ValueError("Unexpected seed or parallelism")
    for k in ('eval_sha256','fixed_objects','robot_base','episode_length_s'):
        if data[k]!=old[k]:raise ValueError('Different task: '+k)
    seen=list(old['scenes'])
    for n,s in enumerate(scenes):
        if s['scene_id']!=f'D3-{n:02d}' or s['source_episode']!=n:
            raise ValueError('Unexpected order')
        for prev in seen:
            if max(abs(s['object_position'][obj][i]-prev['object_position'][obj][i]) for obj in OBJECTS for i in (0,1))<=POS_ATOL:
                raise ValueError('Duplicate starting positions: '+s['scene_id']+' vs '+prev['scene_id'])
        seen.append(s)
def write_sample(path,old,scenes,seed):
    data={k:old[k] for k in ('eval_sha256','eval_file','fixed_objects','robot_base','episode_length_s')}
    data.update(source_seed=seed,source_num_envs=4,scenes=scenes,purpose='D3 native reset draw before policy evaluation')
    tmp=Path(path).with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    validate(tmp,old)
    tmp.replace(path)
