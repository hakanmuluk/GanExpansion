"""Compact privileged replay provenance, strictly outside RGB training files."""
from pathlib import Path
import hashlib,json,os
import h5py,numpy as np
DATA_FIELDS=['xpos','xmat','geom_xpos','geom_xmat','site_xpos','site_xmat','cam_xpos','cam_xmat','light_xpos','light_xdir','sensordata']
MODEL_FIELDS=['geom_rgba','mat_rgba','body_pos','light_pos','geom_size','geom_pos','geom_quat','geom_friction','body_mass','body_inertia']
def sha(array):return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
def render_backend():
 from OpenGL import GL
 for _ in range(16):
  if GL.glGetError()==GL.GL_NO_ERROR:break
 def value(key):
  x=GL.glGetString(key);return x.decode() if isinstance(x,bytes)else str(x)
 return dict(vendor=value(GL.GL_VENDOR),renderer=value(GL.GL_RENDERER),version=value(GL.GL_VERSION),environment={k:os.environ.get(k)for k in ['MUJOCO_GL','PYOPENGL_PLATFORM','__EGL_VENDOR_LIBRARY_FILENAMES','MUJOCO_EGL_DEVICE_ID']})
def save_render_asset(replay_root,renderer):
 model=renderer._model
 names=['tex_data','tex_adr','tex_height','tex_width','tex_nchannel','tex_type','tex_colorspace']
 arrays={name:np.asarray(getattr(model,name)).copy()for name in names}
 h=hashlib.sha256()
 for name,x in sorted(arrays.items()):h.update(name.encode());h.update(x.tobytes())
 key=h.hexdigest();folder=Path(replay_root)/'render_assets';folder.mkdir(parents=True,exist_ok=True);path=folder/f'{key}.npz'
 if not path.exists():
  temp=folder/f'{key}.{os.getpid()}.writing'
  with temp.open('wb')as f:np.savez_compressed(f,**arrays)
  temp.replace(path)
 return key
def capture_initial(env):
 from cube.cube_gan.env import snapshot,STATE_SPEC
 return dict(integration=snapshot(env),integration_state_spec=int(STATE_SPEC),data={k:getattr(env._data,k).copy()for k in DATA_FIELDS},model={k:getattr(env._model,k).copy()for k in MODEL_FIELDS},prev_qpos=env._prev_qpos.copy(),prev_qvel=env._prev_qvel.copy())
def frame_hashes(rgb):return np.asarray([sha(im).encode()for im in rgb],dtype='S64')
def _put(group,name,array):
 array=np.asarray(array);ds=group.create_dataset(name,data=array,**(dict(compression='gzip',compression_opts=1)if array.size else{}));ds.attrs.update(sha256=sha(array),dtype=array.dtype.str,shape_json=json.dumps(list(array.shape)))
def _snapshot_key(value):
 h=hashlib.sha256()
 for prefix,mapping in [('data',value['data']),('model',value['model'])]:
  for name,array in sorted(mapping.items()):h.update((prefix+'/'+name).encode());h.update(np.ascontiguousarray(array).tobytes())
 for name in ['integration','prev_qpos','prev_qvel']:h.update(np.ascontiguousarray(value[name]).tobytes())
 return h.hexdigest()
def write_trace(folder,task,seed,size,revision,episodes,canonical_relative,render_asset_sha256=None,*,collector_source=None):
 import mujoco,importlib.metadata
 from .env import MORPHOLOGY
 folder=Path(folder)/task;folder.mkdir(parents=True,exist_ok=True);path=folder/f'{seed}.replay.h5';temp=path.with_suffix('.writing.h5')
 with h5py.File(temp,'w')as f:
  f.attrs.update(format='visual_object_replay_provenance_v1',privileged_replay_only=True,not_a_neural_input=True,task=task,reset_seed=seed,size=size,execute=8,horizon=16,teacher_revision=revision,mujoco=mujoco.__version__,swm=importlib.metadata.version('stable-worldmodel'),swm_commit='21446f1ede6d5284e981bd7b47f432b994e6d812',core_commit='e3a23814e29a96e94259c4a479ea1d5dcf00f205',morphology_json=json.dumps(MORPHOLOGY[task]),canonical_relative=canonical_relative,render_backend_json=json.dumps(render_backend()),hash_layout='uint8 cameraCHW, ordered original two cameras',rgb_restoration_claim='UNPROVEN until all-frame replay check passes',restore_convention='native reset -> integration restore -> exact saved model/data derived caches and prev qpos/qvel',complete=True)
  if render_asset_sha256:f.attrs['render_asset_sha256']=render_asset_sha256
  source=Path(collector_source) if collector_source else Path(__file__).parent/'collect.py'
  f.attrs['collector_code_sha256']=hashlib.sha256(source.read_bytes()).hexdigest();f.attrs['environment_code_sha256']=hashlib.sha256((Path(__file__).parent/'env.py').read_bytes()).hexdigest()
  snapshots=f.create_group('initial_snapshots');groups=f.create_group('episodes');seen={}
  for j,row in enumerate(episodes):
   snap=row['initial'];key=_snapshot_key(snap)
   if key not in seen:
    sid=str(len(seen));seen[key]=sid;g=snapshots.create_group(sid);g.attrs.update(sha256=key,integration_state_spec=snap['integration_state_spec'])
    for name in ['integration','prev_qpos','prev_qvel']:_put(g,name,snap[name])
    for prefix in ['data','model']:
     sub=g.create_group(prefix)
     for name,array in snap[prefix].items():_put(sub,name,array)
   g=groups.create_group(str(j));g.attrs.update(initial_snapshot_id=seen[key],success=bool(row['success']),length=len(row['actions']),first_rgb_hashes_json=json.dumps([x.decode()for x in row['rgb_sha256'][0]]),last_rgb_hashes_json=json.dumps([x.decode()for x in row['rgb_sha256'][-1]]))
   _put(g,'actions',row['actions']);_put(g,'rgb_sha256',row['rgb_sha256'])
 temp.replace(path);return path
