"""Offline native Cube RGB replay from the preserved action-trace archive.

Do not run this renderer during a busy training GPU window. It uses privileged
reset/region bookkeeping only offline and writes RGB/actions WITHOUT latent
labels. First/last frame hashes are checked; interior pixels remain unverified
unless compared separately against a retained original HDF.
"""
import os
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import argparse,hashlib,json
import numpy as np,h5py


def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
 p=argparse.ArgumentParser();p.add_argument('--trace-dir',required=True);p.add_argument('--relative',required=True,help='e.g.keepout/train/new_40200001.h5');p.add_argument('--out',required=True);p.add_argument('--group',help='Optional single group for a bounded replay check');p.add_argument('--original-hdf',help='Optional retained fullRGB source for every-frame comparison');a=p.parse_args()
 root=Path(a.trace_dir);rel=Path(a.relative);assert not rel.is_absolute()and'..'not in rel.parts
 meta=json.loads((root/'metadata'/rel.with_suffix('.json')).read_text());attributes=meta['root_attrs'];task=attributes['task'];seed=int(attributes['seed']);size=int(attributes['size']);old_highres=int(attributes.get('replay_source_size',0))==128
 import torch
 torch.set_num_threads(1)
 from cube_addons.env import make_env,reset_case,step_traced
 from cube.cube_gan.env import reset_context,snapshot,restore,goal_position
 from cube_addons.probe import case,constraint
 from cube.cube_gan.style import decode_style
 from cube.cube_gan.expert import Style
 from cube_addons.contacts import contact_info
 from independent_composition.cube_diverse_demonstrations import independent_spec
 from independent_composition.observation_replay import restore_observation
 from visual_cube.render import Cameras
 env=make_env(128 if old_highres else size);low=Cameras(env,128)if old_highres else None;camera=Cameras(env,size)
 if task=='base':
  reset_context(env,seed,int(attributes.get('task_id',0)));initial=snapshot(env);spec=None
 elif attributes.get('teacher_family')=='existing_radial_input_grid':
  context,origin_style=case(env,seed);initial=context['initial_state'];region=int(attributes.get('region_index',0));constraint_seed=int(attributes.get('constraint_seed',seed+100000000*region))
  spec=constraint(context,origin_style,task,seed)if region==0 and seed%2==0 else independent_spec(context,origin_style,task,constraint_seed)
 else:
  # Original four-style collector held one separately sampled base style fixed
  # when constructing the own-region instruction. It is replay metadata ONLY.
  _,info=reset_case(env,seed);initial=snapshot(env)
  legacy=meta['episodes'][0]['legacy_replay_metadata']['base_z']['value'];m,am,s=decode_style(torch.tensor(legacy,dtype=torch.float32));style=Style(int(m),float(am),float(s))
  spec=constraint({'initial_cube':info['privileged/block_0_pos'].copy(),'goal':goal_position(env)},style,task,seed)
 if low is not None:
  low.observe();visual=env._model.vis.global_;visual.offwidth=max(visual.offwidth,size);visual.offheight=max(visual.offheight,size)
 output=Path(a.out);assert not output.exists();output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_suffix('.partial.h5');records=[];renderer_info=None
 original=h5py.File(a.original_hdf,'r')if a.original_hdf else None
 try:
  with h5py.File(temporary,'w')as result:
   result.attrs.update(format='visual_cube_v1',task=task,seed=seed,task_id=int(attributes.get('task_id',0)),size=size,execute=8,policy_observations='RGB only',source='offline_original_action_trace_replay',latent_labels_absent=True,interior_original_RGB_equality_unverified=original is None)
   for episode in meta['episodes']:
    name=episode['group']
    if a.group is not None and name!=a.group:continue
    _,info=restore(env,initial)if task=='base'else restore_observation(env,initial);contact_info(env,info)
    action_spec=episode['actions'];actions=np.load(root/action_spec['member'],allow_pickle=False);assert str(actions.dtype)==action_spec['dtype']and list(actions.shape)==action_spec['shape'];assert digest(actions)==action_spec['array_sha256']
    images=[];own=[]
    for t,action in enumerate(actions):
     if t%8==0:
      if low is not None:low.observe()
      images.append(camera.observe())
      if task!='base':
       if low is not None:low.observe(task,spec)
       own.append(camera.observe(task,spec))
     observation,_=step_traced(env,action);info=observation[4];contact_info(env,info)
    group=result.create_group(name)
    # Success/length are historical data-generation metadata, never inputs.
    for key in ['success','released','length']:
     if key in episode['attrs']:group.attrs[key]=episode['attrs'][key]
    group.create_dataset('actions',data=actions)
    row=dict(group=name,actions_bitwise_equal=True,RGB={})
    for key,frames in [('images',images),*([('own_images',own)]if own else[])]:
     array=np.stack(frames);expected=episode['RGB'][key];assert list(array.shape)==expected['shape']and str(array.dtype)==expected['dtype']
     first=digest(array[0])==expected['first_frame_sha256'];last=digest(array[-1])==expected['last_frame_sha256']
     item=dict(first_frame_SHA_equal=first,last_frame_SHA_equal=last,interior_pixels_verified=False)
     if original is not None:
      old=original[name+'/'+key][:];error=int(np.abs(array.astype(np.int16)-old.astype(np.int16)).max());item.update(all_frames_bitwise_equal=bool(np.array_equal(array,old)),max_absolute_pixel_difference=error,interior_pixels_verified=True)
     row['RGB'][key]=item;group.create_dataset(key,data=array,compression='gzip',compression_opts=1,chunks=(1,*array.shape[1:]))
    records.append(row)
  # Match the original external audit: clear old GL error flags only AFTER
  # every requested image is stored. Diagnostic logging cannot invalidate a
  # completed physical replay or its independently checked pixel hashes.
  try:
   from OpenGL import GL
   old_errors=[]
   for _ in range(16):
    error=int(GL.glGetError())
    if error==GL.GL_NO_ERROR:break
    old_errors.append(error)
   renderer_info={key:GL.glGetString(token).decode() for key,token in [('vendor',GL.GL_VENDOR),('renderer',GL.GL_RENDERER),('version',GL.GL_VERSION)]}
   renderer_info['cleared_preexisting_error_flags_after_all_frames']=old_errors
  except Exception as error:renderer_info={'diagnostic_error':repr(error)}
  temporary.replace(output)
 finally:
  if original is not None:original.close()
  camera.close()
  if low is not None:low.close()
  env.close()
 report=dict(GL=renderer_info,EGL_vendor_file=os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES'),MUJOCO_GL=os.environ.get('MUJOCO_GL'),output=str(output),source_relative=str(rel),task=task,records=records,legacy_codes_used_offline_only=True,no_latent_labels_in_policy_HDF=True,reset_renderer_convention='128framebufferLOW/HIGH ordering'if old_highres else'directnative256collector',RGB_reconstruction_pending_full_pixel_proof=original is None)
 output.with_suffix('.REPLAY.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
