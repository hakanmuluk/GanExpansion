"""Native Cartesian/yaw/gripper physics with real compound T and oversized box."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('OMP_NUM_THREADS','1')
import numpy as np
import mujoco
from stable_worldmodel.envs.ogbench.cube_env import CubeEnv

MORPHOLOGY={
 'tshape':{'stem_half':[.014,.040,.020],'bar_half':[.054,.014,.020],'bar_pos':[0,.052,0],'grasp_local':[0,-.020,0],'density':850.,'friction':[.8,.005,.0001]},
 'pushbox':{'half':[.070,.070,.050],'mass':.30,'friction':[.45,.005,.0001]},
}
class ObjectEnv(CubeEnv):
 def __init__(self,task,size=256):
  assert task in MORPHOLOGY;self.object_task=task
  super().__init__(env_type='single',ob_type='states',permute_blocks=False,terminate_at_goal=False,success_timing='post',mode='task',reward_task_id=None,height=size,width=size)
 def add_objects(self,arena):
  super().add_objects(arena)
  if self.object_task=='tshape':
   for body_name,name,target in [('object_0','object_bar_0',False),('object_target_0','target_bar_0',True)]:
    arena.find('body',body_name).add('geom',name=name,type='box',size=MORPHOLOGY['tshape']['bar_half'],pos=MORPHOLOGY['tshape']['bar_pos'],rgba=[.08,.54,1.,.2 if target else 1.],contype=0 if target else 3,conaffinity=0 if target else 1,density=850.,friction=[.8,.005,.0001])
   self._cube_geoms_list=[arena.find('body','object_0').find_all('geom')]
   self._cube_target_geoms_list=[arena.find('body','object_target_0').find_all('geom')]
 def modify_mjcf_model(self,model):
  model=super().modify_mjcf_model(model)
  spec=MORPHOLOGY[self.object_task]
  for target in [False,True]:
   prefix='target_' if target else ''
   g=model.find('geom',prefix+'object_0')
   g.size=spec['stem_half'] if self.object_task=='tshape' else spec['half']
   g.friction=spec['friction']
   if self.object_task=='tshape':
    g.density=spec['density'];bar=model.find('geom','target_bar_0' if target else 'object_bar_0');bar.size=spec['bar_half'];bar.pos=spec['bar_pos']
   else:g.mass=spec['mass']
  self.mark_dirty()
  return model

def reset(env,seed):
 rng=np.random.default_rng(seed);env.np_random=np.random.default_rng(seed);np.random.seed(seed)
 sign=rng.choice([-1.,1.]);height=.020 if env.object_task=='tshape' else .050
 start=np.r_[rng.uniform(.37,.48),sign*rng.uniform(.105,.17),height]
 goal=np.r_[rng.uniform(.37,.48),-sign*rng.uniform(.105,.17),height]
 env.variation_space['agent']['ee_start_position'].set_init_value(rng.uniform([.35,-.20,.26],[.50,.20,.32]))
 _,info=env.reset(options={'variation':[],'task_info':{'task_name':env.object_task,'init_xyzs':start[None],'goal_xyzs':goal[None]}})
 env._data.time=0.;env._data.qacc_warmstart[:]=0
 env._data.ctrl[env._arm_actuator_ids]=env._data.qpos[env._arm_joint_ids]
 env._data.ctrl[env._gripper_actuator_ids]=255*np.clip(env._data.qpos[env._gripper_opening_joint_id]/.8,0,1)
 mujoco.mj_forward(env._model,env._data);env.pre_step();env.post_step()
 return env.compute_observation(),env.get_reset_info()

def contact(env):
 """Solved contact forces; distinguish touching from weight-supported grasp."""
 obj={env._model.geom('object_0').id}
 if env.object_task=='tshape':obj.add(env._model.geom('object_bar_0').id)
 stem=env._model.geom('object_0').id;floor=env._model.geom('floor').id
 forces={'left':0.,'right':0.};stemforces={'left':0.,'right':0.}
 vectors={side:np.zeros(3)for side in forces};normals={side:np.zeros(3)for side in forces};floor_support=0.;w=np.zeros(6)
 for i,c in enumerate(env._data.contact):
  if c.geom1 in obj:o,other,sign=int(c.geom1),int(c.geom2),-1.
  elif c.geom2 in obj:o,other,sign=int(c.geom2),int(c.geom1),1.
  else:continue
  mujoco.mj_contactForce(env._model,env._data,i,w)
  frame=np.asarray(c.frame).reshape(3,3);world=sign*(frame.T@w[:3]);normal=sign*frame[0]*max(0.,float(w[0]))
  if other==floor:floor_support+=float(world[2])
  name=mujoco.mj_id2name(env._model,mujoco.mjtObj.mjOBJ_GEOM,other)or''
  for side in forces:
   if f'robotiq/{side}_pad'in name:
    forces[side]+=max(0.,float(w[0]));vectors[side]+=world;normals[side]+=normal
    if o==stem:stemforces[side]+=max(0.,float(w[0]))
 bilateral=min(forces.values())>.05
 dot=float(np.dot(normals['left'],normals['right'])/max(np.linalg.norm(normals['left'])*np.linalg.norm(normals['right']),1e-12))
 opposed=bool(bilateral and dot<-.5);upward=float(vectors['left'][2]+vectors['right'][2]);weight=float(env._model.body('object_0').mass[0])*abs(float(env._model.opt.gravity[2]));floor_support=max(0.,floor_support)
 supported=bool(opposed and upward>=.5*weight and floor_support<=.25*weight)
 return dict(bilateral=bilateral,stem_bilateral=min(stemforces.values())>.05,forces=forces,stem_forces=stemforces,opposing_pad_contact=opposed,pad_normal_cosine=dot,pad_vertical_support_N=upward,floor_support_N=floor_support,object_weight_N=weight,supported_grasp=supported)

def metrics(env,info):
 p=info['privileged/block_0_pos'];ee=info['proprio/effector_pos'];goal=env._data.mocap_pos[env._cube_target_mocap_ids[0]];h=.02 if env.object_task=='tshape' else .05
 c=contact(env);geom=env._model.geom('object_0').id;R=env._data.geom_xmat[geom].reshape(3,3);bottom=float(env._data.geom_xpos[geom,2]-np.abs(R[2])@env._model.geom_size[geom]);floor=env._model.geom('floor').id;table_contact=any((x.geom1==floor and x.geom2==geom) or (x.geom2==floor and x.geom1==geom) for x in env._data.contact);vel=np.linalg.norm(env._data.joint('object_joint_0').qvel)
 settled=abs(p[2]-h)<.007 and vel<.05
 xy=float(np.linalg.norm(p[:2]-goal[:2]));on_table=.23<p[0]<.63 and abs(p[1])<.34
 released=max(c['forces'].values())<.05 and float(info['proprio/gripper_opening'][0])<.25
 clear=np.linalg.norm(ee-p)>.10
 return dict(bottom_clearance=bottom,table_contact=bool(table_contact),xy_error=xy,z=float(p[2]),velocity=float(vel),settled=bool(settled),on_table=bool(on_table),bilateral=c['bilateral'],stem_bilateral=c['stem_bilateral'],opposing_pad_contact=c['opposing_pad_contact'],pad_vertical_support_N=c['pad_vertical_support_N'],floor_support_N=c['floor_support_N'],object_weight_N=c['object_weight_N'],supported_grasp=c['supported_grasp'],success=bool(xy<.035 and settled and on_table and released and clear))
