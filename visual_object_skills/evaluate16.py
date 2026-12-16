import numpy as np
ENV = CAM = SKILL_CAM = AGENT = ARGS = None

def run(job):
 from .env import reset,metrics
 from .audit import TransportAudit
 seed,index=job;_,info=reset(ENV,seed);audit=TransportAudit(ENV,info);rng=np.random.default_rng(np.random.SeedSequence([seed,ARGS.style_seed,index,0x4F424A45]));bz=rng.standard_normal(16).astype(np.float32)
 uz=float(rng.standard_normal()) if ARGS.private_z_dim==1 else rng.standard_normal(ARGS.private_z_dim).tolist()
 AGENT.reset(bz,uz);stable=0;stem=bilateral=supported_grasp=0;maxz=float(info['privileged/block_0_pos'][2]);trace=[];max_bottom=-1.;airborne=0;max_airborne=0;raw_airborne=0;max_raw_airborne=0
 execution_horizon=getattr(ARGS,'execution_horizon',8)
 for t in range(240):
  if t%execution_horizon==0:
   rgb=CAM.observe()
   if getattr(ARGS,'robot_proprioception',False):
    chunk=AGENT.predict(rgb,robot_info=info)
   elif SKILL_CAM is not None:
    skill_rgb=rgb.copy()
    skill_rgb[1]=SKILL_CAM.observe()[0]
    chunk=AGENT.predict(rgb,skill_rgb=skill_rgb)
   else:
    chunk=AGENT.predict(rgb)
  _,_,_,_,info=ENV.step(chunk[t%execution_horizon]);m=metrics(ENV,info);audit.update(info,m);maxz=max(maxz,m['z']);max_bottom=max(max_bottom,m['bottom_clearance']);raw_airborne=raw_airborne+1 if not m['table_contact'] else 0;max_raw_airborne=max(max_raw_airborne,raw_airborne);airborne=airborne+1 if not m['table_contact'] and m['bottom_clearance']>.001 else 0;max_airborne=max(max_airborne,airborne);stem+=m['stem_bilateral'];bilateral+=m['bilateral'];supported_grasp+=m['supported_grasp'];stable=stable+1 if m['success'] else 0
  if stable>=10:break
 previous_metric_success=stable>=10 and (maxz>.10 and stem>=3 if ARGS.task=='tshape' else maxz<.065 and max_bottom<.005 and max_airborne<=2 and supported_grasp==0 and m['table_contact'])
 success=previous_metric_success and audit.satisfied()
 AGENT.verify()
 return dict(seed=seed,style_index=index,base_z=bz.tolist(),private_z=uz,success=bool(success),strict_zero_bilateral_success_diagnostic=bool(success and bilateral==0),supported_grasp_steps=int(supported_grasp),previous_metric_success_not_used=bool(previous_metric_success),transport_audit=audit.report(),released_success=stable>=10,steps=t+1,max_z=maxz,max_bottom_clearance=max_bottom,max_airborne_control_steps=max_airborne,max_raw_missing_floor_contact_steps_not_used=max_raw_airborne,stem_bilateral_steps=int(stem),bilateral_steps=int(bilateral),final=m)
