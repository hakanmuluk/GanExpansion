import time
import numpy as np

def episode(env,camera,agent,initial,goal,*,spec=None,skill=None,joint_case=None,video=None,execution_horizon=8):
    from cube_addons.env import step_traced,completion
    from cube_addons.contacts import contact_info,force_holding
    from cube_addons.geometry import Observer
    if not 1 <= execution_horizon <= 8:
        raise ValueError('Execute between one and eight actions before observing again')
    info=env.get_reset_info();contact_info(env,info)
    if joint_case is not None:
        raise ValueError('Use a standalone scene')
    observer=Observer(initial,goal,spec,skill,force_holding) if skill else None
    if observer is not None:observer.previous_holding=force_holding(info)
    stable=0;native=False;planning=0.;actions=[];frames=[];started=time.time()
    for t in range(240):
        if t%execution_horizon==0:
            rgb=camera.observe();kwargs={}
            for name, active in (('keepout', agent.k), ('waypoint', agent.w)):
                # The native renderer can depend on prior draw order. Joint comparisons
                # render both instruction views in one order and pass only active views.
                if joint_case is not None or active is not None:
                    marked = camera.observe(name, joint_case[name] if joint_case is not None else spec)
                    if active is not None:
                        kwargs[f'{name}_rgb'] = marked
            if getattr(agent,'uses_robot_readings',False):kwargs['robot_info']=info
            then=time.perf_counter();chunk=agent.predict(rgb,**kwargs);planning+=time.perf_counter()-then
            if video is not None:frames.append(np.concatenate([x.transpose(1,2,0) for x in rgb],axis=1))
        before=info['privileged/block_0_pos'].copy();a=chunk[t%execution_horizon].copy();actions.append(a)
        result,path=step_traced(env,a);_,_,_,_,info=result;contact_info(env,info)
        if joint_case is not None:observer.update(before,info['privileged/block_0_pos'],info,path,env)
        elif observer is not None:observer.update(before,info['privileged/block_0_pos'],info,path)
        native,released=completion(env,info);stable=stable+1 if released else 0
        if stable>=10:break
    agent.verify()
    row={'released_success':bool(stable>=10),'native_success':bool(native),'steps':len(actions),'planning_seconds':planning,'seconds':time.time()-started,'goal_error_m':float(np.linalg.norm(info['privileged/block_0_pos']-goal)),'policy_inputs':'RGB + latent codes only'}
    if getattr(agent,'readings_enabled',False):row['policy_inputs']='RGB + robot readings + latent codes'
    if joint_case is not None:row.update(observer.result(stable>=10,native))
    else:row['success']=bool(stable>=10 and (observer is None or observer.satisfied()))
    if skill:row.update(visited=observer.visited,violated=observer.violated,supported_fraction=observer.supported_fraction())
    if video is not None and frames:
        import imageio.v2 as imageio
        imageio.mimwrite(video,frames,fps=2.5,codec='libx264',macro_block_size=1)
    return row


def interval(successes,n):
    # Wilson interval; context/seed dependence additionally reported in tables.
    p=successes/max(n,1);z=1.96;den=1+z*z/max(n,1)
    mid=(p+z*z/(2*max(n,1)))/den
    half=z*np.sqrt(p*(1-p)/max(n,1)+z*z/(4*max(n,1)**2))/den
    return [max(0.,mid-half),min(1.,mid+half)]
