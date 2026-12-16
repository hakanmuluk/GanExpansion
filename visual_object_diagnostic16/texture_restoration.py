"""One fixed corpus texture validation; no search or trained policy calls."""
from pathlib import Path
import argparse,hashlib,json,time

ASSET_KEY='43f2f1f0cd66ed9a128109664ca5ddb868f49b693b1274a0e2dca360627fed00'
ASSET_SHA='68a8a16b985bf954638f8782803fc9765f964cf545412d4f30c74f4a112ea44e'


def checked(dataset):
    import numpy as np
    value=dataset[:];assert hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()==dataset.attrs['sha256'];return value


def restore_demo(env,demo,root,original_reset):
    import h5py,numpy as np,mujoco
    from cube.cube_gan.env import restore,snapshot
    root=Path(root);original_reset(env,demo['seed'])
    asset=root/'replay_provenance/render_assets'/(ASSET_KEY+'.npz');assert hashlib.sha256(asset.read_bytes()).hexdigest()==ASSET_SHA
    with h5py.File(root/demo['trace'])as trace:
        assert trace.attrs['privileged_replay_only']and trace.attrs['not_a_neural_input']
        linked=str(trace.attrs['render_asset_sha256'])if'render_asset_sha256'in trace.attrs else None
        assert linked in [None,ASSET_KEY]
        if linked is None:assert demo['task']=='tshape'and demo['seed']==1300001
        group=trace['episodes'][str(demo['teacher_profile'])];saved=trace['initial_snapshots'][str(group.attrs['initial_snapshot_id'])]
        assert str(group.attrs['initial_snapshot_id'])==demo['initial_snapshot_id']
        with np.load(asset,allow_pickle=False)as texture:
            for name in texture.files:getattr(env._model,name)[:]=texture[name]
        integration=checked(saved['integration'])
        for name,data in saved['model'].items():getattr(env._model,name)[:]=checked(data)
        restore(env,integration);mujoco.mj_setState(env._model,env._data,integration,int(saved.attrs['integration_state_spec']))
        for name,data in saved['data'].items():getattr(env._data,name)[:]=checked(data)
        env._prev_qpos=checked(saved['prev_qpos']);env._prev_qvel=checked(saved['prev_qvel']);env._reset_next_step=False
        assert np.array_equal(snapshot(env),integration)
        for owner,native in [('model',env._model),('data',env._data)]:
            for name,data in saved[owner].items():assert np.array_equal(getattr(native,name),checked(data)),name
        assert np.array_equal(env._prev_qpos,checked(saved['prev_qpos']))and np.array_equal(env._prev_qvel,checked(saved['prev_qvel']))
        proof=dict(integration_exact=True,captured_model_and_derived_data_arrays_exact=True,previous_qpos_qvel_exact=True,integration_SHA256=hashlib.sha256(integration.tobytes()).hexdigest(),
                   initial_snapshot_id=demo['initial_snapshot_id'],corpus_render_asset_SHA256=ASSET_SHA,asset_trace_link_present=linked is not None,
                   missing_link_scope='T1300001 uses the ONE fixed corpus asset, validated for visual equivalence; original trace linkage is NOT proven.'if linked is None else'Original trace links this corpus asset.',
                   scope='Captured physical fields exact; no claim about uncaptured Python/controller caches or future bitwise trajectories.')
    return env.compute_observation(),env.get_reset_info(),proof


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();root=Path(a.root)
    import h5py,numpy as np
    from visual_object_skills.env import ObjectEnv,reset
    from visual_cube.render import Cameras
    from cube.cube_gan.env import close_env
    manifest=json.loads((root/'stage_b/CODE_MANIFEST.json').read_text());rows=[]
    lock=json.loads((root/'STAGE_B_RESTORATION_LOCK_V2.json').read_text())
    for name,digest in lock['source_SHA256'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==digest,name
    assert hashlib.sha256((root/'stage_b/CODE_MANIFEST.json').read_bytes()).hexdigest()==lock['unchanged_code_manifest_SHA256']
    for task in ['tshape','pushbox']:
        env=ObjectEnv(task,256);camera=Cameras(env,256)
        try:
            for demo in manifest['rows']:
                if demo['task']!=task:continue
                _,_,physical=restore_demo(env,demo,root,reset);rgb=camera.observe()
                from OpenGL import GL
                for _ in range(16):
                    if GL.glGetError()==GL.GL_NO_ERROR:break
                backend={name:(GL.glGetString(value)or b'').decode()for name,value in [('vendor',GL.GL_VENDOR),('renderer',GL.GL_RENDERER),('version',GL.GL_VERSION)]}
                assert 'nvidia'in backend['vendor'].lower()
                with h5py.File(root/demo['original_HDF'])as original:expected=original[str(demo['teacher_profile'])]['images'][0]
                assert rgb.shape==expected.shape==(2,3,256,256)
                delta=np.abs(rgb.astype(np.int16)-expected.astype(np.int16))
                rows.append(dict(task=task,seed=demo['seed'],teacher_profile=demo['teacher_profile'],physical_start=physical,renderer=backend,
                                 per_camera_max_abs_uint8_difference=[int(x.max())for x in delta],max_abs_uint8_difference=int(delta.max()),changed_channels=int(np.count_nonzero(delta)),total_channels=int(delta.size)))
        finally:camera.close();close_env(env)
    assert len(rows)==16
    report=dict(complete=True,original_demos=16,camera_images=32,one_fixed_corpus_asset_key=ASSET_KEY,asset_blob_SHA256=ASSET_SHA,
                no_other_assets_searched=True,policy_calls=0,controls_executed=0,missing_original_trace_link='tshape1300001 only; visual equivalence checked, original asset linkage unproven',
                max_abs_uint8_difference=max(r['max_abs_uint8_difference']for r in rows),rows=rows,UTC=time.time())
    report['passed']=report['max_abs_uint8_difference']<=1
    (root/'stage_b/FIRST_FRAME_TEXTURE_GATE.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items()if k!='rows'}),flush=True)
    assert report['passed'],'One-asset firstRGB audit failed; no teacher/actor control may run'


if __name__=='__main__':main()
