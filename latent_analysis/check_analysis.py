"""Focused numerical and geometry self-checks, no GPU or simulator required."""
import numpy as np
from .geometry import crossing_events, describe
from .interpolate import spherical
from .metrics import distance, resample, wilson, bootstrap, approach


def main():
    a=np.array([[0.,0.],[1.,0.]])
    b=np.array([[0.,0.],[.1,0.],[.2,0.],[1.,0.]])
    assert distance(a,b)<1e-12
    assert np.isclose(distance(a,a+[0,2]),2.)
    assert np.all(resample(np.array([[0.,0.],[0.,0.]]))==0)
    assert np.isclose(approach(np.array([[0.,0.],[.1,0.],[.2,0.]]),[.2,0.])[0,0],.14)
    assert [x['door'] for x in crossing_events([[80,56],[105,56],[115,56],[130,56],[130,168],[110,168],[90,168]])]==['upper','lower']
    assert crossing_events([[80,56],[110,56],[113,56],[105,56],[80,56]])==[]
    scene=dict(start=[40,40],goal=[180,180],waypoint=None,keepout=None)
    assert describe(scene)['both_feasible']
    scene['keepout']=[[112,56],20]
    assert describe(scene)['physical_feasible']==[False,True]
    z1=np.array([1.,0.]);z2=np.array([0.,2.]);assert np.isclose(np.linalg.norm(spherical(z1,z2,.5)),1.5)
    assert np.all(spherical(z1,z2,0)==z1) and np.all(spherical(z1,z2,1)==z2)
    assert wilson(0,16)[0]==0 and wilson(16,16)[1]==1
    assert bootstrap([0,0,0])['ci95']==[0.,0.]
    print('Verified arc-length alignment, approach segment, route transitions, doorway feasibility, interpolation, and uncertainty calculations.')

if __name__=='__main__':main()
