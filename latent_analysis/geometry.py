"""Outcome-independent TwoRoom route feasibility from pinned native geometry."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import label

# stable-worldmodel at 21446f1: TwoRoomEnv._apply_collisions,
# _in_any_door_1d, _wall_and_door_masks and step. Released task pins
# these native-coordinate constants in tworoom_rgb.environment.make_env.
SIZE = 224
BORDER = 14.
AGENT_RADIUS = 7.
WALL_X = 112.
WALL_HALF_WIDTH = 5.
DOORS = (56.,168.)
DOOR_HALF_SIZE = 21.
NATIVE_MARGIN = 1.75
GOAL_RADIUS = 16.
WAYPOINT_RADIUS = 12.
GRID_MARGIN = .75
GRID_X,GRID_Y = np.meshgrid(np.arange(SIZE),np.arange(SIZE))
XY = np.stack((GRID_X,GRID_Y),axis=-1)


def circle_mask(center,radius):
    return np.linalg.norm(XY-np.asarray(center),axis=-1)<=radius


def allowed(scene,door,physical):
    """One doorway open. A conservative four-connected unit-pixel center grid."""
    low,high=BORDER+AGENT_RADIUS+GRID_MARGIN,SIZE-BORDER-AGENT_RADIUS-GRID_MARGIN
    inside=(GRID_X>=low)&(GRID_X<=high)&(GRID_Y>=low)&(GRID_Y<=high)
    slab=np.abs(GRID_X-WALL_X)<=WALL_HALF_WIDTH+AGENT_RADIUS+GRID_MARGIN
    width=DOOR_HALF_SIZE-AGENT_RADIUS if physical else DOOR_HALF_SIZE+NATIVE_MARGIN
    opening=np.abs(GRID_Y-DOORS[door])<=width-GRID_MARGIN
    free=inside & (~slab | opening)
    if scene['keepout'] is not None:
        center,radius=scene['keepout']
        free &= ~circle_mask(center,radius+AGENT_RADIUS+GRID_MARGIN)
    return free


def component(free,point):
    labels,_=label(free)
    x,y=np.rint(point).astype(int)
    component_id=labels[y,x]
    return (labels==component_id) if component_id else np.zeros_like(free)


def feasible(scene,door,physical=True):
    """A route reaching the waypoint before entering the goal if required.

    Feasibility uses one doorway at a time and the continuous geometry
    inflated conservatively. The grid margin prevents edge/corner grazing.
    No learned-policy outcomes, latent draws or simulator observations enter.
    """
    free=allowed(scene,door,physical)
    goal_component=component(free,scene['goal'])
    if scene['waypoint'] is None:
        start_component=component(free,scene['start'])
        return bool(np.any(start_component & goal_component))
    before_goal=free & ~circle_mask(scene['goal'],GOAL_RADIUS+GRID_MARGIN)
    start_component=component(before_goal,scene['start'])
    marker=circle_mask(scene['waypoint'],WAYPOINT_RADIUS-GRID_MARGIN)
    return bool(np.any(start_component & marker & goal_component))


def required_crossing(scene):
    def side(p):return p[0]<WALL_X
    return (side(scene['start'])!=side(scene['goal']) or
            (scene['waypoint'] is not None and side(scene['start'])!=side(scene['waypoint'])))


def describe(scene):
    required=required_crossing(scene)
    physical=[feasible(scene,i,True) for i in range(2)] if required else [None,None]
    native=[feasible(scene,i,False) for i in range(2)] if required else [None,None]
    return dict(required_crossing=required,cross_room=(scene['start'][0]<WALL_X)!=(scene['goal'][0]<WALL_X),
                physical_feasible=physical,native_feasible=native,
                both_feasible=required and all(physical),both_native_feasible=required and all(native))


def crossing_events(path):
    """Completed room transitions, with centerline intersections and jitter handling."""
    path=np.asarray(path)
    left,right=WALL_X-WALL_HALF_WIDTH-AGENT_RADIUS,WALL_X+WALL_HALF_WIDTH+AGENT_RADIUS
    room=-1 if path[0,0]<WALL_X else 1
    cross=None
    events=[]
    for i,(a,b) in enumerate(zip(path[:-1],path[1:]),1):
        if (a[0]<WALL_X)!=(b[0]<WALL_X):
            frac=(WALL_X-a[0])/(b[0]-a[0])
            y=float(a[1]+frac*(b[1]-a[1]))
            direction=1 if b[0]>=WALL_X else -1
            if direction==-room:
                cross=(i-1+float(frac),y,direction)
        opposite=(room==-1 and b[0]>=right) or (room==1 and b[0]<=left)
        if opposite:
            if cross is None:
                raise ValueError('Completed transition has no centerline intersection')
            t,y,direction=cross
            door=int(np.argmin(np.abs(np.asarray(DOORS)-y)))
            events.append(dict(step=t,position=[WALL_X,y],direction=direction,
                               door=('upper','lower')[door],
                               native_opening=abs(y-DOORS[door])<=DOOR_HALF_SIZE+NATIVE_MARGIN,
                               physical_opening=abs(y-DOORS[door])<=DOOR_HALF_SIZE-AGENT_RADIUS))
            room=-room;cross=None
        elif (room==-1 and b[0]<=left) or (room==1 and b[0]>=right):
            # A partial excursion returned to its original room.
            cross=None
    return events


def segment_circle_gap(path,center,radius):
    a,b=path[:-1],path[1:]
    delta=b-a
    alpha=np.clip(np.sum((np.asarray(center)-a)*delta,axis=1)/
                  np.maximum(np.sum(delta*delta,axis=1),1e-12),0,1)
    return float(np.linalg.norm(a+alpha[:,None]*delta-center,axis=1).min()-radius-AGENT_RADIUS)


def min_wall_clearance(path):
    """Physical signed clearance in native pixel units, independent of native contacts."""
    from shapely.geometry import LineString,box
    line=LineString(path)
    x0,x1=WALL_X-WALL_HALF_WIDTH,WALL_X+WALL_HALF_WIDTH
    walls=[box(x0,BORDER,x1,DOORS[0]-DOOR_HALF_SIZE),
           box(x0,DOORS[0]+DOOR_HALF_SIZE,x1,DOORS[1]-DOOR_HALF_SIZE),
           box(x0,DOORS[1]+DOOR_HALF_SIZE,x1,SIZE-BORDER)]
    boundary=min(float(path.min()-BORDER),float(SIZE-BORDER-path.max()))
    return min(boundary,min(line.distance(w) for w in walls))-AGENT_RADIUS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    protocol=json.loads(args.protocol.read_text())
    result=dict(geometry=dict(size=SIZE,border=BORDER,agent_radius=AGENT_RADIUS,wall_x=WALL_X,
        wall_half_width=WALL_HALF_WIDTH,doors=list(DOORS),door_half_size=DOOR_HALF_SIZE,
        native_margin=NATIVE_MARGIN,grid_margin=GRID_MARGIN,primary='conservative physical doorway'),
        tasks={})
    for task in ('waypoint','keepout'):
        scenes=protocol['splits']['heldout'][task]['cases']
        result['tasks'][task]=[dict(index=i,reset_seed=scene['reset_seed'],**describe(scene))
                               for i,scene in enumerate(scenes)]
        r=result['tasks'][task]
        print(task,'cross-required',sum(x['required_crossing'] for x in r),
              'both conservative',sum(x['both_feasible'] for x in r),
              'both native',sum(x['both_native_feasible'] for x in r))
    args.out.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    main()
