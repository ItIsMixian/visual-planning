"""Native 96px rendering for fixed starts, goals and archived open-loop actions."""
import argparse,json
from pathlib import Path
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
from freeze_native import distances

def render(root,actions=None,smoke=False):
    cfg=json.loads((root/'native_config.json').read_text(encoding='utf-8-sig'))
    scenes=json.loads((root/'scenes.json').read_text())
    gym.register_envs(gymnasium_robotics)
    env=gym.make(cfg['env'],render_mode='rgb_array',width=96,height=96)
    u=env.unwrapped
    u.position_noise_range=0
    for kind,name in [(mujoco.mjtObj.mjOBJ_GEOM,'particle_geom'),(mujoco.mjtObj.mjOBJ_SITE,'particle_site'),(mujoco.mjtObj.mjOBJ_SITE,'target')]:
        index=mujoco.mj_name2id(u.model,kind,name)
        if index>=0:
            if kind==mujoco.mjtObj.mjOBJ_GEOM:u.model.geom_size[index,0]=.4
            else:
                u.model.site_size[index,0]=.4
                if name=='target':u.model.site_rgba[index,3]=1
    frames=[];xy=[];bfs=[]
    grid={(r,c) for r,row in enumerate(u.maze.maze_map) for c,t in enumerate(row) if t!=1}
    for s in scenes:
        opts=dict(reset_cell=s['start_cell'],goal_cell=s['goal_cell'])
        def reset():
            obs,info=env.reset(seed=s['reset_seed'],options=opts)
            np.testing.assert_allclose(obs['achieved_goal'],s['start_xy'])
            np.testing.assert_allclose(obs['desired_goal'],s['goal_xy'])
            assert bool(info['success'])==s['initial_success']
        if actions is None:
            reset()
            start=env.render()
            u.point_env.set_state(np.array(s['goal_xy']),np.zeros(2))
            frames.append([start,env.render()])
        else:
            sid=s['scene']
            path=root/('smoke_actions' if smoke else 'actions')/f'{sid:03d}.npz'
            if not path.exists():continue
            costs=distances(grid,tuple(s['goal_cell']))
            with np.load(path) as f:bank=f['actions']
            assert bank.shape==(62,25,2) and np.abs(bank).max()<=1
            ends=[];coords=[];lengths=[]
            for candidate in bank:
                reset()
                for action in candidate:obs,*_=env.step(action)
                np.testing.assert_allclose(u.goal,s['goal_xy'])
                pt=obs['achieved_goal'].copy()
                coords.append(pt);lengths.append(costs[tuple(u.maze.cell_xy_to_rowcol(pt))]);ends.append(env.render())
            folder=root/('smoke_replays' if smoke else 'replays');folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f'{sid:03d}.npz',frames=ends,xy=coords,bfs=lengths)
    env.close()
    if actions is None:np.savez_compressed(root/'images.npz',pixels=np.asarray(frames))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--replay',action='store_true');ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    render(Path(__file__).resolve().parent,True if a.replay else None,a.smoke)
