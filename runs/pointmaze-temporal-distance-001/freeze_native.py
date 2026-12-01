from pathlib import Path
from collections import deque
from importlib.metadata import version
import hashlib,json,subprocess
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np

out=Path(__file__).resolve().parent
cfg=json.loads((out/'native_config.json').read_text(encoding='utf-8-sig'))
def save(name,x):
    with (out/name).open('x',encoding='utf8') as f: json.dump(x,f,indent=2)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def distances(grid, goal):
    dist={goal:0}; queue=deque([goal])
    while queue:
        r,c=queue.popleft()
        for cell in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
            if cell in grid and cell not in dist:
                dist[cell]=1+dist[r,c];queue.append(cell)
    return dist

def main():
    gym.register_envs(gymnasium_robotics)
    env=gym.make(cfg['env'],render_mode='rgb_array',width=96,height=96)
    try:
        native=env.unwrapped;native.position_noise_range=0;maze=native.maze; grid=maze.maze_map
        cells=[(r,c) for r,row in enumerate(grid) for c,v in enumerate(row) if v!=1]
        rng=np.random.Generator(np.random.PCG64(cfg['seed']))
        ids=rng.choice(len(cells)**2,size=cfg['scene_count'],replace=False)
        pairs=[(cells[int(i)//len(cells)],cells[int(i)%len(cells)]) for i in ids]
        lookup={g:distances(set(cells),g) for _,g in pairs}
        records=[]
        for scene,(s,g) in enumerate(pairs):
            obs,info=env.reset(seed=cfg['seed']+scene,options=dict(reset_cell=s,goal_cell=g))
            a=maze.cell_rowcol_to_xy(s);b=maze.cell_rowcol_to_xy(g)
            np.testing.assert_allclose(obs['achieved_goal'],a);np.testing.assert_allclose(obs['desired_goal'],b)
            np.testing.assert_allclose(native.data.qvel,0)
            if scene==0:
                for kind,name in [(mujoco.mjtObj.mjOBJ_GEOM,'particle_geom'),(mujoco.mjtObj.mjOBJ_SITE,'particle_site'),(mujoco.mjtObj.mjOBJ_SITE,'target')]:
                    key=mujoco.mj_name2id(native.model,kind,name)
                    if key>=0:
                        if kind==mujoco.mjtObj.mjOBJ_GEOM: native.model.geom_size[key,0]=.4
                        else:
                            native.model.site_size[key,0]=.4
                            if name=='target': native.model.site_rgba[key,3]=1
                start_frame=env.render()
                for _ in range(25):env.step(np.zeros(2,dtype=np.float32))
                end_frame=env.render()
                assert start_frame.shape==end_frame.shape==(96,96,3) and start_frame.dtype==np.uint8
                smoke=dict(start_pixels_sha256=hashlib.sha256(start_frame.tobytes()).hexdigest(),last_pixels_sha256=hashlib.sha256(end_frame.tobytes()).hexdigest(),steps=25)
            length=lookup[g][s];straight=float(np.linalg.norm(a-b)/maze.maze_size_scaling)
            initial=bool(info['success']);ratio=None if initial else length/straight
            records.append(dict(scene=scene,reset_seed=cfg['seed']+scene,start_cell=s,goal_cell=g,start_xy=a.tolist(),goal_xy=b.tolist(),initial_success=initial,bfs=length,straight=straight,ratio=ratio,stratum='initial_success' if initial else 'blocked' if ratio>=cfg['blocked_ratio_min'] else 'open'))
        save('native_map.json',grid);save('scenes.json',records)
        print({k:sum(x['stratum']==k for x in records) for k in ('initial_success','blocked','open')})
        save('sampling_receipt.json',dict(status='success',scope='local native environment and map, no model',smoke=smoke,
            git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dirty=bool(subprocess.check_output(['git','status','--porcelain'])),
            versions={p:version(p) for p in ('gymnasium','gymnasium-robotics','mujoco','numpy')},hashes={p.name:digest(p) for p in [Path(__file__),out/'native_config.json',out/'native_map.json',out/'scenes.json']},free_cells=len(cells)))
    finally:env.close()
if __name__=='__main__':main()

