import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from cube_score_interventions import regions, transform, outcome, feature_costs


def test_same_area_disjoint_control_and_position_preservation():
    goal=np.full((224,224,3),30,np.uint8); goal[110:120,100:110]=(200,20,20)
    reg=regions(goal); assert reg['eligible']
    a=transform(goal,reg,'erase_goal'); b=transform(goal,reg,'erase_control')
    ma=np.any(a!=goal,axis=-1); mb=np.any(b!=goal,axis=-1)
    assert ma.sum()==mb.sum()==64**2 and not (ma&mb).any()
    kept=transform(goal,reg,'keep_goal'); x,y,xx,yy=reg['goal_box']
    assert np.array_equal(kept[y:yy,x:xx],goal[y:yy,x:xx])
    assert np.array_equal(goal[110:120,100:110],np.broadcast_to((200,20,20),(10,10,3)))


def test_hidden_goal_falls_back_without_dropping_candidates():
    images=np.zeros((63,224,224,3),np.uint8); reg=regions(images[0])
    assert not reg['eligible']
    for v in ('keep_goal','erase_control'): assert np.array_equal(transform(images,reg,v),images)


def test_cosine_scale_invariant_and_l2_not():
    f=np.random.default_rng(42).normal(size=(63,12)); a=feature_costs(f)
    scaled=f*np.linspace(.5,2,63)[:,None]; b=feature_costs(scaled)
    np.testing.assert_allclose(a['cosine'],b['cosine'],rtol=1e-12,atol=1e-12)
    assert not np.allclose(a['l2'],b['l2'])


def test_exact_minima_average_not_arbitrary_success():
    s=np.arange(62,dtype=float); s[1]=0; labels=np.zeros(62,bool); labels[1]=True
    assert outcome(s,labels)==.5


def test_summary_counts_rescue_and_damage_separately(tmp_path):
    import json
    from summarize_cube_interventions import summarize
    for sid in [1,2]:
        p=tmp_path/f'scene-{sid:03d}';p.mkdir()
        (p/'result.json').write_text(json.dumps({'completed':True,'scene':sid,'region':{'eligible':True}}))
        base=np.arange(62,dtype=float); alternate=base.copy();alternate[0],alternate[1]=1,0
        labels=np.zeros(62,bool);labels[1 if sid==1 else 0]=True
        np.savez(p/'scores.npz',original=base,keep_goal=alternate,success=labels,distance_m=np.where(labels,.01,.1))
    c={'variants':['original','keep_goal'],'statistics':{'seed':42,'bootstrap':100}}
    d=summarize(tmp_path,c,[1,2])['subsets']['all']['conditions']['keep_goal']
    assert d['rescued_equivalent']==d['damaged_equivalent']==1
    assert d['delta_pp']==0

