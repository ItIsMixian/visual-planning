import sys,json,datetime
from pathlib import Path
from types import SimpleNamespace
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import launch_cube_physical_container as launcher


def configure(monkeypatch,tmp_path,now,restart):
    out=tmp_path/'out';out.mkdir()
    monkeypatch.setenv('SLURM_JOB_ID','123');monkeypatch.setenv('SLURM_RESTART_COUNT',str(restart))
    monkeypatch.setattr(sys,'argv',['launch','--root',str(tmp_path),'--run',str(tmp_path),'--cache',str(tmp_path),'--output',str(out),'--container-launcher',str(tmp_path/'container.sh')])
    monkeypatch.setattr(launcher.time,'time',lambda:now)
    stamp=datetime.datetime.fromtimestamp(now,datetime.timezone.utc).isoformat().split('+')[0]
    monkeypatch.setattr(launcher.subprocess,'check_output',lambda *args,**kwargs:'JobId=123 StartTime='+stamp)
    return out


def test_requeue_does_not_reset_budget(monkeypatch,tmp_path):
    first=1800000000;now=first+3600;out=configure(monkeypatch,tmp_path,now,1)
    original={'first_allocation_start':first,'deadline':first+330*60}
    (out/'budget-window.json').write_text(json.dumps(original));updates=[];calls=[]
    monkeypatch.setattr(launcher.subprocess,'run',lambda args,**kwargs:updates.append(args) or SimpleNamespace(returncode=0,stdout='',stderr=''))
    monkeypatch.setattr(launcher.subprocess,'call',lambda args,**kwargs:calls.append(args) or 0)
    with pytest.raises(SystemExit) as e:launcher.main()
    assert e.value.code==0 and len(calls)==1
    assert json.loads((out/'budget-window.json').read_text())==original
    assert 'TimeLimit=270' in updates[0]


def test_expired_budget_cannot_launch_container(monkeypatch,tmp_path):
    now=1800000000;out=configure(monkeypatch,tmp_path,now,1)
    (out/'budget-window.json').write_text(json.dumps({'first_allocation_start':now-20000,'deadline':now-1}))
    monkeypatch.setattr(launcher.subprocess,'call',lambda *args,**kwargs:pytest.fail('GPU container must not start'))
    launcher.main();assert (out/'budget-stop.json').exists()
