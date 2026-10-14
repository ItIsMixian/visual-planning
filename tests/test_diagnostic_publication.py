import json,sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from publish_diagnostic_dataset import scenes

def record(root,relative,sid):
 p=root/relative/"result.json";p.parent.mkdir(parents=True);p.write_text(json.dumps({"completed":True,"scene":sid}))

def test_only_canonical_scenes_not_attempts(tmp_path):
 record(tmp_path,"worker-00/scene-001",1)
 record(tmp_path,"node-2/worker-13/scene-003",3)
 record(tmp_path,"attempts/worker-00/try/scene-001",1)
 assert set(scenes(tmp_path))=={1,3}

def test_duplicate_scene_is_rejected(tmp_path):
 record(tmp_path,"worker-00/scene-001",1)
 record(tmp_path,"worker-01/scene-001",1)
 with pytest.raises(AssertionError):scenes(tmp_path)

from download_diagnostic_dataset import safe_path

@pytest.mark.parametrize("name",["../escape","/absolute","a/../../escape","C:/escape","a\\b"])
def test_download_rejects_unsafe_paths(tmp_path,name):
 with pytest.raises(ValueError):safe_path(tmp_path,name)

def test_download_keeps_cohort_path(tmp_path):
 assert safe_path(tmp_path,"cube/scenes/000001/actions.npy")==tmp_path/"cube/scenes/000001/actions.npy"
