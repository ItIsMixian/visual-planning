import hashlib,json
import pytest
from visual_planning.protocol_integrity import verify_protocol_file

@pytest.mark.parametrize('key',['sha256','protocol_sha256'])
def test_both_existing_schemas_and_tamper_detection(tmp_path,key):
    p=tmp_path/'protocol.json';p.write_text('{"scene": 1}')
    (tmp_path/'freeze.json').write_text(json.dumps({key:hashlib.sha256(p.read_bytes()).hexdigest()}))
    assert verify_protocol_file(p)=={'scene':1}
    p.write_text('{"scene": 2}')
    with pytest.raises(ValueError):verify_protocol_file(p)

def test_conflicting_aliases_are_not_silently_accepted(tmp_path):
    p=tmp_path/'protocol.json';p.write_text('{}');good=hashlib.sha256(p.read_bytes()).hexdigest()
    (tmp_path/'freeze.json').write_text(json.dumps({'sha256':good,'protocol_sha256':'0'*64}))
    with pytest.raises(ValueError):verify_protocol_file(p)
