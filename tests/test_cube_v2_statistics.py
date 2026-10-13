import importlib.util
from pathlib import Path
import pytest

spec=importlib.util.spec_from_file_location('comparison',Path(__file__).parents[1]/'scripts/compare_cube_v2_statistics.py')
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


def test_identical_outcomes_have_zero_paired_difference_despite_row_permutation():
    old={'records':[{'scene':i,'groups':[i,1-i,0,0],'scores':{k:{'success':i} for k in ('P','T','E')}} for i in (0,1)]}
    new={'rows':[{'scene':i,'group_values':[i,1-i,0,0],**{k:i for k in ('P','T','E')}} for i in (1,0)]}
    result=mod.compare(old,new)
    assert result['metrics']['P']['old']['ci95']==[0.,1.]
    for metric in result['metrics'].values():
        assert metric['v2_minus_old']['ci95']==[0.,0.]
    new['rows'][0]['scene']=99
    with pytest.raises(AssertionError,match='scene sets'):mod.compare(old,new)
