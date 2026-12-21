"""Deterministic official-format writer for all current semifinal IDs."""
import csv,io,zipfile
from pathlib import Path
import numpy as np
def result_bytes(ids,iron,duration):
    ids=list(ids);a=np.asarray(iron,float);b=np.asarray(duration,float)
    if len(ids)!=548 or len(set(ids))!=548 or any(not str(i).startswith('SFV2_TEST_') for i in ids):
        raise ValueError('Exactly 548 unique semifinal test IDs required')
    if a.shape!=(548,) or b.shape!=(548,) or not np.isfinite(a).all() or not np.isfinite(b).all() or (a<0).any() or (b<0).any():
        raise ValueError('Aligned nonnegative finite predictions required')
    text=io.StringIO(newline='');writer=csv.writer(text,lineterminator='\n')
    writer.writerow(['sample_id','pred_tap_iron','pred_tap_time_len'])
    writer.writerows(zip(ids,a,b))
    return text.getvalue().encode('utf-8')
def write_output(directory,ids,iron,duration):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    raw=result_bytes(ids,iron,duration);(directory/'result.csv').write_bytes(raw)
    info=zipfile.ZipInfo('result.csv',(2026,10,25,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
    info.create_system=3;info.external_attr=0o600<<16
    with zipfile.ZipFile(directory/'半决赛预测结果.zip','x') as z:z.writestr(info,raw)
    with zipfile.ZipFile(directory/'半决赛预测结果.zip') as z:
        if z.namelist()!=['result.csv'] or z.testzip() is not None or z.read('result.csv')!=raw:raise ValueError('Invalid official ZIP')
    return raw
