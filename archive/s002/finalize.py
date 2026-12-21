"""Fit only the frozen final log and compact power heads, then write new test predictions."""
from pathlib import Path
import json
import local_environment_check as guard
ENV=guard.preflight()
import numpy as np
import pandas as pd
import conditional_head as conditional
import experiment as helpers
from neural_recipe_head import fit_predict,verify_config
from submission import write_output
ROOT=Path(__file__).resolve().parents[1]
def main():
    config=json.loads((ROOT/'config.json').read_text(encoding='utf-8'));verify_config(config)
    train,query=conditional.load()
    pt,_=conditional.verified_oof('time',train,query)
    pi,_=conditional.verified_oof('iron',train,query)
    time_path=ROOT/'retrained_time/time_only.csv';audit=json.loads(time_path.with_suffix('.json').read_text())
    if helpers.sha(time_path)!=audit['result_sha256'] or audit['fit_ids']!=train.sample_id.tolist() or audit['query_ids']!=query.sample_id.tolist():raise ValueError('Time provenance mismatch')
    tf=pd.read_csv(time_path);chain=pd.read_csv(ROOT/'retrained_v3/v32/iron_only.csv')
    if not tf.sample_id.equals(query.sample_id) or not chain.sample_id.equals(query.sample_id):raise ValueError('Upstream ID alignment')
    qt=tf.pred_tap_time_len.to_numpy(float)
    helpers.write_json(ROOT/'power_runtime_entry.json',helpers.prepare_power_runtime())
    log=helpers.fit_log(train,query,pt,pi,qt,11700,ROOT/'models/log_11700')
    power=fit_predict('COMPACT_REG128',train,query,pt,pi,qt,ROOT/'models/compact_reg128')
    iron=helpers.assemble_blend(chain.pred_tap_iron.to_numpy(float),log,power)
    write_output(ROOT/'candidate',query.sample_id,iron,qt)
    helpers.write_json(ROOT/'candidate/audit.json',{'CSV_sha256':helpers.sha(ROOT/'candidate/result.csv'),
      'ZIP_sha256':helpers.sha(ROOT/'candidate/半决赛预测结果.zip'),'training_rows':2754,'test_rows':548,
      'recipe':config,'old_models_predictions_OOF_loaded':False,'all_upstream_stages_fresh':True,
      'conditional_predictors_saved':4,'all_upstream_weights_saved_and_reloaded':False,
      'cross_machine_reproduction_verified':False,'online_score':None})
    print('FORMAL_COMPLETE',helpers.sha(ROOT/'candidate/result.csv'),flush=True)
if __name__=='__main__':main()
