"""R400 own neural-capacity screen; imports only this version's sources."""
import argparse
import csv
import hashlib
import importlib.metadata as metadata
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import local_environment_check as environment_guard
STARTUP_ENVIRONMENT = environment_guard.preflight() if __name__ == '__main__' else None

for key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']:
    os.environ[key] = '2'

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import conditional_head as conditional
import v3_chain as iron
from power_core import coupling, features, load_model, predict_branch, save_model
from source_neural import SourceNeural

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def assemble_blend(chain, log, power):
    arrays = [np.asarray(a, dtype=float) for a in (chain, log, power)]
    if not arrays[0].size or any(a.ndim != 1 or a.shape != arrays[0].shape or
                               not np.isfinite(a).all() or (a <= 0).any() for a in arrays):
        raise ValueError('Three matching, nonempty positive finite branches are required')
    chain, log, power = arrays
    return .2 * chain + .1 * log + .7 * power


def prepare_power_runtime():
    """Enter the declared two-thread head phase after four-thread upstream FT."""
    import torch
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    checked = environment_guard.preflight()
    checked['power_stage_entry'] = {'torch_threads_before': before, 'torch_threads_after': torch.get_num_threads(),
        'source_sha256': sha(__file__), 'installed_environment_or_upstream_recipe_changed': False}
    return checked


def log_inputs(train, query, predicted_time):
    return np.column_stack([conditional.design(train, query), np.log(predicted_time)])


def log_predict(model, x, query, qt, beta, centers):
    z = np.concatenate([model.predict(row.reshape(1, -1)).ravel() for row in x])
    offset = query.spout_no.map(centers).to_numpy(float)
    values = np.exp(z + beta * (np.log(qt) - offset))
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('Invalid log-head prediction')
    return values


def fit_log(train, query, pt, pi, qt, seed, directory):
    from pytabkit import RealMLP_TD_Regressor
    directory.mkdir(parents=True, exist_ok=False)
    yi, yt = train.tap_iron.to_numpy(float), train.tap_time_len.to_numpy(float)
    ei, et = np.log(yi / pi), np.log(yt / pt)
    beta = float(np.clip(np.cov(ei, et, ddof=0)[0, 1] / np.var(et), 0, 1))
    centers = train.groupby('spout_no').tap_time_len.apply(lambda a: float(np.log(a).mean())).to_dict()
    target = np.log(yi) - beta * (np.log(yt) - train.spout_no.map(centers).to_numpy(float))
    x, q = log_inputs(train, train, pt), log_inputs(train, query, qt)
    learner = RealMLP_TD_Regressor(device='cpu', random_state=seed, n_cv=3, n_refit=0, n_threads=2, verbosity=0)
    learner.fit(x, target)
    values = log_predict(learner, q, query, qt, beta, centers)
    path = directory / 'model.joblib'
    joblib.dump(learner, path)
    loaded = joblib.load(path)
    from native_heads import saved_array_fingerprints
    numeric_arrays = saved_array_fingerprints(loaded)
    if not numeric_arrays:
        raise RuntimeError('Saved log model has no numeric array fingerprints')
    rebuilt = log_predict(loaded, q, query, qt, beta, centers)
    if not np.array_equal(values, rebuilt):
        raise RuntimeError('Log-head reload changed canonical predictions')
    reversed_values = log_predict(loaded, q[::-1], query.iloc[::-1], qt[::-1], beta, centers)[::-1]
    changed = q.copy(); changed[1:] += 10
    changed_values = log_predict(loaded, changed, query, qt, beta, centers)
    renamed = query.copy(); renamed['sample_id'] = ['PROBE_' + str(i) for i in range(len(query))]
    rename_values = log_predict(loaded, q, renamed, qt, beta, centers)
    if not np.array_equal(values, reversed_values) or not np.array_equal(values, rename_values) or changed_values[0] != values[0]:
        raise RuntimeError('Canonical log inference depends on cohort/order')
    batch = learner.predict(q).ravel()
    single = np.concatenate([learner.predict(row[None, :]).ravel() for row in q])
    delta = float(np.max(np.abs(batch - single)))
    if delta > 1e-5:
        raise RuntimeError('Log single/batch numerical difference beyond declared log-target tolerance')
    pd.DataFrame({'sample_id': query.sample_id, 'pred_tap_iron': values}).to_csv(directory / 'branch.csv', index=False, lineterminator='\n')
    write_json(directory / 'audit.json', {'seed': seed, 'beta': beta, 'centers': centers,
               'fit_ids': train.sample_id.tolist(), 'query_ids': query.sample_id.tolist(),
               'n_cv': 3, 'n_refit': 0, 'saved_model_sha256': sha(path), 'numeric_arrays': numeric_arrays,
               'canonical_reload_exact': True, 'canonical_order_and_cohort_exact': True,
               'complete_changed_cohort_first_row_exact': True, 'sample_id_rename_exact': True,
               'single_batch_max_abs_log': delta, 'formal_inference': 'one row at a time',
               'source_sha256': sha(__file__), 'result_sha256': sha(directory / 'branch.csv')})
    print('LOG', seed, 'complete', flush=True)
    return values

