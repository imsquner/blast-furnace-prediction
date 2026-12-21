"""Self-contained fixed SourceNeural recipe candidates for R400 screening."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from power_core import IRON, coupling, load_model, save_model
from source_neural import SourceNeural

KINDS = ('COMPACT_REG128',)
RECIPES = {'COMPACT_REG128': {'width':128,'epochs':256,'lr':0.2,'wd':0.06,'wd_factor_power':2}}
SPLIT_SEED = 11700
FEATURE_COLUMNS = IRON + ['spout_no']
TOY_ENV = 'AIC_S002_ALLOW_TOY_EPOCHS'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def verify_config(config):
    if (config.get('version') != 'S002_COMPACT_BASELINE_2026-10-25' or
        config.get('candidates') != list(KINDS) or config.get('candidate_model_configs') != RECIPES or
        config.get('feature_count') != 21 or config.get('iron_exponent') != .1 or
        config.get('time_exponent') != .3 or config.get('combination') != {'chain':.2,'log':.1,'power':.7}):
        raise ValueError('Frozen semifinal final recipe changed')
    return True


def positive(values, n, name):
    array = np.asarray(values, dtype=float)
    if array.shape != (n,) or not np.isfinite(array).all() or (array <= 0).any():
        raise ValueError(f'{name}: aligned finite positive values required')
    return array


def metadata(train, kind, coefficient, centers, toy_epoch_limit=None):
    if kind not in RECIPES:
        raise ValueError('Unknown R400 neural recipe: ' + str(kind))
    if toy_epoch_limit is not None and (type(toy_epoch_limit) is not int or not 5 <= toy_epoch_limit < RECIPES[kind]['epochs']):
        raise ValueError('Toy epoch limit must be an explicit shortened test-only schedule')
    return {
        'schema': 1,
        'kind': kind,
        'recipe': dict(RECIPES[kind]),
        'columns': FEATURE_COLUMNS,
        'feature_count': 21,
        'coal_mean': float(train.coal_rate.mean()),
        'coal_std': float(train.coal_rate.std(ddof=0)),
        'quality_mean': float(train.all_quality.mean()),
        'quality_std': float(train.all_quality.std(ddof=0)),
        'coefficient': float(coefficient),
        'centers': {str(int(key)): float(value) for key, value in centers.items()},
        'iron_exponent': 0.1,
        'time_exponent': 0.3,
        'inverse_exponent': 10,
        'test_only_toy_schedule': toy_epoch_limit is not None,
        'toy_epoch_limit': toy_epoch_limit,
    }


def raw_features(meta, frame, predicted_time):
    kind = meta.get('kind')
    if (meta.get('schema') != 1 or kind not in RECIPES or meta.get('recipe') != RECIPES[kind] or
            meta.get('columns') != FEATURE_COLUMNS or meta.get('feature_count') != 21 or
            meta.get('iron_exponent') != 0.1 or meta.get('time_exponent') != 0.3 or
            meta.get('inverse_exponent') != 10):
        raise ValueError('Frozen R400 21-feature conditional recipe schema required')
    stats = np.asarray([meta.get(k, np.nan) for k in ('coal_mean', 'coal_std', 'quality_mean', 'quality_std', 'coefficient')], dtype=float)
    if not np.isfinite(stats).all() or stats[1] <= 0 or stats[3] <= 0:
        raise ValueError('Finite positive fit-only feature statistics required')
    if any(str(int(spout)) not in meta['centers'] for spout in frame.spout_no):
        raise ValueError('Known fit spout center required')
    pt = positive(predicted_time, len(frame), 'Time teacher')
    coal = frame.coal_rate.to_numpy(float)
    quality = frame.all_quality.to_numpy(float)
    ccq = ((coal - meta['coal_mean']) / meta['coal_std']) * ((quality - meta['quality_mean']) / meta['quality_std'])
    matrix = np.column_stack([
        frame[FEATURE_COLUMNS].to_numpy(float),
        coal * quality,
        coal * frame.consumption.to_numpy(float),
        ccq,
        np.log(pt),
    ])
    if matrix.shape != (len(frame), 21) or not np.isfinite(matrix).all():
        raise ValueError('Finite aligned 21-dimensional conditional features required')
    return matrix


def canonical(members, meta, query, query_time):
    qt = positive(query_time, len(query), 'Query Time')
    x = raw_features(meta, query, qt)
    if len(members) != 3:
        raise ValueError('Exactly three recipe members required')
    outputs = []
    for i, row in enumerate(x):
        latent = float(np.mean([model.predict(row[None, :])[0] for model in members]))
        restored = latent + meta['coefficient'] * (qt[i] ** 0.3 - meta['centers'][str(int(query.spout_no.iloc[i]))])
        outputs.append(max(restored, 1e-8) ** 10)
    return positive(outputs, len(query), 'Restored Iron')


def checkpoint_fingerprints(path):
    load_model(path)
    with np.load(path, allow_pickle=False) as archive:
        result = {}
        for key in sorted(archive.files):
            array = archive[key]
            if array.dtype.hasobject or not array.size or not np.isfinite(array).all():
                raise ValueError('Finite numeric schema-1 arrays required: ' + key)
            result[key] = {'shape': list(array.shape), 'dtype': str(array.dtype),
                           'sha256': hashlib.sha256(array.tobytes()).hexdigest()}
        if len(result) != 106:
            raise ValueError('Exactly 106 schema-1 SourceNeural arrays required')
        return result


def load_saved(directory, *, allow_toy=False):
    directory = Path(directory)
    meta = json.loads((directory / 'metadata.json').read_text(encoding='utf-8'))
    audit = json.loads((directory / 'audit.json').read_text(encoding='utf-8'))
    kind = meta.get('kind')
    toy = meta.get('test_only_toy_schedule') is True
    if toy and not allow_toy:
        raise ValueError('Toy-schedule checkpoint cannot be used by the screening verifier or production path')
    if (kind not in RECIPES or meta.get('recipe') != RECIPES[kind] or
            meta.get('schema') != 1 or meta.get('feature_count') != 21 or
            sha(directory / 'metadata.json') != audit.get('metadata_sha256') or len(audit.get('members', [])) != 3):
        raise ValueError('Own R400 recipe metadata, audit hash, and three members required')
    expected_toy_epochs = meta.get('toy_epoch_limit') if toy else RECIPES[kind]['epochs']
    if type(expected_toy_epochs) is not int or not 5 <= expected_toy_epochs <= RECIPES[kind]['epochs']:
        raise ValueError('Invalid recorded SourceNeural training horizon')
    members = []
    for j, record in enumerate(audit['members']):
        name = f'member{j}.npz'
        if (record.get('model_file') != name or sha(directory / name) != record.get('model_sha256') or
                checkpoint_fingerprints(directory / name) != record.get('numeric_arrays')):
            raise ValueError('R400 member filename, content hash, or array fingerprints changed')
        model = load_model(directory / name)
        recipe = RECIPES[kind]
        actual = {'seed': model.seed, 'width': model.width, 'epochs': model.epochs,
                  'lr': model.lr, 'wd': model.wd, 'wd_factor_power': model.wd_factor_power}
        expected = {'seed': SPLIT_SEED + j, 'width': recipe['width'], 'epochs': expected_toy_epochs,
                    'lr': recipe['lr'], 'wd': recipe['wd'], 'wd_factor_power': recipe['wd_factor_power']}
        if (actual != expected or model.dim != 21 or model.best_epoch != record.get('best_epoch') or
                record.get('network_config') != actual or record.get('toy_test_only') is not toy):
            raise ValueError('Loaded member does not match its recorded R400 recipe/config')
        members.append(model)
    return members, meta


def fit_predict(kind, train, query, predicted_time, predicted_iron, query_time, directory, *, _toy_epoch_limit=None):
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    if kind not in RECIPES:
        raise ValueError('Unknown R400 neural recipe: ' + str(kind))
    if set(train.sample_id) & set(query.sample_id) or any(column in query for column in ('tap_iron', 'tap_time_len')):
        raise ValueError('Disjoint public query without target labels required')
    if _toy_epoch_limit is not None and os.environ.get(TOY_ENV) != '1':
        raise ValueError('Short training is available only to explicitly enabled toy tests')
    if _toy_epoch_limit is not None and (type(_toy_epoch_limit) is not int or not 5 <= _toy_epoch_limit < RECIPES[kind]['epochs']):
        raise ValueError('Toy schedule must be at least five epochs and shorter than the fixed recipe')
    pt = positive(predicted_time, len(train), 'Fit Time teacher')
    pi = positive(predicted_iron, len(train), 'Fit Iron teacher')
    qt = positive(query_time, len(query), 'Query Time')
    target, coefficient, centers = coupling(train, pt, pi)
    meta = metadata(train, kind, coefficient, centers, _toy_epoch_limit)
    x = raw_features(meta, train, pt)
    directory.mkdir(parents=True)
    members, audits = [], []
    recipe = RECIPES[kind]
    for j, (fit_ix, selection_ix) in enumerate(KFold(3, shuffle=True, random_state=SPLIT_SEED).split(train)):
        config = dict(recipe)
        if _toy_epoch_limit is not None:
            config['epochs'] = _toy_epoch_limit
        model = SourceNeural(seed=SPLIT_SEED + j, **config).fit(
            x[fit_ix], target[fit_ix], x[selection_ix], target[selection_ix])
        model_path = directory / f'member{j}.npz'
        save_model(model, model_path)
        fingerprints = checkpoint_fingerprints(model_path)
        network_config = {'seed': model.seed, 'width': model.width, 'epochs': model.epochs,
                          'lr': model.lr, 'wd': model.wd, 'wd_factor_power': model.wd_factor_power}
        audits.append({
            'model_file': model_path.name,
            'model_sha256': sha(model_path),
            'numeric_arrays': fingerprints,
            'fit_ids': train.iloc[fit_ix].sample_id.tolist(),
            'selection_ids': train.iloc[selection_ix].sample_id.tolist(),
            'best_epoch': int(model.best_epoch),
            'network_config': network_config,
            'toy_test_only': _toy_epoch_limit is not None,
            'top5_epochs': [int(item[1]) for item in model.snapshots],
            'top5_selection_scores': [float(item[0]) for item in model.snapshots],
            'training_history': [float(value) for value in model.history],
        })
        members.append(model)
        print('R400 RECIPE MEMBER', kind, j, model.width, model.lr, model.wd, model.best_epoch, flush=True)
    write_json(directory / 'metadata.json', meta)
    audit = {
        'members': audits,
        'metadata_sha256': sha(directory / 'metadata.json'),
        'fit_ids': train.sample_id.tolist(),
        'query_ids': query.sample_id.tolist(),
        'query_labels_read': False,
        'toy_test_only': _toy_epoch_limit is not None,
        'recipe': dict(recipe),
        'coefficient': coefficient,
        'centers': {str(int(key)): float(value) for key, value in centers.items()},
        'selection_scope': 'Original normalized latent MSE on each member selection fold; global fit-label and fresh strict-OOF coupling is shared and not an independent nested full-chain evaluation.',
    }
    write_json(directory / 'audit.json', audit)
    loaded, loaded_meta = load_saved(directory, allow_toy=_toy_epoch_limit is not None)
    values = canonical(members, meta, query, qt)
    rebuilt = canonical(loaded, loaded_meta, query, qt)
    reverse = canonical(loaded, loaded_meta, query.iloc[::-1], qt[::-1])[::-1]
    renamed = query.copy()
    renamed['sample_id'] = ['R400_ID_PROBE_' + str(j) for j in range(len(query))]
    renamed_values = canonical(loaded, loaded_meta, renamed, qt)
    changed = query.copy()
    changed.loc[changed.index[1:], IRON] = changed.loc[changed.index[1:], IRON].to_numpy(float) * 1.1
    changed_time = qt.copy()
    changed_time[1:] *= 1.2
    if (not np.array_equal(values, rebuilt) or not np.array_equal(values, reverse) or
            not np.array_equal(values, renamed_values) or
            canonical(loaded, loaded_meta, changed, changed_time)[0] != values[0]):
        raise RuntimeError('R400 candidate canonical reload/order/ID/cohort checks failed')
    branch = directory / 'branch.csv'
    pd.DataFrame({'sample_id': query.sample_id, 'pred_tap_iron': values}).to_csv(branch, index=False, lineterminator='\n')
    audit.update(result_sha256=sha(branch), canonical_reload_exact=True,
                 canonical_order_ID_and_cohort_exact=True, source_sha256=sha(__file__))
    write_json(directory / 'audit.json', audit)
    return values
