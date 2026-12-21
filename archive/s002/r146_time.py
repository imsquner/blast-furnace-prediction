"""Independent R146 duration head, derived from its fixed model specification.

Only R146's final duration is required for the two-head candidate. No prior
R100/R128/R146 predictions or old implementation are executed or loaded.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge

OFFICIAL = {
    "train/train_features.csv": "9d8e243379b2be13da9884750d26c0825da9bb57df4aa1e57f3537d0ec9284c6",
    "train/train_samples.csv": "1af35e31acb9aa6069903925f7d5e5f472668e080da962e5608f3f9a69f1f9ba",
    "test/test_features.csv": "1b6883ba1a4884ed0b6438922d883b7ac81899295c60504e7cabbd947a27b77d",
    "test/test_samples.csv": "506d4ebe18db7e51267780fb75e04a72c35d009f82cd25d2aa114760048c1174",
}
TIME_CORE = ["total_press_diff", "furnace_throat_temp", "hot_air_temp", "all_quality",
             "coal_rate", "spout_no", "air_press_ratio", "consumption"]
TIME = TIME_CORE + ["aq_x_coal", "c_cq"]
SEEDS = (0, 101, 202)
TIME_CONFIG = dict(depth=4, learning_rate=.05, iterations=450, l2_leaf_reg=5,
                   random_strength=.5, bagging_temperature=.5)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root):
    from dataio import load_tables,RAW
    train,query=load_tables(root)
    return train,query,query[['sample_id','spout_no']].copy(),query[['sample_id']+RAW].copy()


def augment(training, *applications):
    coal_mu, coal_sd = training.coal_rate.mean(), training.coal_rate.std(ddof=0)
    quality_mu, quality_sd = training.all_quality.mean(), training.all_quality.std(ddof=0)
    augmented = []
    for original in applications:
        frame = original.copy()
        frame["aq_x_coal"] = frame.all_quality * frame.coal_rate
        frame["cons_x_coal"] = frame.consumption * frame.coal_rate
        frame["c_cq"] = ((frame.coal_rate - coal_mu) / coal_sd) * ((frame.all_quality - quality_mu) / quality_sd)
        augmented.append(frame)
    return augmented


def cat(seed, config=TIME_CONFIG):
    return CatBoostRegressor(loss_function="RMSE", verbose=False, random_seed=seed,
                             allow_writing_files=False, thread_count=4, task_type="CPU", **config)


def invert_power(estimator, frame):
    return np.clip(estimator.predict(frame[TIME]), 1e-9, None) ** (1 / .3)


def one_time_ensemble(training, queries, labels, base_seed, noisy=None):
    x, q = augment(training, training, queries)
    if noisy is not None:
        _, nq = augment(training, training, noisy)
    predicted, smoothed = [], []
    for offset in SEEDS:
        estimator = cat(base_seed + offset)
        estimator.fit(x[TIME], labels ** .3)
        predicted.append(invert_power(estimator, q))
        if noisy is not None:
            smoothed.append(invert_power(estimator, nq).reshape(-1, 24).mean(axis=1))
    answer = np.mean(predicted, axis=0)
    return (answer, np.mean(smoothed, axis=0)) if noisy is not None else answer


def split_average(training, query, labels, seed, base_seed=31000, noisy=None):
    groups = KFold(3, shuffle=True, random_state=seed)
    raw_predictions = []
    smoothed_predictions = []
    for index, (fit_ids, _) in enumerate(groups.split(training)):
        child = training.iloc[fit_ids]
        result = one_time_ensemble(child, query, labels[fit_ids], base_seed + 10 * index, noisy)
        if noisy is None:
            raw_predictions.append(result)
        else:
            raw_predictions.append(result[0])
            smoothed_predictions.append(result[1])
    mean_raw = np.mean(raw_predictions, axis=0)
    return (mean_raw, np.mean(smoothed_predictions, axis=0)) if noisy is not None else mean_raw


def rowwise_noisy(training, queries, numeric_features):
    scale = training[numeric_features].std(ddof=0).to_numpy(float)
    floor = training[numeric_features].quantile(.005).to_numpy(float)
    ceiling = training[numeric_features].quantile(.995).to_numpy(float)
    randomizer = np.random.default_rng(91223)
    plus = randomizer.standard_normal((12, len(numeric_features)))
    perturb = np.concatenate((plus, -plus), axis=0)
    generated = []
    for row in range(len(queries)):
        current = queries.iloc[[row]].copy()
        values = current[numeric_features].to_numpy(float)[0]
        block = pd.concat([current] * 24, ignore_index=True)
        block.loc[:, numeric_features] = np.clip(values + .16 * perturb * scale, floor, ceiling)
        generated.append(block)
    return pd.concat(generated, ignore_index=True)


def training_calibration(train, y):
    predictions = np.zeros(len(train), dtype=float)
    for fold, (fit_idx, val_idx) in enumerate(KFold(5, shuffle=True, random_state=71).split(train)):
        smaller = train.iloc[fit_idx]
        labels = y[fit_idx]
        complete = one_time_ensemble(smaller, train.iloc[val_idx], labels, 8000 + fold * 1000)
        partial = split_average(smaller, train.iloc[val_idx], labels,
                                seed=71 + 900 + fold, base_seed=31000 + fold * 1000)
        predictions[val_idx] = .5 * complete + .5 * partial
        print("R146 calibration fold", fold + 1, flush=True)
    return predictions


def hybrid_fit_predict(train, query, regularizer, depth, trees):
    left, right = augment(train, train, query)
    transformed_y = train.tap_time_len.to_numpy() ** .3
    spline = make_pipeline(SplineTransformer(n_knots=5, degree=3, include_bias=False),
                           StandardScaler(), Ridge(alpha=regularizer))
    spline.fit(left[TIME], transformed_y)
    residual = transformed_y - spline.predict(left[TIME])
    mean_res, sd_res = residual.mean(), residual.std()
    params = dict(depth=depth, learning_rate=.035, iterations=trees, l2_leaf_reg=10,
                  random_strength=.5, bagging_temperature=.5)
    corrector = cat(11201, params)
    corrector.fit(left[TIME], (residual - mean_res) / sd_res)
    prediction = spline.predict(right[TIME]) + mean_res + sd_res * corrector.predict(right[TIME])
    return np.maximum(prediction, 1e-9) ** (1 / .3)


def auxiliary_branches(training, test, target):
    from pytabkit import RealMLP_TD_Regressor
    from interpret.glassbox import ExplainableBoostingRegressor
    from aplr import APLRRegressor
    import itertools

    x, q = augment(training, training, test)
    transformed_y = target ** .3
    mlp = RealMLP_TD_Regressor(device="cpu", random_state=11701, n_cv=3, n_refit=3,
                                n_threads=2, verbosity=0)
    mlp.fit(x[TIME], transformed_y, cat_col_names=["spout_no"])
    neural_raw = np.asarray(mlp.predict(q[TIME])).ravel()
    changed = q[TIME].copy()
    changed.loc[1, "coal_rate"] += 2.0
    changed_raw = np.asarray(mlp.predict(changed)).ravel()
    unaffected = np.arange(len(q)) != 1
    if not np.allclose(changed_raw[unaffected], neural_raw[unaffected], atol=1e-8, rtol=0):
        raise RuntimeError("RealMLP Time depends on another test row")
    neural = np.maximum(neural_raw, 1e-9) ** (1 / .3)
    print("R146 neural", flush=True)
    ebm = ExplainableBoostingRegressor(interactions=10, n_jobs=1, random_state=11701)
    ebm.fit(x[TIME], transformed_y)
    glassbox = np.maximum(ebm.predict(q[TIME]), 1e-9) ** (1 / .3)
    print("R146 EBM", flush=True)

    candidates = list(itertools.product([1., 10.], [2, 3, 4], [300, 700]))
    errors = {c: [] for c in candidates}
    for fit_idx, validation_idx in ShuffleSplit(2, test_size=.25, random_state=11201).split(training):
        for candidate in candidates:
            predicted = hybrid_fit_predict(training.iloc[fit_idx], training.iloc[validation_idx], *candidate)
            errors[candidate].append(float(np.abs(target[validation_idx] - predicted).sum() / target[validation_idx].sum()))
        print("R146 hybrid validation", len(next(iter(errors.values()))), flush=True)
    selected = min(candidates, key=lambda c: np.mean(errors[c]))
    hybrid = hybrid_fit_predict(training, test, *selected)
    print("R146 hybrid", selected, flush=True)

    aplr = APLRRegressor(m=3000, max_interaction_level=1, n_jobs=1, random_state=11901)
    aplr.fit(x[TIME].to_numpy(), transformed_y, X_names=TIME)
    adaptive = np.maximum(aplr.predict(q[TIME].to_numpy()), 1e-9) ** (1 / .3)
    print("R146 APLR", aplr.get_optimal_m(), flush=True)
    return neural, glassbox, hybrid, adaptive, selected


def execute(data, directory):
    train, test, test_s, test_f = data
    labels = train.tap_time_len.to_numpy(float)
    perturb = rowwise_noisy(train, test, [c for c in test_f.columns if c != "sample_id"])
    full, full_jitter = one_time_ensemble(train, test, labels, 8000, perturb)
    cross, cross_jitter = split_average(train, test, labels, seed=971, noisy=perturb)
    raw = .5 * full + .5 * cross
    jittered = .5 * full_jitter + .5 * cross_jitter
    print("R146 deployment ensemble", flush=True)
    calibration_oof = training_calibration(train, labels)
    grid = np.linspace(0, 1, 101)
    knots, true_knots = np.quantile(calibration_oof, grid), np.quantile(labels, grid)
    monotone_x, pick = np.unique(knots, return_index=True)
    calibrated_jitter = .5 * jittered + .5 * np.interp(jittered, monotone_x, true_knots[pick])
    print("R146 calibration", flush=True)
    mlp, ebm, hybrid, aplr, selection = auxiliary_branches(train, test, labels)
    final = .8 * (.4 * calibrated_jitter + .2 * mlp + .2 * ebm + .2 * hybrid) + .2 * aplr
    assert np.isfinite(final).all() and (final >= 0).all()
    result = pd.DataFrame({"sample_id": test_s.sample_id, "pred_tap_time_len": final})
    assert result.sample_id.equals(test_s.sample_id) and result.sample_id.is_unique
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "time_only.csv"
    result.to_csv(path, index=False, lineterminator="\n")
    (directory / "audit.json").write_text(json.dumps({"source": "official V2 only", "input_hashes": OFFICIAL,
                "time_sha256": sha(path), "hybrid_selection": selection,
                "n_rows": len(result)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(path, sha(path), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    execute(load(args.data_dir), args.output_dir)
