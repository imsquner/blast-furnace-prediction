"""Fresh implementation of the specified v2.6/v2.7/v3.2 computation.

Only official V2 input tables and this run's intermediate files enter training.
The older source package is a parameter/architecture reference, never imported.
"""
import argparse
import hashlib
import os
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd

HASHES = {
    "train/train_features.csv": "9d8e243379b2be13da9884750d26c0825da9bb57df4aa1e57f3537d0ec9284c6",
    "train/train_samples.csv": "1af35e31acb9aa6069903925f7d5e5f472668e080da962e5608f3f9a69f1f9ba",
    "test/test_features.csv": "1b6883ba1a4884ed0b6438922d883b7ac81899295c60504e7cabbd947a27b77d",
    "test/test_samples.csv": "506d4ebe18db7e51267780fb75e04a72c35d009f82cd25d2aa114760048c1174",
}
RAW = ["air_volume", "cold_air_press", "hot_air_press", "oxygen", "hot_air_temp", "coal_rate",
       "humidity", "gas_rate", "furnace_top_press", "upper_press_diff", "lower_press_diff",
       "total_press_diff", "air_press_ratio", "furnace_top_temp_avg", "air_speed",
       "furnace_throat_temp", "pig", "all_quality", "consumption", "fuel_rate", "coke_rate"]
IRON = ["air_volume", "oxygen", "pig", "total_press_diff", "consumption", "fuel_rate",
        "furnace_throat_temp", "hot_air_temp", "all_quality", "coal_rate", "air_press_ratio",
        "lower_press_diff", "hot_air_press", "air_speed", "cold_air_press", "furnace_top_press",
        "aq_x_coal", "cons_x_coal", "c_cq"]
TIME = ["total_press_diff", "furnace_throat_temp", "hot_air_temp", "all_quality", "coal_rate",
        "spout_no", "air_press_ratio", "consumption", "aq_x_coal", "c_cq"]
PRESSURE = ["upper_press_diff", "lower_press_diff", "hot_air_press", "furnace_top_press"]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def official_tables(root):
    from dataio import load_tables
    train,query=load_tables(root)
    return train,query,query[['sample_id','spout_no']].copy()


def interactions(fit_frame, *frames):
    coal_center, coal_scale = fit_frame.coal_rate.mean(), fit_frame.coal_rate.std(ddof=0)
    quality_center, quality_scale = fit_frame.all_quality.mean(), fit_frame.all_quality.std(ddof=0)
    result = []
    for frame in frames:
        x = frame.copy()
        x["aq_x_coal"] = x.all_quality * x.coal_rate
        x["cons_x_coal"] = x.consumption * x.coal_rate
        x["c_cq"] = ((x.coal_rate - coal_center) / coal_scale) * ((x.all_quality - quality_center) / quality_scale)
        result.append(x)
    return result


def write_predictions(path, sample_ids, iron, duration):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"sample_id": sample_ids,
                          "pred_tap_iron": np.maximum(iron, 0),
                          "pred_tap_time_len": np.maximum(duration, 0)})
    assert len(frame) == len(sample_ids) and frame.sample_id.is_unique and frame.sample_id.equals(sample_ids.reset_index(drop=True))
    assert np.isfinite(frame.iloc[:, 1:].to_numpy()).all() and (frame.iloc[:, 1:] >= 0).all().all()
    frame.to_csv(path, index=False, lineterminator="\n")
    print(path, file_hash(path), flush=True)


def write_iron(path, sample_ids, iron):
    path.parent.mkdir(parents=True, exist_ok=True)
    output = pd.DataFrame({"sample_id": sample_ids, "pred_tap_iron": iron})
    assert len(output) == len(sample_ids) and output.sample_id.equals(sample_ids.reset_index(drop=True))
    assert np.isfinite(output.pred_tap_iron).all() and (output.pred_tap_iron >= 0).all()
    output.to_csv(path, index=False, lineterminator="\n")
    print(path, file_hash(path), flush=True)


def cat_model(seed, depth, rate, rounds, bootstrap, strength=.5, regularizer=5, temperature=.5, fraction=.9):
    from catboost import CatBoostRegressor
    config = dict(loss_function="RMSE", depth=depth, learning_rate=rate,
                  iterations=rounds, random_seed=seed, l2_leaf_reg=regularizer,
                  random_strength=strength, thread_count=1, task_type="CPU",
                  verbose=False, allow_writing_files=False)
    if bootstrap == "bern":
        config.update(bootstrap_type="Bernoulli", subsample=fraction)
    else:
        config.update(bagging_temperature=temperature)
    return CatBoostRegressor(**config)


def one_cat_bag(x, x_test, target_i, target_t, seed_offset, boot):
    short_time = TIME[:-1]
    log_i, log_t = np.log(target_i), np.log(target_t)
    slope = float(np.cov(log_t, log_i, ddof=0)[0, 1] / np.var(log_t))
    duration_heads = []
    for shift, cols, strength in [(8000, TIME, 1.5), (8100, short_time, .5),
                                   (8200, TIME + PRESSURE, .5)]:
        learner = cat_model(seed_offset + shift, 4, .05, 650, boot, strength=strength)
        learner.fit(x[cols], target_t ** .3)
        duration_heads.append(np.clip(learner.predict(x_test[cols]), 1e-9, None) ** (1 / .3))
    duration = .6 * duration_heads[0] + .2 * duration_heads[1] + .2 * duration_heads[2]
    direct = cat_model(seed_offset + 5000, 3, .03, 1400, boot, strength=1.2,
                       regularizer=15, temperature=.8, fraction=.7)
    direct.fit(x[IRON], target_i ** .2)
    direct_prediction = np.clip(direct.predict(x_test[IRON]), 1e-9, None) ** 5
    aux_cols = RAW + ["spout_no", "c_cq"]
    aux = cat_model(seed_offset + 11000, 3, .03, 450, boot,
                    regularizer=15, fraction=.7)
    aux.fit(x[aux_cols], log_i - .75 * slope * log_t)
    auxiliary_prediction = np.exp(aux.predict(x_test[aux_cols]) + .75 * slope * np.log(np.clip(duration, 1e-9, None)))
    return .4 * direct_prediction + .6 * auxiliary_prediction, duration


def stage26(data, output):
    train, test, test_s = data
    x, q = interactions(train, train[RAW + ["spout_no"]], test[RAW + ["spout_no"]])
    yi = train.tap_iron.to_numpy(float)
    yt = train.tap_time_len.to_numpy(float)
    families = {}
    for boot, n, start in [("bay", 5, 0), ("bern", 9, 20000)]:
        runs = []
        for number in range(n):
            runs.append(one_cat_bag(x, q, yi, yt, start + 101 * number, boot))
            print("v26", boot, number + 1, flush=True)
        families[boot] = (np.mean([z[0] for z in runs], axis=0),
                          np.mean([z[1] for z in runs], axis=0))
        write_predictions(output / "v26" / f"{boot}.csv", test_s.sample_id, *families[boot])
    combined = (.35 * families["bay"][0] + .65 * families["bern"][0],
                .35 * families["bay"][1] + .65 * families["bern"][1])
    write_predictions(output / "v26" / "result.csv", test_s.sample_id, *combined)


def stage27(data, output):
    import torch
    from torch import nn
    from sklearn.preprocessing import StandardScaler

    torch.set_num_threads(4)

    class TokensTransformer(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.linear_weight = nn.Parameter(torch.randn(width, 64) * .02)
            self.linear_bias = nn.Parameter(torch.zeros(width, 64))
            self.feature_bias = nn.Parameter(torch.zeros(width, 64))
            self.class_token = nn.Parameter(torch.randn(1, 1, 64) * .02)
            layer = nn.TransformerEncoderLayer(64, 4, 256, .1, activation="gelu", batch_first=True, norm_first=True)
            self.transformer = nn.TransformerEncoder(layer, 3)
            self.norm = nn.LayerNorm(64)
            self.regressor = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Dropout(.1), nn.Linear(32, 1))

        def forward(self, values):
            tokens = values.unsqueeze(-1) * self.linear_weight.unsqueeze(0) + self.linear_bias.unsqueeze(0) + self.feature_bias.unsqueeze(0)
            represented = torch.cat([self.class_token.expand(values.shape[0], -1, -1), tokens], dim=1)
            return self.regressor(self.norm(self.transformer(represented)[:, 0])).squeeze(-1)

    def train_one(x, y, xq, seed):
        torch.manual_seed(seed)
        net = TokensTransformer(x.shape[1])
        optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 120)
        tx, ty, tq = [torch.tensor(v, dtype=torch.float32) for v in (x, y, xq)]
        for _ in range(120):
            net.train()
            order = torch.randperm(len(tx))
            for begin in range(0, len(tx), 256):
                ids = order[begin:begin + 256]
                optimizer.zero_grad()
                torch.mean((net(tx[ids]) - ty[ids]) ** 2).backward()
                optimizer.step()
            scheduler.step()
        net.eval()
        with torch.no_grad():
            return net(tq).numpy()

    train, test, test_s = data
    normalizer = StandardScaler().fit(train[RAW + ["spout_no"]].to_numpy(float))
    xt = normalizer.transform(train[RAW + ["spout_no"]].to_numpy(float))
    xq = normalizer.transform(test[RAW + ["spout_no"]].to_numpy(float))
    base = pd.read_csv(output / "v26/result.csv")
    assert base.sample_id.equals(test_s.sample_id)
    y = train.tap_iron.to_numpy(float)
    scaler = StandardScaler().fit(y.reshape(-1, 1))
    ys = scaler.transform(y.reshape(-1, 1)).ravel()
    members = []
    for member in range(5):
        scaled = train_one(xt, ys, xq, 2026 + 137 * member)
        members.append(scaler.inverse_transform(scaled.reshape(-1, 1)).ravel())
        print("v27 Iron", member + 1, flush=True)
    ft_iron = np.mean(members, axis=0)
    write_iron(output / "v27/iron_only.csv", test_s.sample_id,
               np.maximum(.9 * base.pred_tap_iron.to_numpy() + .1 * ft_iron, 0))


def stage32(data, output):
    from pytabkit.models.sklearn.sklearn_interfaces import RealMLP_TD_Regressor

    train, test, test_s = data
    x, q = interactions(train, train, test)
    base = pd.read_csv(output / "v27/iron_only.csv")
    assert base.sample_id.equals(test_s.sample_id)
    estimator = RealMLP_TD_Regressor(device="cpu", random_state=11700,
                                      n_cv=3, n_refit=3, n_threads=2, verbosity=0)
    estimator.fit(x[IRON].to_numpy(copy=True),
                  np.asarray(train.tap_iron.to_numpy(float), dtype=float) ** .1)
    transformed = estimator.predict(q[IRON].to_numpy(copy=True)).ravel()
    changed = q[IRON].copy()
    changed.loc[1, "coal_rate"] += 2.0
    altered = estimator.predict(changed.to_numpy(copy=True)).ravel()
    unaffected = np.arange(len(q)) != 1
    if not np.allclose(altered[unaffected], transformed[unaffected], atol=1e-8, rtol=0):
        raise RuntimeError("RealMLP Iron depends on another test row")
    mlp_iron = np.clip(transformed, 1e-9, None) ** 10.0
    write_iron(output / "v32/realmlp_iron.csv", test_s.sample_id, mlp_iron)
    write_iron(output / "v32/iron_only.csv", test_s.sample_id,
               np.maximum(.85 * base.pred_tap_iron + .15 * mlp_iron, 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=["v26", "v27", "v32", "all"], default="all")
    args = parser.parse_args()
    data = official_tables(args.data_dir)
    for stage, action in [("v26", stage26), ("v27", stage27), ("v32", stage32)]:
        if args.stage in (stage, "all"):
            action(data, args.output_dir)
