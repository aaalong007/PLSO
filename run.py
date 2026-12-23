"""PLSO modeling entry point. Use --demo for an offline synthetic exercise."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

import clients
import controls
import optimizer
import policy
import rtm
import selection_v14 as s
import v4_core as core

ROOT = Path(__file__).resolve().parent
BANDS = [f"B{i}" for i in range(1, 8)]
WATER = "RTM_CanopyWater_g_m2"
EXCLUDED = {"x", "y", "zong", "heng", "N", "E", "FID", "Shape", "样地号"}
GROUPS = ("Baseline", "A1", "A2", "A3", "B", "C")


def synthetic(out):
    lut = json.loads((ROOT / "config/demo_lut.json").read_text())
    np.savez(out / "synthetic.npz", **lut)
    rng = np.random.default_rng(2021)
    bands = np.array(lut["bands"])[rng.integers(0, len(lut["bands"]), 210)]
    frame = pd.DataFrame(np.clip(bands + rng.normal(0, .008, bands.shape), 0, 1), columns=BANDS)
    frame["NDVI"] = (frame.B5 - frame.B4) / (frame.B5 + frame.B4 + 1e-8)
    frame["AGB"] = (55 + 40*frame.NDVI + 75*frame.B5 + rng.normal(0, 12, len(frame))).clip(lower=1)
    return frame


def dataset(a):
    df = synthetic(a.out) if a.demo else pd.read_csv(a.data, encoding="utf-8-sig")
    if "plot_id" in df:
        ids = df.pop("plot_id")
        if ids.isna().any() or not ids.is_unique:
            raise ValueError("One unique plot_id per row is required")
    aliases = {f"b{i}_BAND": f"B{i}" for i in range(1, 8)}
    df.rename(columns=aliases, inplace=True)
    if not df.columns.is_unique:
        raise ValueError("Duplicate band names or aliases")
    if WATER in df or "AGB" not in df or len(df.columns) < 2:
        raise ValueError("Supply AGB and raw numeric predictors only")
    df = df.astype(float)
    if not np.isfinite(df.to_numpy()).all() or len(df) < 30 or df.AGB.nunique() < 3:
        raise ValueError("Need finite data, at least 30 rows and variable AGB")
    names = [c for c in df.columns if c != "AGB"]
    if set(a.groups) & {"A1", "B", "C"}:
        obs = df[BANDS].to_numpy()
        if (obs < 0).any() or (obs > 1).any():
            raise ValueError("Supply OLI B1 to B7 as unscaled unit reflectance in [0,1]")
        df[WATER] = rtm.invert(obs, a.out/"synthetic.npz" if a.demo else a.lut)
    return df, names


def feature_lists(path, names, required):
    """Read ordered feature names for the development fit and each training fold."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("internal", []), list):
        raise ValueError("Expected outer and an optional internal list")
    result = {}

    def add(key, cols):
        if (not isinstance(cols, list) or not cols
                or not all(isinstance(c, str) and c in names for c in cols)
                or len(set(cols)) != len(cols)):
            raise ValueError(f"Expected unique raw predictor names for {key}")
        if key in result:
            raise ValueError(f"Duplicate feature list for {key}")
        result[key] = cols + [WATER]

    add((-1, -1), doc.get("outer"))
    for item in doc.get("internal", []):
        if not isinstance(item, dict):
            raise ValueError("Each internal entry must name a repeat and fold")
        r, f = item.get("repeat"), item.get("fold")
        if type(r) is not int or type(f) is not int or not (0 <= r < 3 and 0 <= f < 10):
            raise ValueError("Use zero-based repeat 0..2 and fold 0..9")
        add((r, f), item.get("features"))
    missing = set(required) - result.keys()
    if missing:
        raise ValueError(f"Missing training-fold feature lists: {sorted(missing)}")
    return result


def make_fold(df, names, tr, va, enhanced, a, repeat=-1, fold=-1):
    y = df.AGB.to_numpy()[tr]
    cols = names
    if enhanced:
        # The synthetic example uses fixed bands solely to exercise the pipeline.
        cols = BANDS + [WATER] if a.demo else a.features[repeat, fold]
    values = df[cols].to_numpy()
    scaler = StandardScaler().fit(values[tr])
    X = scaler.transform(values[tr])
    group = [j for j, name in enumerate(cols) if name not in EXCLUDED]
    ctx = s.Context(X, y, tr, group, 8, .25, .5)
    return NS(train_rows=tr, valid_rows=va, X_train=X, y_train=y,
              X_valid=scaler.transform(values[va]) if len(va) else None,
              y_valid=df.AGB.to_numpy()[va], scaler=scaler, context=ctx, features=cols,
              repeat=repeat, fold=fold)


def splits(dev, count):
    for r in range(3):
        cv = KFold(count, shuffle=True, random_state=42+r)
        for i, (tr, va) in enumerate(cv.split(dev)):
            yield dev[tr], dev[va], r, i


def fit_model(name, params, f, mask, a):
    model = core.make_regressor(name, a.n_jobs, a.devices, changes=params)
    model.fit(f.X_train[mask], f.y_train[mask])
    core.verify_fitted_device(model, name, a.devices)
    return model


def tune(name, folds, rule, a, folder):
    space = copy.deepcopy(optimizer.SPACES[name])
    if a.demo:
        space["n_estimators"].update(min=3, max=8)
    masks = [np.arange(len(f.train_rows)) if rule is None else f.context.execute(rule) for f in folds]
    trace = []

    def objective(vector):
        params = optimizer.decode(vector, space)
        scores = []
        for f, mask in zip(folds, masks, strict=True):
            pred = fit_model(name, params, f, mask, a).predict(f.X_valid)
            scores.append(float(r2_score(f.y_valid, pred)))
        value = float(np.mean(scores))
        trace.append(dict(params=params, cv_R2=value))
        if len(trace) % 10 == 0:
            print(name, "evaluations", len(trace), "best", max(t["cv_R2"] for t in trace), flush=True)
        return value

    algo = optimizer.LogIntLSHADE(len(space), max_evals=8 if a.demo else 1530,
                                  population_size=6 if a.demo else None, space=space, seed=42)
    vector, score = algo.optimize(objective)
    params = optimizer.decode(vector, space)
    s.write_json(folder/(name+".json"), dict(params=params, cv_R2=score, trace=trace))
    return params


def matched(folds, outer, choice, a):
    cols = [i for i, n in enumerate(outer.features) if n not in EXCLUDED]
    engines = []
    for block in (folds[:2*a.k], folds[2*a.k:]):
        eng = controls.Matched(block, outer.train_rows, a, a.devices)
        eng.cols, eng.memo = cols, {}
        eng.targets = [len(f.context.execute(choice["policy"])) for f in block]
        engines.append(eng)

    def evaluate(eng, specs):
        ref = eng.evaluate(None)
        return [dict(spec=spec, score=s.assess(eng.evaluate(spec), ref, a.stability_weight))
                for spec in specs]

    # Match every non-reference search evaluation, including warm starts and probes.
    pool = controls.candidates(engines[0], 41+a.run_id, a.candidate_budget+5+24, a.coarse_budget)
    history = evaluate(engines[0], pool)
    top = controls.shortlist(history, s.frontier)[:len(choice["confirmation_candidates"])]
    finalists = evaluate(engines[1], top)
    best = max(finalists, key=lambda h: tuple(h["score"]["rank"]))["spec"]
    s.write_json(a.out/"controls.json", dict(search=history, confirmation=finalists, winner=best))
    direct = {f"random_{i}": dict(method="random", seed=i) for i in range(42, 47)}
    direct.update(distance=dict(method="distance"), random_search=best)
    return {key: controls.subset(outer, spec, choice["selected_count"], cols)
            for key, spec in direct.items()}


def develop(df, names, dev, enhanced, a, client):
    groups = [g for g in a.groups if (g in ("A1", "B", "C")) == enhanced]
    if not groups:
        return []
    outer = make_fold(df, names, dev, np.array([], dtype=int), enhanced, a)
    folds = []
    if set(groups) - {"Baseline", "A1"}:
        for tr, va, r, i in splits(dev, a.k):
            folds.append(make_fold(df, names, tr, va, enhanced, a, r, i))
    branch = "enhanced" if enhanced else "raw"
    s.write_json(a.out/branch/"features.json", dict(outer=outer.features,
                 internal=[dict(repeat=f.repeat, fold=f.fold, features=f.features) for f in folds]))
    masks = {g: np.arange(len(dev)) for g in groups}
    rule = None
    if set(groups) & {"A2", "B", "C"}:
        study = policy.Engine(folds[:2*a.k], dev, a, a.devices)
        confirm = policy.Engine(folds[2*a.k:], dev, a, a.devices)
        choice = policy.select(dev, outer.context, a, client, a.out/branch,
                               dict(region=a.region, demo=a.demo, run_id=a.run_id), study, confirm)
        rule = choice["policy"]
        selected = outer.context.execute(rule)
        for g in set(groups) & {"A2", "B", "C"}:
            masks[g] = selected
        if a.controls and not enhanced:
            masks.update(matched(folds, outer, choice, a))
    models = []
    for group, mask in masks.items():
        s.write_json(a.out/group/"training.json", dict(rows=dev[mask].tolist(), features=outer.features))
        for name in s.MODELS:
            params = {}
            if group in ("A3", "C"):
                params = tune(name, folds, rule if group == "C" else None, a, a.out/group)
            model = fit_model(name, params, outer, mask, a)
            models.append((group, name, model, outer, len(mask)))
    return models


def evaluate(df, test, models, a):
    observed = df.AGB.to_numpy()[test]
    results = []
    predictions = pd.DataFrame(dict(row=test, AGB=observed))
    for group, name, model, f, n in models:
        X = f.scaler.transform(df[f.features].to_numpy()[test])
        pred = np.asarray(model.predict(X))
        predictions[group+"_"+name] = pred
        err = pred-observed
        rmse = np.sqrt(np.mean(err**2))
        results.append(dict(mode="synthetic_offline" if a.demo else "user_data", region=a.region,
                            run_id=a.run_id, group=group, model=name, n_train=n, n_test=len(test),
                            predictors=len(f.features), R2=r2_score(observed, pred), RMSE=rmse,
                            MAE=np.abs(err).mean(), rRMSE_pct=100*rmse/observed.mean() if observed.mean() else None))
    metrics = pd.DataFrame(results)
    metrics.to_csv(a.out/"metrics.csv", index=False)
    predictions.to_csv(a.out/"predictions.csv", index=False)
    if a.controls:
        metrics[metrics.group.str.fullmatch("random_[0-9]+")].groupby("model")[
            ["R2", "RMSE", "MAE", "rRMSE_pct"]].mean().to_csv(a.out/"random_mean.csv")
    print("Synthetic offline example" if a.demo else "Holdout evaluation", a.out/"metrics.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--data", type=Path)
    parser.add_argument("--lut", type=Path)
    parser.add_argument("--feature-lists", type=Path,
                        help="JSON with externally selected raw columns per training split")
    parser.add_argument("--region", choices=["Hubei", "Hunan"], default="Hubei")
    parser.add_argument("--groups", nargs="+", choices=GROUPS)
    parser.add_argument("--controls", action="store_true", help="Also run A2 and matched controls")
    parser.add_argument("--run-id", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--jobs", dest="n_jobs", type=int, default=1)
    parser.add_argument("--cpu", action="store_true", help="Override Hunan XGBoost CUDA")
    parser.add_argument("--live", action="store_true", help="Send aggregate selection feedback to provider")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    a.groups = list(dict.fromkeys(a.groups or (GROUPS if a.demo else ["Baseline"])))
    if a.controls and "A2" not in a.groups:
        a.groups.append("A2")
    needs_selection = bool(set(a.groups) & {"A2", "B", "C"})
    if a.live != (not a.demo and needs_selection):
        parser.error("--live is required only for non-demo A2, B, C or --controls")
    enhanced_groups = set(a.groups) & {"A1", "B", "C"}
    if not a.demo and enhanced_groups and not (a.lut and a.feature_lists):
        parser.error("A1, B and C require --lut and --feature-lists for real data")
    if a.feature_lists and (a.demo or not enhanced_groups):
        parser.error("--feature-lists is for non-demo A1, B and C only")
    a.out = a.out.resolve()
    if a.demo:
        print("Synthetic demo with a deterministic menu stub. No LLM calls or scientific results.", flush=True)
    if a.n_jobs < 1 or (a.out.is_relative_to(ROOT) and not a.out.is_relative_to(ROOT/"local")):
        parser.error("Use positive --jobs and an output inside local/ or outside this repository")
    client = clients.Live() if a.live else clients.Offline(a.out if a.demo else None)
    a.out.mkdir(parents=True, exist_ok=False)
    a.k, a.seed = (2 if a.demo else 10), 42
    a.candidate_budget, a.coarse_budget = (20, 8) if a.demo else (40, 16)
    a.menu_size, a.batch_size, a.confirm_top = 48, 4, 5
    a.stability_weight, a.repair_attempts = .25, 2
    a.devices = dict(params=core.settings(a.region), demo=a.demo, LightGBM="cpu",
                     XGBoost="cuda" if a.region == "Hunan" and not (a.cpu or a.demo) else "cpu")
    df, names = dataset(a)
    dev, test = train_test_split(np.arange(len(df)), test_size=.2, random_state=a.seed)
    if a.feature_lists:
        required = [(r, i) for _, _, r, i in splits(dev, a.k)] if enhanced_groups & {"B", "C"} else []
        a.features = feature_lists(a.feature_lists, names, required)
    s.write_json(a.out/"split.json", dict(development=dev.tolist(), holdout=test.tolist(),
                 groups=a.groups, demo=a.demo, live=a.live, xgb=a.devices["XGBoost"], seed=a.seed))
    models = []
    for enhanced in (False, True):
        models.extend(develop(df, names, dev, enhanced, a, client))
    evaluate(df, test, models, a)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names, but LGBMRegressor")
    main()
