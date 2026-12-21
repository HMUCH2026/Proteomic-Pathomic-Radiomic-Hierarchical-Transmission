import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import ParameterGrid, RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.utils.class_weight import compute_class_weight
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from .transmission import SEED, TYPES, MODELS, bh, vif

FOLDS, REPEATS = 5, 10
PENALTIES = np.logspace(-4, 2, 25)

TREE_COUNTS = (*range(20, 101, 20), *range(200, 601, 100))
GRID = dict(
    n_estimators=TREE_COUNTS,
    max_depth=[None, 1, 2, 3, 4, 5, 10],
    max_features=["sqrt", 0.5, 8],
    min_samples_leaf=[1, 2, 3, 5, 10, 12],
)
COUNT_RF = dict(n_estimators=300, max_depth=None, max_features="sqrt", min_samples_leaf=2)
SENSITIVITY = {
    "SVM": (
        SVC,
        dict(C=[0.1, 1.0, 10.0], gamma=["scale", 0.01, 0.1]),
        dict(probability=True, random_state=SEED),
    ),
    "LR": (
        LogisticRegression,
        dict(C=[0.01, 0.1, 1.0, 10.0]),
        dict(max_iter=10000, random_state=SEED),
    ),
    "KNN": (
        KNeighborsClassifier,
        dict(n_neighbors=[3, 5, 9, 15], weights=["uniform", "distance"]),
        {},
    ),
    "DT": (
        DecisionTreeClassifier,
        dict(max_depth=[3, 5, None], min_samples_leaf=[1, 3, 5]),
        dict(random_state=SEED),
    ),
}


RELEASE_NAMES = dict(zip(MODELS, (
    "Comp-Trans", "Par-Trans", "Direct-Trans", "Trans-Null", "Data-driven"
)))


def study_settings():
    root = Path(__file__).resolve().parents[1]
    params, cuts = [
        json.loads((root / file).read_text(encoding="utf-8-sig"))
        for file in ("rf_parameters.json", "thresholds.json")
    ]
    settings = {}
    for name, key in RELEASE_NAMES.items():
        full = params[key]
        check_grid(name, {field: full[field] for field in GRID}, GRID)
        if not 0 <= cuts[key] <= 1 or full["random_state"] != SEED:
            raise ValueError(f"Invalid threshold or seed for {name}")
        settings[name] = (full, cuts[key])
    return settings


def check_grid(name, parameters, grid):
    if set(parameters) != set(grid) or any(parameters[k] not in grid[k] for k in grid):
        raise ValueError(f"{name}: parameters outside the search grid: {parameters}")


def forest(**kwargs):
    return RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=1, **kwargs)


def screen_pool(x, y):
    p = mannwhitneyu(
        x.loc[y == 1].to_numpy(), x.loc[y == 0].to_numpy(), axis=0, alternative="two-sided"
    ).pvalue
    t = pd.DataFrame({"p": p, "q": bh(p)}, index=x.columns)
    keep = list(t.index[t.q < 0.05])
    counts = [len(t), len(keep)]
    while len(keep) > 1:
        scores = vif(x[keep])
        if scores.max() < 5:
            break
        worst = max(range(len(keep)), key=lambda i: (scores[i], t.at[keep[i], "p"], keep[i]))
        keep.pop(worst)
    counts.append(len(keep))
    while len(keep) > 1:
        pairs = np.argwhere(np.triu(x[keep].corr().abs().to_numpy() > 0.80, 1))
        if not len(pairs):
            break
        keep.remove(max((keep[i] for i in pairs[0]), key=lambda k: (t.at[k, "p"], k)))
    return keep, counts + [len(keep)]


def lasso(x, y, splits):
    def fit(z, target, penalty):
        return LogisticRegression(
            C=penalty, penalty="l1", solver="liblinear", max_iter=20000, random_state=SEED
        ).fit(z, target)

    z = x.to_numpy()
    labels = y.to_numpy()
    losses = np.empty((len(PENALTIES), len(splits)))
    for j, (a, b) in enumerate(splits):
        scale = StandardScaler().fit(z[a])
        train, valid = scale.transform(z[a]), scale.transform(z[b])
        for i, penalty in enumerate(PENALTIES):
            model = fit(train, labels[a], penalty)
            losses[i, j] = log_loss(labels[b], model.predict_proba(valid)[:, 1], labels=[0, 1])
    averages = losses.reshape(len(PENALTIES), REPEATS, FOLDS).mean(2)
    mean = averages.mean(1)
    best = mean.argmin()
    bound = mean[best] + averages[best].std(ddof=1) / np.sqrt(REPEATS)
    c = PENALTIES[np.flatnonzero(mean <= bound)[0]]
    coef = fit(StandardScaler().fit_transform(z), labels, c).coef_[0]
    ranking = pd.Series(coef, index=x.columns)
    return (
        ranking[ranking != 0].sort_index().sort_values(key=abs, ascending=False, kind="stable"),
        c,
    )


def select(features, clinical, types):
    from boruta import BorutaPy

    train = clinical.cohort.eq("training")
    tune = clinical.cohort.eq("tuning")
    x, y = features.loc[train], clinical.loc[train, "pCR"]
    splits = list(
        RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED).split(x, y)
    )
    support = (
        BorutaPy(forest(), n_estimators="auto", max_iter=100, alpha=0.05, random_state=SEED)
        .fit(x.to_numpy(float), y.to_numpy(int))
        .support_
    )
    pools = {k: list(types.index[types.type == k]) for k in TYPES}
    pools[MODELS[-1]] = list(x.columns[support])
    pools["Cross-Assoc"] = sorted(types.index)
    rankings = {}
    records = []
    for name, cols in pools.items():
        if not cols:
            raise ValueError(f"No candidates in {name}")
        keep, counts = screen_pool(x[cols], y)
        if not keep:
            raise ValueError(f"No retained features after screening in {name}")
        r, c = lasso(x[keep], y, splits)
        if r.empty:
            raise ValueError(f"No nonzero coefficients in {name}")
        rankings[name] = r
        records.append([name, *counts, len(r), c])
    scores = []
    data = rankings[MODELS[-1]]
    check_grid("Feature-count forest", COUNT_RF, GRID)
    for k in range(1, len(data) + 1):
        cols = list(data.index[:k])
        rf = forest(**COUNT_RF).fit(x[cols], y)
        scores.append(
            roc_auc_score(
                clinical.loc[tune, "pCR"], rf.predict_proba(features.loc[tune, cols])[:, 1]
            )
        )
    size = int(np.argmax(scores)) + 1
    if any(len(r) < size for r in rankings.values()):
        raise ValueError(f"At least one ranking has fewer than {size} features")
    sets = {name: list(r.index[:size]) for name, r in rankings.items()}
    counts = pd.DataFrame(
        records, columns=["model", "candidates", "BH", "VIF", "correlation", "nonzero", "C"]
    )
    counts["selected"] = size
    ranks = pd.DataFrame(
        [
            (k, i, f, v)
            for k, r in rankings.items()
            for i, (f, v) in enumerate(r.iloc[:size].items(), 1)
        ],
        columns=["model", "rank", "feature", "coefficient"],
    )
    composition = (
        pd.DataFrame(
            {
                "candidate": types.type.value_counts(),
                "selected": types.loc[sets["Cross-Assoc"], "type"].value_counts(),
            }
        )
        .reindex(TYPES)
        .fillna(0)
        .astype(int)
    )
    composition.index.name = "type"
    composition["candidate_fraction"] = composition.candidate / composition.candidate.sum()
    composition["selected_fraction"] = composition.selected / composition.selected.sum()
    return sets, {
        "selection_counts": counts,
        "feature_count_tuning": pd.DataFrame({"n_features": range(1, len(scores)+1), "tuning_auc": scores}),
        "lasso_folds": pd.DataFrame([
            (j // FOLDS + 1, j % FOLDS + 1, x.index[i])
            for j, (_, valid) in enumerate(splits) for i in valid
        ], columns=["repeat", "validation_fold", "case_id"]),
        "selected_features": ranks,
        "cross_assoc_composition": composition.reset_index(),
    }


def forest_scores(a, y, b, labels):
    axes = {k: v for k, v in GRID.items() if k != "n_estimators"}
    classes = np.unique(y)
    weights = dict(zip(classes, compute_class_weight("balanced", classes=classes, y=y)))
    for params in ParameterGrid(axes):
        rf = forest(**params, warm_start=True).set_params(class_weight=weights)
        for count in sorted(GRID["n_estimators"]):
            rf.set_params(n_estimators=count)
            rf.fit(a, y)
            score = roc_auc_score(labels, rf.predict_proba(b)[:, 1])
            yield dict(params, n_estimators=count), score


def fit_models(features, clinical, sets):
    train = clinical.cohort.eq("training")
    tune = clinical.cohort.eq("tuning")
    y = clinical.pCR
    locked = study_settings()
    bundles = {}
    predictions = pd.DataFrame(index=clinical.index)
    settings, searches = [], []
    for name in (*MODELS, *SENSITIVITY, "Cross-Assoc"):
        cols = sets[TYPES[0]] if name in SENSITIVITY else sets[name]
        a, b = features.loc[train, cols], features.loc[tune, cols]
        if name in SENSITIVITY:
            cls, grid, kwargs = SENSITIVITY[name]

            def candidates():
                for params in ParameterGrid(grid):
                    estimator = make_pipeline(StandardScaler(), cls(**kwargs, **params))
                    estimator.fit(a, y[train])
                    yield params, roc_auc_score(y[tune], estimator.predict_proba(b)[:, 1])

            trials = list(candidates())
        else:
            trials = list(forest_scores(a, y[train], b, y[tune]))
        optimum, best = max(trials, key=lambda item: item[1])
        if name in locked:
            hyper, cutoff = locked[name]
            chosen = RandomForestClassifier(**hyper)
        elif name in SENSITIVITY:
            hyper = optimum
            chosen = make_pipeline(StandardScaler(), cls(**kwargs, **hyper))
        else:
            hyper = optimum
            chosen = forest(**hyper)
        chosen.fit(a, y[train])
        prob = chosen.predict_proba(features[cols])[:, list(chosen.classes_).index(1)]
        predictions[name] = prob
        score = roc_auc_score(y[tune], prob[tune])
        for params, value in trials:
            applied = all(hyper[k] == v for k, v in params.items())
            if applied and not np.isclose(value, score, atol=1e-12, rtol=0):
                raise RuntimeError(f"{name}: inconsistent held-out predictions")
            searches.append(dict(model=name, tuning_auc=value, applied=applied, **params))
        fpr, tpr, thresholds = roc_curve(y[train], prob[train], drop_intermediate=False)
        valid = (thresholds >= 0) & (thresholds <= 1)
        j = (tpr - fpr)[valid]
        youden = float(thresholds[valid][np.argmax(j)])
        if name not in locked:
            cutoff = youden
        hit = prob[train] >= cutoff
        truth = y[train].to_numpy()
        applied_j = hit[truth == 1].mean() - hit[truth == 0].mean()
        bundles[name] = dict(model=chosen, features=cols, threshold=cutoff, parameters=hyper)
        settings.append(dict(
            model=name, tuning_auc=score, grid_best_auc=best,
            matches_grid_best=np.isclose(score, best, atol=1e-12, rtol=0),
            threshold=cutoff, training_youden_cutoff=youden,
            maximizes_training_J=np.isclose(applied_j, j.max(), atol=1e-12, rtol=0),
            settings_source="released" if name in locked else "tuning",
            **hyper,
        ))
    return bundles, predictions, pd.DataFrame(settings), pd.DataFrame(searches)
