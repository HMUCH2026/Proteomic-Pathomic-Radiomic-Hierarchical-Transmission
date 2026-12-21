import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)
from .transmission import SEED, MODELS, bh

COHORTS = ("training", "external1", "external2", "public")
N_PERFORMANCE = 1000
N_REPLICATION = 2000
TREND_MODELS = ("Trans-Null", "Direct-Dom", "Part-Trans", "Comp-Trans")


def percentile_interval(values):
    valid = values[np.isfinite(values)]
    if not len(valid):
        return np.nan, np.nan
    return np.quantile(valid, [0.025, 0.975])


def resample(y, rng):
    return np.concatenate(
        [rng.choice(g, len(g), replace=True) for g in (np.where(y == 0)[0], np.where(y == 1)[0])]
    )


def delong_interval(y, a, b):
    def placement(score):
        u = score[y == 1, None]
        v = score[y == 0][None, :]
        z = (u > v).astype(float) + 0.5 * (u == v)
        return z.mean(1), z.mean(0)

    u, v = placement(a)
    r, s = placement(b)
    if min(len(u), len(v)) < 2:
        raise ValueError("DeLong test needs at least two observations per outcome")
    delta = (u - r).mean()
    variance = np.var(u - r, ddof=1) / len(u) + np.var(v - s, ddof=1) / len(v)
    se = np.sqrt(variance)
    margin = stats.norm.ppf(0.975) * se
    return delta, wald(delta, se), delta - margin, delta + margin


def delong(y, a, b):
    return delong_interval(y, a, b)[:2]


def wald(delta, se):
    if se == 0:
        return float(delta == 0)
    return 2 * stats.norm.sf(abs(delta) / se)


def metrics(y, p, cut, n_primary=len(MODELS)):
    hit = p >= cut
    positive = y[:, None] == 1
    tp = (hit & positive).sum(0)
    tn = (~hit & ~positive).sum(0)
    fp = (hit & ~positive).sum(0)
    fn = (~hit & positive).sum(0)

    def ratio(a, b):
        return np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)

    rank = stats.rankdata(p, axis=0)
    n = y.sum()
    auc = (rank[y == 1].sum(0) - n * (n + 1) / 2) / (n * (len(y) - n))
    delta = p[:, 1:n_primary] - p[:, [0]]

    def contrast(v):
        return v[y == 1].mean(0) - v[y == 0].mean(0)

    changes = np.column_stack(
        [auc[1:n_primary] - auc[0], contrast(np.sign(delta)), contrast(delta)]
    )
    ap = [average_precision_score(y, z) for z in p[:, :n_primary].T]
    values = np.column_stack(
        [
            auc,
            (tp + tn) / len(y),
            ratio(tp, tp + fn),
            ratio(tn, tn + fp),
            ratio(tp, tp + fp),
            ratio(tn, tn + fn),
            ((p - y[:, None]) ** 2).mean(0),
            np.r_[ap, np.full(p.shape[1] - len(ap), np.nan)],
        ]
    )
    return values, changes, np.column_stack([tp, tn, fp, fn])


def table4_results(performance_rows, comparisons):
    """Pair each reported estimate with its own comparison against Comp-Trans."""
    keys = ["cohort", "metric", "model"]
    auc_rows = performance_rows.loc[
        performance_rows.metric.eq("AUC") & performance_rows.model.isin(MODELS)
    ].set_index(keys, verify_integrity=True)
    tests = comparisons.set_index(keys, verify_integrity=True)
    reference = MODELS[0]
    metrics = (("AUC", "delta_AUC"), ("NRI", "continuous_NRI"), ("IDI", "IDI"))
    result = []
    for cohort in performance_rows.cohort.unique():
        ref_auc = auc_rows.loc[(cohort, "AUC", reference), "estimate"]
        for label, metric in metrics:
            for model in MODELS:
                row = dict(cohort=cohort, metric=label, model=model, reference=reference)
                test = None
                if model != reference:
                    test = tests.loc[(cohort, metric, model)]
                    if test.reference != reference or test.direction != "model minus reference":
                        raise ValueError("Unexpected reference or direction in Table 4")
                measured = auc_rows.loc[(cohort, "AUC", model)] if label == "AUC" else test
                if measured is not None:
                    row.update(estimate=measured.estimate, lower=measured.lower, upper=measured.upper)
                if test is not None:
                    if label == "AUC":
                        if not np.isclose(measured.estimate - ref_auc, test.estimate, atol=1e-12, rtol=0):
                            raise ValueError("AUC and paired difference disagree")
                    elif not np.isclose(test.p, wald(test.estimate, test.bootstrap_se),
                                        atol=1e-12, rtol=0):
                        raise ValueError("Wald test and paired bootstrap SE disagree")
                    if not 0 <= test.p <= test.q <= 1:
                        raise ValueError("Invalid raw or adjusted P value")
                    row.update(comparison_metric=metric, comparison_estimate=test.estimate,
                               test=test.test, p_raw=test.p, p_BH=test.q,
                               significant_BH=bool(test.q < 0.05))
                result.append(row)
    return pd.DataFrame(result)


def performance(c, pred, bundles, *, external=False):
    rows, tests, calibration, curves, dca = [], [], [], [], []
    names = list(pred)
    single = external and len(names) == 1 and names[0] in MODELS
    if (not single and names[:len(MODELS)] != list(MODELS)) or not pred.index.equals(c.index):
        raise ValueError("Check patient alignment and the five model columns")
    n_primary = 1 if single else len(MODELS)
    cuts = np.array([bundles[k]["threshold"] for k in names])
    cohorts = sorted(c.cohort.unique()) if external else COHORTS
    for j, cohort in enumerate(cohorts):
        mask = c.cohort.eq(cohort)
        y = c.loc[mask, "pCR"].to_numpy(int)
        p = pred.loc[mask].to_numpy()
        point, change, counts = metrics(y, p, cuts, n_primary)
        offset = COHORTS.index(cohort) if cohort in COHORTS else len(COHORTS) + j
        rng = np.random.default_rng(SEED + offset)
        draws = [
            metrics(y[i], p[i], cuts, n_primary)[:2]
            for i in (resample(y, rng) for _ in range(N_PERFORMANCE))
        ]
        estimates, changes = map(np.asarray, zip(*draws))
        for i, name in enumerate(names):
            base = dict(cohort=cohort, model=name)
            for k, metric in enumerate(["AUC", "ACC", "SEN", "SPE", "PPV", "NPV", "Brier", "AP"]):
                if name not in MODELS and k:
                    continue
                vals = estimates[:, i, k]
                lo, hi = percentile_interval(vals)
                rows.append(
                    dict(
                        **base,
                        metric=metric,
                        estimate=point[i, k],
                        lower=lo,
                        upper=hi,
                        undefined=int((~np.isfinite(vals)).sum()),
                        threshold=cuts[i],
                        **dict(zip(["TP", "TN", "FP", "FN"], counts[i])),
                    )
                )
            z = p[:, i]
            fpr, tpr, _ = roc_curve(y, z)
            curves.extend(dict(**base, curve="ROC", x=a, y=b) for a, b in zip(fpr, tpr))
            if name not in MODELS:
                continue
            prec, rec, _ = precision_recall_curve(y, z)
            curves.extend(dict(**base, curve="PR", x=a, y=b) for a, b in zip(rec, prec))
            bins = pd.qcut(z, 10, duplicates="drop") if np.ptp(z) else np.zeros(len(z))
            for _, part in pd.DataFrame(dict(y=y, p=z, group=bins)).groupby(
                "group", observed=True
            ):
                calibration.append(
                    dict(**base, predicted=part.p.mean(), observed=part.y.mean(), n=len(part))
                )
            for threshold in np.arange(1, 100) / 100:
                odds = threshold / (1 - threshold)
                net = np.mean((z >= threshold) * (y - (1 - y) * odds))
                dca.append(
                    dict(
                        **base,
                        threshold=threshold,
                        net_benefit=net,
                        treat_all=y.mean() - (1 - y.mean()) * odds,
                        treat_none=0,
                    )
                )
            if i:
                delta = z - p[:, 0]
                movements = {}
                for outcome, group in ((1, "pCR"), (0, "non_pCR")):
                    diff = delta[y == outcome]
                    movements[group + "_up"] = int((diff > 0).sum())
                    movements[group + "_down"] = int((diff < 0).sum())
                    movements[group + "_tied"] = int((diff == 0).sum())
                for k, key in enumerate(("delta_AUC", "continuous_NRI", "IDI")):
                    value = change[i - 1, k]
                    dist = changes[:, i - 1, k]
                    if not np.isfinite(value) or not np.isfinite(dist).all():
                        raise ValueError(f"{cohort}, {name}: nonfinite {key} estimate or resample")
                    lo, hi = np.quantile(dist, [0.025, 0.975])
                    se = dist.std(ddof=1)
                    pv = delong(y, z, p[:, 0])[1] if k == 0 else wald(value, se)
                    tests.append(
                        dict(
                            **base,
                            metric=key,
                            reference=MODELS[0],
                            direction="model minus reference",
                            test="paired DeLong" if k == 0 else "two-sided Wald",
                            bootstrap_se=se,
                            resamples=len(dist),
                            estimate=value,
                            lower=lo,
                            upper=hi,
                            p=pv,
                            **(movements if key == "continuous_NRI" else {}),
                        )
                    )
    t = pd.DataFrame(tests)
    result = {
        "performance": pd.DataFrame(rows),
        "calibration": pd.DataFrame(calibration),
        "decision_curves": pd.DataFrame(dca),
        "roc_pr": pd.DataFrame(curves),
    }
    if tests:
        t["q"] = t.groupby(["cohort", "metric"]).p.transform(bh)
        result["comparisons"] = t
        result["table4"] = table4_results(result["performance"], t)
    return result


def cross_association(c, pred):
    rows = []
    for cohort in COHORTS:
        mask = c.cohort.eq(cohort)
        y = c.loc[mask, "pCR"].to_numpy(int)
        for first, second in [(MODELS[0], "Cross-Assoc"), ("Cross-Assoc", MODELS[-1])]:
            a, b = pred.loc[mask, [first, second]].to_numpy().T
            row = dict(
                cohort=cohort,
                first=first,
                second=second,
                auc_first=roc_auc_score(y, a),
                auc_second=roc_auc_score(y, b),
            )
            if cohort != "training":
                delta, p, lo, hi = delong_interval(y, a, b)
                row.update(difference=delta, lower=lo, upper=hi, p=p)
            rows.append(row)
    result = pd.DataFrame(rows)
    ix = result.cohort.ne("training")
    result.loc[ix, "q"] = result.loc[ix].groupby(["first", "second"]).p.transform(bh)
    return result


def replication_comparisons(row, cohort, rates, aucs):
    row[cohort, "all_five_models", "tau_b"] = stats.kendalltau(
        [rates[name] for name in MODELS], [aucs[name] for name in MODELS], variant="b"
    ).statistic
    for key, values in (("replication", rates), ("AUC", aucs)):
        row[cohort, "Comp-Trans minus Data-Driven", key] = (
            values["Comp-Trans"] - values["Data-Driven"]
        )

    scores = np.arange(len(TREND_MODELS), dtype=float)
    scores -= scores.mean()
    ordered = np.array([(rates[name], aucs[name]) for name in TREND_MODELS])
    return (scores @ ordered) / (scores @ scores)


def replication(c, pred, features, sets):
    cols = sorted(set().union(*(sets[k] for k in MODELS)))
    pools = [np.array([cols.index(k) for k in sets[name]]) for name in MODELS]

    def difference(z, y):
        return np.median(z[y == 1], axis=0) - np.median(z[y == 0], axis=0)

    def subset(cohort):
        mask = c.cohort.eq(cohort)
        return (
            features.loc[mask, cols].to_numpy(),
            c.loc[mask, "pCR"].to_numpy(int),
            pred.loc[mask, list(MODELS)].to_numpy(),
        )

    training = difference(*subset("training")[:2])
    groups = {k: subset(k) for k in COHORTS[1:]}
    detail, intervals = [], []
    rng = np.random.default_rng(SEED)
    results = []
    for b in range(N_REPLICATION + 1):
        row = {}
        slopes = []
        for cohort, (x, y, p) in groups.items():
            ix = resample(y, rng) if b else np.arange(len(y))
            z, labels = x[ix], y[ix]
            diff = difference(z, labels)
            pv = stats.mannwhitneyu(
                z[labels == 1], z[labels == 0], axis=0, alternative="two-sided"
            ).pvalue
            rates, aucs = {}, {}
            for j, (name, pool) in enumerate(zip(MODELS, pools)):
                aucs[name] = roc_auc_score(labels, p[ix, j])
                adj = bh(pv[pool])
                ok = (adj < 0.05) & (diff[pool] * training[pool] > 0)
                rates[name] = ok.mean()
                row[cohort, name, "replication"] = rates[name]
                row[cohort, name, "AUC"] = aucs[name]
                if not b:
                    from statsmodels.stats.proportion import proportion_confint
                    lo, hi = proportion_confint(ok.sum(), len(pool), method="wilson")
                    intervals.append(dict(
                        cohort=cohort, model=name, replicated=int(ok.sum()), total=len(pool),
                        rate=ok.mean(), wilson_lower=lo, wilson_upper=hi,
                    ))
                    for i, q, passed in zip(pool, adj, ok):
                        detail.append(
                            dict(
                                cohort=cohort,
                                model=name,
                                feature=cols[i],
                                training_difference=training[i],
                                external_difference=diff[i],
                                p=pv[i],
                                q=q,
                                replicated=passed,
                            )
                        )
            slopes.append(replication_comparisons(row, cohort, rates, aucs))
        row["external", "trend", "replication"], row["external", "trend", "AUC"] = np.mean(
            slopes, axis=0
        )
        results.append(row)
    rows = []
    for key, value in results[0].items():
        v = np.array([r[key] for r in results[1:]])
        lo, hi = percentile_interval(v)
        rows.append((*key, value, lo, hi, np.isfinite(v).sum(), (~np.isfinite(v)).sum()))
    return {
        "replication_rates": pd.DataFrame(intervals),
        "replication_features": pd.DataFrame(detail),
        "replication_summary": pd.DataFrame(
            rows,
            columns=["cohort", "comparison", "metric", "estimate", "lower", "upper", "valid", "undefined"],
        ),
    }
