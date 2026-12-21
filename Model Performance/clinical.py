import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from .evaluation import COHORTS, delong_interval
from .transmission import SEED, MODELS, bh, vif

MARKERS = ["ER", "PR", "HR", "HER2", "Ki67"]
ADJUST = [
    "age",
    "menopause",
    "tumor_diameter_mm",
    "histology",
    "grade",
    "clinical_T",
    "clinical_N",
]
SUBTYPES = ["Luminal A/B", "HER2-positive", "Triple-negative"]
N_BOOT = 10000


def associations(c, pred):
    data = c.join(pred[list(MODELS)])
    binary = MARKERS + [k for k in ADJUST if k not in ("age", "tumor_diameter_mm")]
    for name in binary:
        if not data[name].dropna().isin([0, 1]).all():
            raise ValueError(f"{name} must be coded as 0/1 or missing")
    rows = []
    for cohort in COHORTS:
        d = data.loc[data.cohort == cohort]

        def estimate(names, kind):
            t = d[["pCR", *names]].dropna().astype(float)
            x = sm.add_constant(t[names], has_constant="add")
            if (
                t.pCR.nunique() != 2
                or len(t) <= x.shape[1]
                or np.linalg.matrix_rank(x) < x.shape[1]
            ):
                raise ValueError(f"{cohort}: non-estimable {kind} model with {names}")
            fit = sm.Logit(t.pCR, x).fit(disp=False, maxiter=200)
            if not fit.mle_retvals["converged"] or not np.isfinite(fit.bse).all():
                raise RuntimeError(f"Logistic fit failed for {cohort}, {names}")
            interval = fit.conf_int()
            factors = dict(zip(names, vif(t[names]))) if kind == "multivariable" else {}
            for k in names:
                p = fit.pvalues[k]
                unit = 0.1 if k in MODELS else 1
                lo, hi = np.exp(interval.loc[k].to_numpy() * unit)
                rows.append(
                    dict(
                        cohort=cohort,
                        model=kind,
                        term=k,
                        n=len(t),
                        events=int(t.pCR.sum()),
                        increment=unit,
                        VIF=factors.get(k, np.nan),
                        VIF_flag=factors[k] >= 5 if k in factors else None,
                        OR=np.exp(fit.params[k] * unit),
                        lower=lo,
                        upper=hi,
                        p=p,
                        status="estimated",
                    )
                )
            return fit.pvalues

        def checked_estimate(names, kind):
            try:
                return estimate(names, kind)
            except (
                PerfectSeparationError,
                np.linalg.LinAlgError,
                ValueError,
                RuntimeError,
            ) as exc:
                rows.append(
                    dict(
                        cohort=cohort,
                        model=kind,
                        term=" | ".join(names),
                        status=f"not estimable: {exc}",
                    )
                )
                return None

        receptors = all(d[k].nunique() == 2 for k in ("ER", "PR"))
        selected = []
        failed = []
        for k in [*ADJUST, *MARKERS, *MODELS]:
            if d[k].nunique() < 2:
                if k in MODELS:
                    raise ValueError(f"{cohort}: constant prediction in {k}")
                rows.append(
                    dict(
                        cohort=cohort,
                        model="univariable",
                        term=k,
                        status="unavailable or constant",
                    )
                )
                continue
            if k in ADJUST and d[k].isna().any():
                rows.append(
                    dict(cohort=cohort, model="univariable", term=k, status="incomplete covariate")
                )
                continue
            fit = checked_estimate([k], "univariable")
            if k == "HR" and receptors:
                rows.append(
                    dict(
                        cohort=cohort, model="multivariable", term=k, status="ER and PR available"
                    )
                )
                continue
            if k in ADJUST or k in MODELS or (k == "HR" and cohort == "public"):
                selected.append(k)
            elif fit is None:
                failed.append(k)
            elif fit[k] < 0.10:
                selected.append(k)
        if failed:
            rows.append(
                dict(
                    cohort=cohort,
                    model="multivariable",
                    term=" | ".join(failed),
                    status="not estimated due to failed univariable fits",
                )
            )
        elif selected:
            checked_estimate(selected, "multivariable")
    return pd.DataFrame(rows)


def weighted_auc(y, p, w):
    denominator = w[:, y == 1].sum(1) * w[:, y == 0].sum(1)
    scores = []
    for col in p.T:
        order = col.argsort()
        first = np.r_[0, np.flatnonzero(np.diff(col[order])) + 1]
        weights = w[:, order]
        cases = np.add.reduceat(weights * y[order], first, axis=1)
        others = np.add.reduceat(weights * (1 - y[order]), first, axis=1)
        scores.append((cases * (others.cumsum(1) - others * 0.5)).sum(1) / denominator)
    return np.column_stack(scores)


def incremental_value(c, pred):
    from sklearn.metrics import roc_auc_score

    predictors = ["age", "tumor_diameter_mm", "grade", "HR", "HER2"]
    score = MODELS[0]
    d = c.join(pred[[score]]).dropna(subset=predictors + [score, "pCR"])
    train = d[d.cohort == "training"]
    fits = {}
    for name, cols in [("clinical", predictors), ("combined", predictors + [score])]:
        design = sm.add_constant(train[cols].astype(float), has_constant="add")
        model = sm.Logit(train.pCR, design).fit(disp=False, maxiter=200)
        if not model.mle_retvals["converged"]:
            raise RuntimeError(f"{name} logistic regression failed")
        fits[name] = (model, cols)
    results = []
    for cohort in COHORTS[1:]:
        part = d[d.cohort == cohort]
        auc = {
            k: roc_auc_score(
                part.pCR,
                model.predict(sm.add_constant(part[cols].astype(float), has_constant="add")),
            )
            for k, (model, cols) in fits.items()
        }
        mri = roc_auc_score(part.pCR, part[score])
        results.append(
            dict(
                cohort=cohort,
                n=len(part),
                n_train=len(train),
                events=part.pCR.sum(),
                excluded=int(c.cohort.eq(cohort).sum()) - len(part),
                MRI=mri,
                **auc,
                MRI_minus_clinical=mri - auc["clinical"],
                combined_minus_clinical=auc["combined"] - auc["clinical"],
                combined_minus_MRI=auc["combined"] - mri,
            )
        )
    return pd.DataFrame(results)


def clinical_results(c, pred):
    d = c.loc[c.cohort.isin(COHORTS[1:])]
    if not d.molecular_subtype.isin(SUBTYPES).all():
        raise ValueError("Incomplete or unknown external molecular subtypes")
    y = d.pCR.to_numpy(int)
    p = pred.loc[d.index, list(MODELS)].to_numpy()
    strata = d.groupby(["cohort", "molecular_subtype"]).indices
    if len(strata) != 9 or any(len(np.unique(y[ix])) != 2 for ix in strata.values()):
        raise ValueError("Both outcomes required in each of nine strata")
    tests = []
    for subtype in SUBTYPES:
        ix = np.where(d.molecular_subtype == subtype)[0]
        delta, pv, lo, hi = delong_interval(y[ix], p[ix, 0], p[ix, -1])
        aucs = weighted_auc(y[ix], p[ix], np.ones((1, len(ix))))[0]
        tests.append(
            dict(
                subtype=subtype,
                n=len(ix),
                cases=y[ix].sum(),
                **dict(zip(MODELS, aucs)),
                comp_minus_data=delta,
                lower=lo,
                upper=hi,
                p=pv,
            )
        )
    tests = pd.DataFrame(tests)
    tests["q"] = bh(tests.p)
    rng = np.random.default_rng(SEED)
    cells = d.groupby(["cohort", "molecular_subtype", "pCR"]).indices
    blocks = []
    for start in range(0, N_BOOT + 1, 128):
        w = np.empty((min(128, N_BOOT + 1 - start), len(y)), int)
        for ix in cells.values():
            w[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=len(w))
        if start == 0:
            w[0] = 1
        pooled = weighted_auc(y, p, w)
        adjusted = sum(
            y[ix].sum() / y.sum() * weighted_auc(y[ix], p[ix], w[:, ix]) for ix in strata.values()
        )
        blocks.append(np.column_stack([pooled, adjusted, adjusted[:, :-1] - adjusted[:, [-1]]]))
    vals = np.vstack(blocks)
    table = pd.DataFrame(
        [(k, m) for k in ["pooled", "adjusted"] for m in MODELS]
        + [("adjusted minus Data-Driven", m) for m in MODELS[:-1]],
        columns=["estimand", "model"],
    )
    table["estimate"] = vals[0]
    table["lower"], table["upper"] = np.quantile(vals[1:], [0.025, 0.975], axis=0)
    return {
        "S5": associations(c, pred),
        "S6": tests,
        "S7": table,
        "clinical_increment": incremental_value(c, pred),
    }
