import numpy as np
import pandas as pd
from scipy import stats
from threadpoolctl import threadpool_limits

SEED = 20260816
ALPHA = 0.05
N_INNER = 2000
N_KAPPA = 100_000
COVARS = ["age", "ER", "PR", "HER2", "Ki67"]
TYPES = ("Comp-Trans", "Part-Trans", "Direct-Dom", "Trans-Null")
MODELS = (*TYPES, "Data-Driven")


def type_order():
    return pd.CategoricalDtype(TYPES, ordered=True)


def bh(values):
    p = np.asarray(values, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-values for BH correction")
    return stats.false_discovery_control(p.ravel(), method="bh").reshape(p.shape)


def design(*blocks):
    x = np.column_stack([np.ones(len(blocks[0])), *blocks]).astype(float)
    if not np.isfinite(x).all() or len(x) <= x.shape[1] or np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("Non-estimable regression design")
    return x


def vif(a):
    a = np.asarray(a, float)
    out = []
    for j, target in enumerate(a.T):
        other = np.column_stack([np.ones(len(a)), np.delete(a, j, axis=1)])
        res = target - other @ np.linalg.lstsq(other, target, rcond=None)[0]
        tss = ((target - target.mean()) ** 2).sum()
        ratio = res @ res / tss if tss else 0
        out.append(1 / ratio if ratio > 1e-12 else np.inf)
    return np.array(out)


def screen(predictors, adjustment, responses):
    d = design(adjustment, predictors)
    y = responses.to_numpy(float)
    n = len(predictors.columns)
    df = len(y) - d.shape[1]
    q, r = np.linalg.qr(d)
    beta = np.linalg.solve(r, q.T @ y)
    sigma = np.sqrt(((y - d @ beta) ** 2).sum(0) / df)
    se = np.linalg.norm(np.linalg.inv(r), axis=1)[:, None] * sigma
    if (se <= 0).any():
        raise ValueError("Degenerate response in association screen")
    p = 2 * stats.t.sf(np.abs(beta[-n:] / se[-n:]), df)
    margin = stats.t.ppf(0.975, df) * se[-n:]
    return pd.DataFrame(
        dict(
            predictor=np.repeat(predictors.columns, y.shape[1]),
            outcome=np.tile(responses.columns, n),
            beta=beta[-n:].ravel(),
            lower=(beta[-n:] - margin).ravel(),
            upper=(beta[-n:] + margin).ravel(),
            p=p.ravel(),
            q=bh(p).ravel(),
        )
    )


def classify(overall, lower, direct):
    ok = np.asarray(overall) < ALPHA
    tr = np.asarray(lower) > 0
    dr = np.asarray(direct) < ALPHA
    return np.select([ok & tr & ~dr, ok & tr & dr, ok & ~tr & dr], TYPES[:3], default=TYPES[-1])


def components(x, m, c, y, seed=SEED, n_boot=N_INNER):
    if not all(z.index.equals(y.index) for z in (x, m, c)):
        raise ValueError("Regression matrices must have identical case IDs in the same order")
    designs = [design(c), design(c, x), design(c, m), design(c, x, m)]
    target = y.to_numpy(float)

    def rss(d, z):
        residual = z - d @ np.linalg.lstsq(d, z, rcond=None)[0]
        return np.einsum("ij,ij->j", residual, residual)

    def tss(z):
        s = ((z - z.mean(0)) ** 2).sum(0)
        if np.any(s <= 0) or not np.isfinite(s).all():
            raise ValueError("Undefined R² for a constant or missing feature")
        return s

    errors = [rss(d, target) for d in designs]
    total_ss = tss(target)
    if np.any(errors[-1] <= np.finfo(float).eps * total_ss):
        raise ValueError("Residual variance is too small for a partial F test")
    result = pd.DataFrame(index=y.columns)
    result.index.name = "feature"
    result["n"] = len(y)
    for label, err in zip(("clinical", "clinical_x", "clinical_m", "full"), errors):
        result[label + "_r2"] = 1 - err / total_ss
    for i, key in [(0, "overall"), (2, "direct")]:
        num = designs[i + 1].shape[1] - designs[i].shape[1]
        den = len(y) - designs[i + 1].shape[1]
        delta = np.maximum(errors[i] - errors[i + 1], 0)
        result[key] = delta / total_ss
        f = (delta / num) / (errors[i + 1] / den)
        result["F_" + key] = f
        result["df1_" + key] = num
        result["df2_" + key] = den
        result["p_" + key] = stats.f.sf(f, num, den)
        result["q_" + key] = bh(result["p_" + key])
    result["transmitted"] = result.overall - result.direct
    result["transmission_score"] = result.transmitted / result.overall.where(result.overall > 0)
    expected = result.direct * result.df2_direct / (result.df1_direct * (1 - result.full_r2))
    if not np.allclose(expected, result.F_direct, rtol=1e-7, atol=1e-10):
        raise ArithmeticError("Partial F statistic disagrees with the incremental R-squared")
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, target.shape[1]))
    direct_draws = np.empty_like(draws)
    for b in range(n_boot):
        ix = rng.integers(len(y), size=len(y))
        z = target[ix]
        a, e, f, g = [rss(d[ix], z) for d in designs]
        total = tss(z)
        direct_draws[b] = np.maximum(f - g, 0) / total
        draws[b] = np.maximum(a - e, 0) / total - direct_draws[b]
    result["lower"], result["upper"] = np.quantile(draws, [0.025, 0.975], axis=0)
    result["direct_lower"], result["direct_upper"] = np.quantile(
        direct_draws, [0.025, 0.975], axis=0
    )
    result["type"] = classify(result.q_overall, result.lower, result.q_direct)
    return result


def cellularity(x, m, c):
    if "M2" in m and "composition_SC" not in m:
        m = m.rename(columns={"M2": "composition_SC"})
    if "composition_TC" not in m or "composition_SC" not in m:
        return pd.DataFrame(
            [dict(status="Requires composition_TC and composition_SC in pathomics")]
        )
    z = m.drop(columns="composition_TC")
    adjustment = pd.concat([c[COVARS], m[["composition_TC"]]], axis=1)
    adjusted = screen(x, adjustment, z)
    stroma = adjusted.loc[adjusted.outcome == "composition_SC"].copy()
    stroma["bh_tests"] = len(adjusted)
    return stroma


def pipeline(x, m, c, y, seed=SEED, n_boot=N_INNER):
    if not all(z.index.equals(y.index) for z in (x, m, c)):
        raise ValueError("Misaligned patient rows in hierarchical analysis")
    run = {"pathways": list(x), "phenotypes": [], "status": "no pathway"}
    if not len(x.columns):
        return run
    c = c[COVARS]
    xm = screen(x, c, m)
    keep = sorted(xm.loc[xm.q < ALPHA, "outcome"].unique())
    while keep:
        v = vif(np.column_stack([c, x, m[keep]]))
        if v.max() < 5:
            break
        keep.pop(int(v[-len(keep) :].argmax()))
    run.update(phenotypes=keep, status="no pathomic feature")
    if not keep:
        return run
    my = screen(m[keep], c, y)
    radiomic = sorted(my.loc[my.q < ALPHA, "outcome"].unique())
    if not radiomic:
        run["status"] = "no radiomic feature"
        return run
    table = components(x, m[keep], c, y[radiomic], seed, n_boot)
    a = xm.loc[xm.q < ALPHA].rename(columns={"predictor": "pathway", "outcome": "pathomic"})
    b = my.loc[my.q < ALPHA].rename(columns={"predictor": "pathomic", "outcome": "feature"})
    chains = a.merge(b, on="pathomic", suffixes=("_xm", "_my"))
    chains["strength"] = chains.beta_xm * chains.beta_my
    chains["magnitude"] = chains.strength.abs()
    chains = chains.sort_values(
        ["feature", "magnitude", "pathway", "pathomic"], ascending=[True, False, True, True]
    )
    chains["dominant"] = ~chains.feature.duplicated()
    run.update(status="ok", types=table, chains=chains, xm=xm, my=my)
    return run


@threadpool_limits.wrap(limits=1)
def stability(original, draws, patients, m, c, y, iterations, tests):
    from collections import Counter

    path, phen, types, status = [Counter() for _ in range(4)]
    reselected, enrichment = Counter(), Counter()
    directions = np.sign(tests.set_index("pathway").loc[original["pathways"], "NES"])
    labels = c.loc[patients, "pCR"]
    count = 0
    for count, (ids, outcomes, x, enriched) in enumerate(draws, 1):
        enrichment.update(k for k, sign in directions.items() if enriched.get(k) == sign)
        if (
            len(ids) != len(patients)
            or not ids.isin(patients).all()
            or not np.array_equal(labels.loc[ids], outcomes)
            or not np.array_equal(np.sort(labels), np.sort(outcomes))
        ):
            raise ValueError(f"Invalid stratified draw {count}")
        md, cd, yd = [a.loc[ids].reset_index(drop=True) for a in (m, c, y)]
        run = pipeline(x.reset_index(drop=True), md, cd, yd, SEED + count)
        path.update(run["pathways"])
        phen.update(run["phenotypes"])
        status[run["status"]] += 1
        if run["status"] == "ok":
            assignments = run["types"].type.to_dict()
            types.update(assignments.items())
            reselected.update(assignments.keys())
    if count != iterations or count < 1:
        raise ValueError("Incomplete pathway resampling")
    tab = original["types"][["type"]].copy()
    tab["same_type"] = [types[f, t] / count for f, t in tab.type.items()]
    tab["different_type"] = [(reselected[f] - types[f, t]) / count for f, t in tab.type.items()]
    tab["not_reselected"] = [(count - reselected[f]) / count for f in tab.index]
    rates = ["same_type", "different_type", "not_reselected"]
    means = tab.groupby("type")[rates].mean()
    means["features"] = tab.groupby("type").size()
    variables = [
        (k, v, enrichment[v] / count if k == "pathways" else np.nan, ctr[v] / count)
        for k, ctr in [("pathways", path), ("phenotypes", phen)]
        for v in original[k]
    ]
    return {
        "S8A": tab.reset_index(),
        "S8A_means": means.reset_index(),
        "S8B": pd.DataFrame(
            variables, columns=["layer", "name", "same_direction_GSEA", "reselection"]
        ),
        "bootstrap_status": pd.Series(status, name="draws").rename_axis("stage").reset_index(),
    }


def agreement_summary(table, label, rng):
    categories = [*TYPES, "not_assessable"]
    left = pd.Categorical(table.type_train, categories).codes.astype(int)
    right = pd.Categorical(table.type_external.fillna("not_assessable"), categories).codes.astype(
        int
    )
    if (left < 0).any() or (right < 0).any():
        raise ValueError("Invalid transmission type")
    n, k = len(table), len(categories)
    counts = np.bincount(left * k + right, minlength=k * k)

    def kappa(rows):
        mat = rows.reshape(-1, k, k)
        expected = (mat.sum(1) * mat.sum(2)).sum(1) / n
        if np.any(expected >= n):
            raise ValueError("Undefined kappa for a single-category resample")
        return (np.trace(mat, axis1=1, axis2=2) - expected) / (n - expected)

    vals = np.concatenate(
        [
            kappa(rng.multinomial(n, counts / n, size=min(5000, N_KAPPA - start)))
            for start in range(0, N_KAPPA, 5000)
        ]
    )
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return dict(
        analysis=label,
        n=n,
        n_agree=int((left == right).sum()),
        agreement=(left == right).mean(),
        kappa=kappa(counts)[0],
        kappa_lower=lo,
        kappa_upper=hi,
        resamples=N_KAPPA,
    )


def external(original, x, m, c, y, metadata, eligibility):
    train = original["types"]
    data = eligibility.loc[train.index]
    if not data.assessable.isin([0, 1]).all():
        raise ValueError("Expected assessable coded 0 or 1")
    allowed = data.index[data.assessable == 1]
    if len(allowed) < 2:
        raise ValueError("Insufficient assessable features")
    test = components(x[original["pathways"]], m[original["phenotypes"]], c[COVARS], y[allowed])
    table = (
        train.add_suffix("_train")
        .join(test.add_suffix("_external"))
        .join(metadata.loc[train.index])
    )
    table = table.join(data)
    table.index.name = "feature"
    equal = table.type_train == table.type_external
    table["status"] = np.select(
        [~table.index.isin(allowed), equal], ["not_assessable", "agreement"], default="migration"
    )
    v = table.loc[allowed]
    rng = np.random.default_rng(SEED)
    summary = agreement_summary(v, "assessable", rng)
    conservative = agreement_summary(table, "nonassessable_as_discordant", rng)
    by_type = []
    for frame, row in [(v, summary), (table, conservative)]:
        row["n_training"] = len(train)
        row["n_assessed"] = len(v)
        for kind, g in frame.groupby("type_train"):
            ok = g.status.eq("agreement")
            by_type.append(
                dict(
                    analysis=row["analysis"],
                    type=kind,
                    n=len(g),
                    n_agree=int(ok.sum()),
                    agreement=ok.mean(),
                )
            )
    for col in ("transmitted", "direct"):
        u, w = v[col + "_train"], v[col + "_external"]
        summary[col + "_pearson"] = stats.pearsonr(u, w).statistic
        summary[col + "_spearman"] = stats.spearmanr(u, w).statistic
    output = {
        "external_types": table.reset_index(),
        "agreement": pd.DataFrame([summary, conservative]),
        "agreement_by_type": pd.DataFrame(by_type),
        "migration": pd.crosstab(v.type_train, v.type_external).reset_index(),
    }
    for k in ("source", "family"):
        z = pd.crosstab(table[k], table.status).reindex(
            columns=["agreement", "migration", "not_assessable"], fill_value=0
        )
        output["agreement_by_" + k] = z.join(
            z.div(z.sum(1), axis=0).add_suffix("_fraction")
        ).reset_index()
    return output
