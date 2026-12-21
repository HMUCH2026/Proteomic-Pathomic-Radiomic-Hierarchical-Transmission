import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from .transmission import SEED


def explain(bundle, train, meta, run):
    import shap

    x = train[bundle["features"]]
    model = bundle["model"]
    background = x.sample(n=min(200, len(x)), random_state=SEED)
    explainer = shap.TreeExplainer(
        model,
        data=shap.maskers.Independent(background, max_samples=len(background)),
        feature_perturbation="interventional",
        model_output="probability",
    )
    result = explainer(x)
    k = list(model.classes_).index(1)
    values = np.asarray(result.values)
    base = np.asarray(result.base_values)
    if values.ndim == 3:
        values = values[:, :, k]
        base = base[:, k] if base.ndim == 2 else base[k]
    if not np.allclose(base + values.sum(1), model.predict_proba(x)[:, k], rtol=1e-5, atol=1e-5):
        raise ValueError("SHAP additivity failed")
    t = meta.loc[x.columns].copy()
    t.index.name = "feature"
    t["importance"] = np.abs(values).mean(0)
    t["score"] = run["types"].loc[t.index, "transmission_score"]
    if not np.isfinite(t.score).all() or t.importance.sum() <= 0:
        raise ValueError("Undefined transmission score or importance")
    t = t.sort_values("importance", ascending=False)
    t["importance_rank"] = t.importance.rank(ascending=False)
    t["score_rank"] = t.score.rank(ascending=False)
    groups = []
    for key in ["source", "compartment", "family"]:
        for category, z in t.groupby(key):
            share = z.importance.sum() / t.importance.sum()
            groups.append(
                dict(
                    group=key,
                    category=category,
                    n=len(z),
                    feature_share=len(z) / len(t),
                    importance_share=share,
                    enrichment=share * len(t) / len(z),
                )
            )
    a, b = t.score.to_numpy(), t.importance.to_numpy()
    rho = spearmanr(a, b).statistic
    if not np.isfinite(rho):
        raise ValueError("Undefined SHAP rank concordance")
    rng = np.random.default_rng(SEED)
    null = np.array([spearmanr(a, rng.permutation(b)).statistic for _ in range(5000)])
    pv = (1 + (np.abs(null) >= abs(rho) - 1e-12).sum()) / (1 + len(null))
    draws = [spearmanr(a[ix], b[ix]).statistic for ix in rng.integers(len(t), size=(2000, len(t)))]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    chains = run["chains"].merge(
        t[["importance"]], left_on="feature", right_index=True, validate="many_to_one"
    )
    chains["weight"] = chains.magnitude / chains.groupby("feature").magnitude.transform("sum")
    chains["allocated"] = chains.weight * chains.importance
    if not np.allclose(chains.groupby("feature").allocated.sum().reindex(t.index), t.importance):
        raise ValueError("Incomplete attribution")
    pathways = (
        chains.groupby("pathway")
        .agg(
            total=("allocated", "sum"),
            chains=("feature", "size"),
            features=("feature", "nunique"),
            dominant=("dominant", "sum"),
        )
        .reset_index()
    )
    pathways["share"] = pathways.total / t.importance.sum()
    return {
        "SHAP": t.reset_index(),
        "SHAP_groups": pd.DataFrame(groups),
        "SHAP_chains": chains,
        "SHAP_pathways": pathways,
        "SHAP_concordance": pd.DataFrame([dict(rho=rho, p=pv, lower=lo, upper=hi)]),
    }
