import hashlib
import json
from io import BytesIO
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import InconsistentVersionWarning

from .evaluation import performance
from .inputs import indexed
from .models import RELEASE_NAMES, study_settings
from .transmission import MODELS

ROOT = Path(__file__).resolve().parents[1]
DIGESTS = {
    "Comp-Trans.joblib": "0f1346f4bdfdd5ad756f8a938c8601580eda1a1d9f37447a6bf93265997f92bd",
    "Data-driven.joblib": "58c49b5e4119bdf1e48d30b4fa71aed7a799ae93e00e915228258d37f42122b3",
    "Direct-Trans.joblib": "bbfc794575016ea5dc1faebf2746bef8a6baec87449414c11663fb11e414019d",
    "Par-Trans.joblib": "00bfe248d61037af931b32bdeecf03d2fb6214071345c326837d81af7236ee9e",
    "rf_parameters.json": "123e6371e14aea84cbfa3e2ece7028533f0aab5aa4447bc7f004f6150fbd2ba1",
    "thresholds.json": "1b664185f73557a6b3892a0081ba8f9832d03ebc4a04f3df3a69817553f7cfbc",
    "Trans-Null.joblib": "aa9972877f6aa27889d2073f74f688b6bd79b832d86b53b167a42dd26c0b5068"
}


def release_bytes(filename):
    data = (ROOT / filename).read_bytes()
    if filename.endswith(".json"):
        data = json.dumps(json.loads(data), sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != DIGESTS[filename]:
        raise ValueError(f"Release checksum mismatch for {filename}")
    return data


def load_forests(names):
    for filename in ("rf_parameters.json", "thresholds.json"):
        release_bytes(filename)
    settings = study_settings()
    forests = {}
    for name in names:
        filename = RELEASE_NAMES[name] + ".joblib"
        payload = release_bytes(filename)
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            try:
                model = joblib.load(BytesIO(payload))
            except InconsistentVersionWarning as error:
                raise RuntimeError(
                    f"{name}: use scikit-learn {error.original_sklearn_version} for this release"
                ) from error
        params, cut = settings[name]
        if (not isinstance(model, RandomForestClassifier)
                or model.get_params(deep=False) != params
                or len(model.estimators_) != params["n_estimators"]
                or model.n_features_in_ != 15 or not np.array_equal(model.classes_, [0, 1])):
            raise ValueError(f"{name}: unexpected model parameters, input width or classes")
        forests[name] = dict(model=model, threshold=cut, sha256=DIGESTS[filename])
    return forests


COMP_ORDER = "c3c779b6e01e04631ae8803d28ef4ef40cc89191cc41471402e91362ccc1e069"


def matches_order(name, cols):
    if name != "Comp-Trans":
        return True
    encoded = json.dumps(list(cols), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest() == COMP_ORDER


def ordered_inputs(folder, forests):
    path = folder / "frozen_features.csv"
    mapping = None
    if path.is_file():
        mapping = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if (not {"model", "position", "feature"} <= set(mapping)
                or not mapping.model.isin(MODELS).all()):
            raise ValueError("Use frozen_features.csv with model,position,feature and study labels")
    for name, bundle in forests.items():
        model = bundle["model"]
        embedded = list(getattr(model, "feature_names_in_", []))
        cols = embedded
        spec = mapping
        if name == "Comp-Trans" and (spec is None or name not in spec.model.values):
            local_order = ROOT.parent / "Comp-Trans-private" / "frozen_features.csv"
            if local_order.is_file():
                spec = pd.read_csv(local_order, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        if spec is not None and name in spec.model.values:
            rows = spec.loc[spec.model.eq(name)].copy()
            if "sha256" in rows and not rows.sha256.eq(bundle["sha256"]).all():
                raise ValueError(f"{name}: input specification belongs to another release")
            rows["position"] = pd.to_numeric(rows.position, errors="coerce")
            rows = rows.sort_values("position")
            if list(rows.position) != list(range(1, model.n_features_in_ + 1)):
                raise ValueError(f"{name}: expected each input position 1-15 exactly once")
            cols = rows.feature.tolist()
            if (embedded and cols != embedded) or not matches_order(name, cols):
                raise ValueError(f"{name}: order contradicts the saved model")
        if not cols:
            raise ValueError(f"{name}: original training order required in frozen_features.csv")
        if (len(cols) != model.n_features_in_ or len(set(cols)) != len(cols)
                or any(not isinstance(k, str) or not k or k.strip() != k
                       or k.lower() in {"case_id", "cohort", "pcr"} for k in cols)):
            raise ValueError(f"{name}: invalid or duplicate predictor identifiers")
        bundle["features"] = cols
        bundle["order_source"] = "embedded" if embedded else "supplied"


def design(folder, stage, forests):
    frame = indexed(folder / "radiomics.csv")
    cols = list(dict.fromkeys(k for b in forests.values() for k in b["features"]))
    missing = sum(k not in frame for k in cols)
    if frame.empty or missing:
        raise ValueError(f"Check radiomics.csv rows and columns. Missing predictors: {missing}")
    try:
        x = frame.loc[:, cols].astype(float)
    except (ValueError, TypeError):
        raise ValueError("Predictors must be numeric") from None
    if stage == "unscaled":
        scale = indexed(folder / "radiomics_scaling.csv", "feature")
        fields = ["mean", "sd", "median"]
        if not set(cols) <= set(scale.index) or not set(fields) <= set(scale):
            raise ValueError("Incomplete training scaling parameters")
        ref = scale.loc[cols, fields].astype(float)
        if not np.isfinite(ref.to_numpy()).all() or (ref.sd <= 0).any():
            raise ValueError("Invalid training scaling parameters")
        x = (x.fillna(ref["median"]) - ref["mean"]) / ref.sd
    elif stage != "processed":
        raise ValueError("Specify processed or unscaled radiomics")
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Supply complete, finite training-standardized inputs")
    return x


def outcomes(folder, ids):
    path = folder / "clinical.csv"
    if not path.exists():
        return None
    c = indexed(path)
    if set(c.index) != set(ids) or "pCR" not in c or not c.pCR.isin([0, 1]).all():
        raise ValueError("Supply a binary pCR for each radiomics case_id exactly once")
    c = c.loc[ids].copy()
    if "cohort" not in c:
        c["cohort"] = "external"
    groups = c.cohort.astype("string")
    if (groups.isna().any() or groups.str.strip().ne(groups).any()
            or groups.str.lower().isin(["", "training", "tuning"]).any()):
        raise ValueError("Provide external cohorts only")
    c["cohort"] = groups.astype(str)
    return c


def validate(args):
    names = MODELS if args.frozen == "all" else (args.frozen,)
    forests = load_forests(names)
    ordered_inputs(args.data, forests)
    x = design(args.data, args.stage, forests)
    c = outcomes(args.data, x.index)
    if c is not None:
        counts = pd.crosstab(c.cohort, c.pCR).reindex(columns=[0, 1], fill_value=0)
        if (counts < (2 if len(names) > 1 else 1)).any().any():
            raise ValueError("Each cohort needs both outcomes and at least two per outcome "
                             "for paired comparisons. Omit clinical.csv for scores only.")
    pred = pd.DataFrame(index=x.index)
    report = []
    for name, b in forests.items():
        model = b["model"]
        values = x.loc[:, b["features"]]
        if b["order_source"] == "supplied":
            values = values.to_numpy()
        prob = model.predict_proba(values)[:, list(model.classes_).index(1)]
        if not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any():
            raise ValueError(f"{name}: invalid predictions")
        pred[name] = prob
        report.append(dict(model=name, sha256=b["sha256"], threshold=b["threshold"],
                           predictors=model.n_features_in_, order_source=b["order_source"],
                           stage=args.stage, cases=len(x)))
    if args.check_inputs:
        print(pd.DataFrame(report).drop(columns="sha256").to_string(index=False))
        return {}
    scores = pred.copy()
    for name, b in forests.items():
        scores[name + "_class"] = (pred[name] >= b["threshold"]).astype(int)
    result = {"frozen_models": pd.DataFrame(report), "frozen_predictions": scores.reset_index()}
    if c is not None:
        result.update(performance(c, pred, forests, external=True))
        result["frozen_predictions"].insert(1, "cohort", c.cohort.to_numpy())
    return result


def same_forest(a, b):
    if (a.get_params(deep=False) != b.get_params(deep=False)
            or not np.array_equal(a.classes_, b.classes_)
            or a.n_features_in_ != b.n_features_in_
            or len(a.estimators_) != len(b.estimators_)):
        return False
    for left, right in zip(a.estimators_, b.estimators_):
        for field in ("children_left", "children_right", "feature", "threshold",
                      "value", "missing_go_to_left", "n_node_samples", "weighted_n_node_samples"):
            if not np.array_equal(getattr(left.tree_, field), getattr(right.tree_, field)):
                return False
    return True


def audit_reconstruction(bundles):
    rows, positions = [], []
    try:
        saved = load_forests(MODELS)
    except (OSError, ValueError, RuntimeError) as error:
        warnings.warn(f"Frozen model comparison unavailable: {error}", RuntimeWarning)
        return {"frozen_comparison": pd.DataFrame({"model": MODELS, "status": "unavailable"})}
    for name, b in saved.items():
        original = b["model"]
        rebuilt = bundles[name]
        cols = list(rebuilt["features"])
        embedded = list(getattr(original, "feature_names_in_", []))
        matched = (list(rebuilt["model"].feature_names_in_) == cols
                   and (not embedded or embedded == cols)
                   and matches_order(name, cols)
                   and b["threshold"] == rebuilt["threshold"]
                   and same_forest(original, rebuilt["model"]))
        rows.append(dict(model=name, status="matched" if matched else "mismatch"))
        if matched and not embedded and name != "Comp-Trans":
            positions.extend(dict(model=name, position=i, feature=k, sha256=b["sha256"])
                             for i, k in enumerate(cols, 1))
    result = {"frozen_comparison": pd.DataFrame(rows)}
    if positions:
        result["frozen_features"] = pd.DataFrame(positions)
    if any(r["status"] != "matched" for r in rows):
        warnings.warn("Reconstruction differs from the saved forests. See frozen_comparison.",
                      RuntimeWarning)
    return result
