import csv
import json
import subprocess
import shutil
import os
import sys
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import pandas as pd
from .transmission import COVARS

COUNTS = {"training": 612, "tuning": 232, "external1": 356, "external2": 226, "public": 244}


def indexed(path, key="case_id"):
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f))
    if (len(header) != len(set(header)) or key not in header
            or any(not h or h.strip() != h for h in header)):
        raise ValueError(f"Duplicate columns or missing {key} in {path}")
    t = pd.read_csv(path, dtype={key: str}).set_index(key)
    if t.index.hasnans or not t.index.is_unique or any(not k or k.strip() != k for k in t.index):
        raise ValueError(f"Invalid {key} identifiers in {path}")
    return t


def population(folder):
    c = indexed(folder / "clinical.csv")
    from .clinical import ADJUST, MARKERS, SUBTYPES

    required = ["cohort", "pCR", *ADJUST, *MARKERS, "molecular_subtype"]
    missing = sorted(set(required) - set(c))
    if missing:
        raise ValueError(f"Missing clinical columns: {missing}")
    c = c.copy()
    for col in [*ADJUST, *MARKERS]:
        c[col] = pd.to_numeric(c[col], errors="raise")
        if not np.isfinite(c[col].dropna()).all():
            raise ValueError(f"Nonfinite {col}")
        if col not in ("age", "tumor_diameter_mm") and not c[col].dropna().isin([0, 1]).all():
            raise ValueError(f"Use binary coding for {col}")
    ext = c[c.cohort.isin(["external1", "external2", "public"])]
    if not ext.molecular_subtype.isin(SUBTYPES).all():
        raise ValueError(f"Use external molecular_subtype values {SUBTYPES}")
    if c.cohort.value_counts(dropna=False).to_dict() != COUNTS:
        raise ValueError(f"Expected cohort sizes {COUNTS}")
    if not c.pCR.isin([0, 1]).all() or c.groupby("cohort").pCR.nunique().min() != 2:
        raise ValueError("Expected both binary outcomes per cohort")
    c["pCR"] = c.pCR.astype(int)
    return c


def matched_summary(c, training, external):
    rows = []
    for group, ids in [("training", training), ("external1", external)]:
        for label, idx in [("matched", ids), ("MRI-only", c.index[c.cohort.eq(group)].difference(ids))]:
            events = int(c.loc[idx, "pCR"].sum())
            rows.append(dict(cohort=group, subset=label, n=len(idx), pCR=events, non_pCR=len(idx)-events))
    return pd.DataFrame(rows)


def pathway_values(c, train, external):
    scores = pd.concat([train, external], verify_integrity=True)
    return c.loc[scores.index, ["cohort", "pCR"]].join(scores).reset_index()


def unpack(obj):
    ids = pd.Index(obj["ids"], name="case_id")
    columns = obj["columns"]
    t = (
        pd.DataFrame(obj["values"], index=ids, columns=columns, dtype=float)
        if columns
        else pd.DataFrame(index=ids)
    )
    if not t.columns.is_unique or not np.isfinite(t.to_numpy()).all():
        raise ValueError("Incomplete pathway scores")
    return ids, np.asarray(obj["outcome"]), t


@contextmanager
def pathways(folder, gmt, rscript, raw, draws, clinical):
    if gmt is not None and not gmt.is_file():
        raise FileNotFoundError(gmt)
    script = Path(__file__).with_name("pathways.R")
    if rscript == "Rscript" and not shutil.which(rscript) and os.name == "nt":
        location = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "R"
        choices = list(location.glob("R-*/bin/Rscript.exe"))
        if choices:
            rscript = max(
                choices,
                key=lambda p: tuple(
                    int(k) for k in p.parents[1].name[2:].split(".") if k.isdigit()
                ),
            )
    if not shutil.which(str(rscript)):
        raise FileNotFoundError("Set --rscript to the Rscript executable")
    cmd = [
        str(rscript),
        "--vanilla",
        str(script),
        str(folder.resolve()),
        str(gmt.resolve()) if gmt is not None else "MSigDB",
        "raw" if raw else "processed",
        str(draws),
    ]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, encoding="utf-8") as proc:

        def messages():
            for line in proc.stdout:
                if line.startswith("@RESULT@"):
                    yield json.loads(line[len("@RESULT@") :])
                else:
                    print(line, end="", file=sys.stderr)
            if proc.wait():
                raise RuntimeError("Protein pathway analysis failed")

        try:
            stream = messages()
            first = next(stream, None)
            if first is None:
                raise RuntimeError("No pathway scores received")
            frames = []
            for key, group in (("train", "training"), ("external", "external1")):
                ids, y, x = unpack(first[key])
                c = clinical.loc[ids]
                if (
                    not ids.is_unique
                    or not c.cohort.eq(group).all()
                    or not np.array_equal(c.pCR, y)
                ):
                    raise ValueError("Invalid matched sample assignments")
                if (
                    not np.isfinite(c[COVARS].to_numpy(float)).all()
                    or not c[COVARS[1:]].isin([0, 1]).all().all()
                ):
                    raise ValueError("Matched samples need age and binary ER, PR, HER2 and Ki67")
                frames.append(x)

            if not frames[0].columns.equals(frames[1].columns):
                raise ValueError("Inconsistent pathway order")
            for x, n, cases in zip(frames, (152, 86), (46, 25)):
                events = int(clinical.loc[x.index, "pCR"].sum())
                if len(x) != n or events != cases:
                    print(
                        f"Matched pCR counts: {events}/{len(x)}, expected {cases}/{n}. "
                        "Check protein case IDs and clinical labels.", file=sys.stderr
                    )

            def resamples():
                for v in stream:
                    enriched = {r["pathway"]: np.sign(r["NES"]) for r in v["enrichment"]}
                    yield (*unpack(v), enriched)

            yield (*frames, pd.DataFrame(first["tests"]), resamples())
            if next(stream, None) is not None:
                raise RuntimeError("Unconsumed pathway draws")
        finally:
            if proc.poll() is None:
                proc.terminate()


def icc_absolute(a, b):
    n = len(a)
    mean = (a + b) / 2
    msr = 2 * mean.var(axis=0, ddof=1)
    msc = n * (a.mean(0) - b.mean(0)) ** 2 / 2
    mse = (a - b).var(axis=0, ddof=1) / 2
    den = msr + mse + 2 * (msc - mse) / n
    return np.divide(msr - mse, den, out=np.full_like(msr, np.nan), where=den > 0)


def variable(values):
    counts = values.value_counts()
    return len(counts) > 1 and not (
        len(counts) * 100 <= 10 * counts.sum() and counts.iloc[0] / counts.iloc[1] > 95 / 5
    )


def external_qc(frame, source):
    missing = frame.isna().mean()
    keep = frame.apply(variable)
    reason = np.select(
        [missing > 0.20, ~keep], ["excess missingness", "insufficient variance"], ""
    )
    return pd.DataFrame(
        dict(
            assessable=(reason == "").astype(int), missing=missing, reason=reason, qc_source=source
        ),
        index=frame.columns,
    ).rename_axis("feature")


def eligibility(folder, candidates, audit):
    explicit = folder / "external_transmission_assessability.csv"
    info = audit.loc[candidates].copy()
    if explicit.is_file():
        flags = indexed(explicit, "feature").loc[candidates]
        if not flags.assessable.isin([0, 1]).all():
            raise ValueError("External assessability must be 0 or 1 for every candidate")
        if ((flags.assessable == 1) & (info.assessable == 0)).any():
            raise ValueError("External QC flags conflict with observed missingness or variance")
        info["assessable"] = flags.assessable
        info["reason"] = flags.get("reason", info.reason).fillna("")
        info["qc_source"] = "recorded flags"
    elif info.qc_source.eq("processed").any() and not info.missing.gt(0).any():
        print(
            "External QC uses observed matrix values. For imputed features provide "
            "external_transmission_assessability.csv to recover prior missingness exclusions.",
            file=sys.stderr,
        )
    return info


def qc(frames, training, radiomic=False):
    final, first, second = [frames[k].astype(float) for k in ("final", "rater1", "rater2")]
    paired = training.intersection(first.index).intersection(second.index)
    if len(paired) < 3:
        raise ValueError("Too few independent paired annotations")
    a, b = [d.loc[paired, final.columns].to_numpy() for d in (first, second)]
    icc = icc_absolute(a, b)
    audit = pd.DataFrame(
        dict(ICC=icc, missing=final.loc[training].isna().mean()), index=final.columns
    )
    keep = audit.index[(audit.ICC >= 0.75) & (audit.missing <= 0.20)]
    good = [k for k in keep if variable(final.loc[training, k])]
    if radiomic:
        duplicates = final.loc[training, good].T.duplicated(keep="first")
        audit["duplicate"] = audit.index.isin(duplicates.index[duplicates])
        good = list(duplicates.index[~duplicates])
    data = final[good].fillna(final.loc[training, good].median())
    if not good:
        raise ValueError("No features passed quality control")
    train = data.loc[training, good]
    audit["retained"] = audit.index.isin(good)
    return (data[good] - train.mean()) / train.std(ddof=1), audit.rename_axis(
        "feature"
    ).reset_index()


def modalities(folder, stage, c, matched, external):
    outputs = {}
    matrices = []
    for kind, train, ids in [
        ("pathomics", matched, matched.append(external)),
        ("radiomics", c.index[c.cohort == "training"], c.index),
    ]:
        if stage in ("processed", "unscaled"):
            data = indexed(folder / (kind + ".csv")).astype(float)
            if data.empty or not set(ids) <= set(data.index) or not set(data.index) <= set(c.index):
                raise ValueError(f"{kind}.csv case_id values do not match the clinical cohort")
            if np.isinf(data.to_numpy()).any():
                raise ValueError(f"Infinite {kind} observations")
        else:
            if stage == "features":
                frames = {
                    s: indexed(folder / f"{kind}_{s}.csv") for s in ("final", "rater1", "rater2")
                }
            else:
                if kind == "pathomics":
                    from .pathology import extract
                else:
                    from .mri import extract
                frames = extract(folder)
            if any(
                not z.index.is_unique or z.index.hasnans or np.isinf(z.to_numpy(float)).any()
                for z in frames.values()
            ):
                raise ValueError(f"Invalid {kind} observations")
            data, outputs[kind + "_QC"] = qc(frames, train, radiomic=kind == "radiomics")
        if kind == "radiomics":
            raw = data if stage in ("processed", "unscaled") else frames["final"]
            audit = external_qc(raw.loc[external, data.columns], stage)
            if stage == "processed" and data.isna().any().any():
                if data.loc[train].isna().any().any():
                    raise ValueError("Processed training radiomics must be complete")
                data = data.fillna(data.loc[train].median())
        if stage == "unscaled":
            reference = data.loc[train]
            if (reference.isna().mean() > 0.20).any() or not reference.apply(variable).all():
                raise ValueError(f"Provide post-QC columns in {kind}.csv")
            data = data.fillna(reference.median())
            center, spread = data.loc[train].mean(), data.loc[train].std(ddof=1)
            outputs[kind + "_scaling"] = pd.DataFrame({
                "feature": data.columns, "median": reference.median().values,
                "mean": center.values, "sd": spread.values,
            })
            data = (data - center) / spread
        if not set(ids) <= set(data.index) or not set(data.index) <= set(c.index):
            raise ValueError(f"Unmatched identifiers for {kind}")
        data = data.loc[ids]
        if not np.isfinite(data.to_numpy()).all() or (data.loc[train].std() == 0).any():
            raise ValueError(f"Missing, infinite or invariant training values in {kind}")
        matrices.append(data)
    return matrices[0], matrices[1], outputs, audit


def metadata(folder, names):
    path = folder / "feature_metadata.csv"
    if path.exists():
        m = indexed(path, "feature").loc[names, ["source", "compartment", "family"]]
    else:
        def fields(name):
            parts = name.replace("_original_", "_").split("_", 3)
            if len(parts) != 4:
                return ("unannotated",) * 3
            region, source, family, _ = parts
            if source.lower() in ("intratumoral", "peritumoral", "it", "pt5mm"):
                region, source = source, region
            region = {"intratumoral": "IT", "peritumoral": "PT5mm"}.get(region.lower(), region)
            source = {"T2": "FS-T2W", "T2W": "FS-T2W"}.get(source.upper(), source)
            return region, source, family.upper()

        m = pd.DataFrame(
            [fields(k) for k in names], index=names, columns=["compartment", "source", "family"]
        )
    if m.compartment.eq("unannotated").any():
        print("Unrecognized feature names lack anatomical grouping. Use compartment_source_family_feature.", file=sys.stderr)
    if m.isna().any().any():
        raise ValueError("Incomplete radiomic annotations")
    return m
