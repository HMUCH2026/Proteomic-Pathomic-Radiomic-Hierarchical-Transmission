from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats
from .transmission import TYPES


def ki67(control, treatment, output_png):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    control, treatment = [np.asarray(z, float) for z in (control, treatment)]
    if any(
        z.shape != (6,) or not np.all(np.isfinite(z) & (z >= 0) & (z <= 100))
        for z in (control, treatment)
    ):
        raise ValueError("Expected six Ki-67 percentages per group")
    result = stats.mannwhitneyu(control, treatment, alternative="two-sided", method="exact")
    print(f"Exact two-sided Mann–Whitney U: U = {result.statistic:.0f}, P = {result.pvalue:.6f}")
    fig = Figure(figsize=(4.2, 2.3), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    colors = ("#FF0000", "#0000FF")
    box = ax.boxplot(
        [control, treatment],
        positions=[0, 1],
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        manage_ticks=False,
        medianprops={"color": "#222222", "linewidth": 1.2},
        whiskerprops={"color": "#444444", "linewidth": 0.9},
        capprops={"color": "#444444", "linewidth": 0.9},
    )
    offsets = np.linspace(-0.10, 0.10, 6)
    for i, (patch, z, color) in enumerate(zip(box["boxes"], (control, treatment), colors)):
        patch.set(facecolor=color, alpha=0.72, edgecolor="#444444", linewidth=0.9)
        ax.scatter(i + offsets, z, s=28, c=color, edgecolors="white", linewidths=0.6, zorder=3)
    ax.set(
        xlim=(-0.5, 1.5),
        ylim=(0, 100),
        yticks=[0, 25, 50, 75, 100],
        xticks=[0, 1],
        xlabel="",
        ylabel="",
    )
    ax.tick_params(axis="x", bottom=True, labelbottom=False, direction="out", length=3, width=0.8)
    ax.tick_params(axis="y", direction="out", length=3, width=0.8)
    ax.yaxis.grid(True, color="#D9D9D9", linewidth=0.55)
    ax.xaxis.grid(False)
    for k in ("top", "right"):
        ax.spines[k].set_visible(False)
    for label in ax.get_yticklabels():
        label.set_fontfamily("Times New Roman")
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.11, top=0.98)
    fig.savefig(output_png, dpi=600, facecolor="white", bbox_inches="tight", pad_inches=0.03)
    return result


def allocations():
    a = np.zeros((924, 12), int)
    for row, ix in enumerate(combinations(range(12), 6)):
        a[row, list(ix)] = 1
    return a


def exact(values, labels):
    a = allocations()
    observed = np.flatnonzero((a == labels).all(1)).item()
    diff = ((2 * a - 1) / 6) @ values
    p = np.empty_like(diff)
    for j, v in enumerate(abs(diff).T):
        p[:, j] = (len(v) - np.searchsorted(np.sort(v), v - 1e-12)) / len(v)
    return observed, diff, p


def directional_counts(kept, responses, human_edges=None):
    m1_names = ["M1", "density_count_25um_mean"]
    key = "human_pathomic" if "human_pathomic" in kept else "pathomic_feature"
    linked = kept.loc[kept[key].isin(m1_names)].drop_duplicates().copy()
    if linked.empty:
        return pd.DataFrame([dict(status="M1 correspondence unavailable")])
    if linked.mouse_feature.duplicated().any() or linked.pathomic_feature.nunique() != 1:
        raise ValueError("Expected one M1 measurement and one M1 link per radiomic feature")
    if human_edges is not None:
        edges = human_edges.loc[human_edges.predictor.isin(m1_names) & (human_edges.q < 0.05)]
        slopes = linked.human_feature.map(edges.set_index("outcome").beta)
        if "human_beta" in linked and not np.array_equal(
            np.sign(slopes), np.sign(linked.human_beta)
        ):
            raise ValueError("Human M1 signs differ between correspondence and pathway analysis")
        linked["human_beta"] = slopes
    if "human_beta" not in linked:
        return pd.DataFrame(
            [dict(status="M1 direction requires human_beta in correspondence.csv")]
        )
    if not np.isfinite(linked.human_beta).all() or (linked.human_beta == 0).any():
        raise ValueError("Missing or zero human M1 coefficient")
    response = responses.set_index("feature")
    m1 = response.loc[linked.pathomic_feature.iloc[0]]
    mri = response.loc[linked.mouse_feature]
    linked["joint"] = (m1.q < 0.05) & (mri.q.to_numpy() < 0.05)
    linked["directional"] = linked.joint & (
        np.sign(mri.difference.to_numpy()) == np.sign(m1.difference * linked.human_beta)
    )
    rows = []
    for kind, group in kept.groupby("type", sort=False):
        subset = linked[linked.type == kind]
        total = group.mouse_feature.nunique()
        joint = int(subset.joint.sum())
        ndir = int(subset.directional.sum())
        size = len(subset)
        rows.append(
            dict(
                type=kind,
                N=total,
                N_M1=size,
                n_M1=joint,
                n_directional=ndir,
                M1_fraction=size / total,
                directional_rate=ndir / total,
                M1_concordance=joint / size if size else np.nan,
                M1_directional=ndir / size if size else np.nan,
            )
        )
    return pd.DataFrame(rows)


def mouse_results(folder, png, ki_only=False, human_edges=None):
    d = pd.read_csv(folder / "measurements.csv", dtype={"mouse_id": str})
    if (
        len(d) != 12
        or d.mouse_id.isna().any()
        or d.mouse_id.duplicated().any()
        or not d.treatment.isin([0, 1]).all()
        or d.treatment.sum() != 6
    ):
        raise ValueError("Expected twelve independent mice, six per treatment")
    labels = d.treatment.to_numpy(int)
    u = ki67(d.loc[labels == 0, "Ki67"], d.loc[labels == 1, "Ki67"], png)
    endpoints = [
        dict(
            endpoint="Ki67",
            test="two-sided exact Mann-Whitney U",
            U=u.statistic,
            p=u.pvalue,
            difference=d.Ki67[labels == 1].mean() - d.Ki67[labels == 0].mean(),
        )
    ]
    if ki_only:
        return {"pharmacodynamics": pd.DataFrame(endpoints)}
    rb = d[["pRB_RB"]].to_numpy(float)
    if not np.isfinite(rb).all():
        raise ValueError("Missing p-RB/total RB")
    i, delta, p = exact(rb, labels)
    endpoints.append(
        dict(
            endpoint="pRB_RB",
            test="two-sided exact randomization",
            p=p[i, 0],
            difference=delta[i, 0],
        )
    )
    gate = pd.DataFrame(endpoints)
    gate["passed"] = (gate.p < 0.05) & (gate.difference < 0)
    output = {"pharmacodynamics": gate}
    if not gate.passed.all():
        print("Pharmacodynamic criteria not met. Feature testing stopped.")
        return output
    mapping = pd.read_csv(folder / "correspondence.csv")
    kinds = TYPES[:3]
    required = ["human_feature", "mouse_feature", "pathomic_feature", "type", "qc_pass"]
    if (
        mapping[required].isna().any().any()
        or not mapping.type.isin(kinds).all()
        or not mapping.qc_pass.isin([0, 1]).all()
    ):
        raise ValueError("Incomplete or invalid correspondence")
    links = mapping[["human_feature", "mouse_feature"]].drop_duplicates()
    if (
        links.human_feature.duplicated().any()
        or links.mouse_feature.duplicated().any()
        or mapping.groupby("mouse_feature")[["type", "qc_pass"]].nunique().gt(1).any().any()
    ):
        raise ValueError("Inconsistent feature mapping")
    kept = mapping.loc[mapping.qc_pass == 1]
    mri = list(kept.mouse_feature.unique())
    path = list(kept.pathomic_feature.unique())
    if set(mri) & set(path) or set(kept.type) != set(kinds):
        raise ValueError("Expected disjoint modalities and three represented types")
    values = d[mri + path].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("Missing mouse feature values")
    obs, diffs, p = exact(values, labels)
    q = np.column_stack(
        [
            stats.false_discovery_control(block, axis=1)
            for block in (p[:, : len(mri)], p[:, len(mri) :])
        ]
    )
    respond = q[:, : len(mri)] < 0.05
    concord = respond.copy()
    for j, name in enumerate(mri):
        indices = [
            len(mri) + path.index(k)
            for k in kept.loc[kept.mouse_feature == name, "pathomic_feature"]
        ]
        concord[:, j] &= (q[:, indices] < 0.05).any(1)
    group = kept.drop_duplicates("mouse_feature").set_index("mouse_feature").loc[mri, "type"]
    indicators = np.column_stack([group == k for k in kinds]).astype(int)
    total = indicators.sum(0)
    counts = concord.astype(int) @ indicators
    rates = counts.sum(1) / total.sum()
    scores = np.array([2, 1, 0], float)
    centered = scores - np.average(scores, weights=total)
    scale = np.sqrt(rates * (1 - rates) * (total @ centered**2))
    trend = np.divide(counts @ centered, scale, out=np.zeros(len(counts)), where=scale > 0)
    rows = []
    for j, name in enumerate(kinds):
        n0 = mapping.loc[mapping.type == name, "mouse_feature"].nunique()
        n = counts[obs, j]
        m = respond[obs].astype(int) @ indicators[:, j]
        rows.append(
            dict(
                type=name,
                N0=n0,
                excluded=n0 - total[j],
                N=total[j],
                m=m,
                n=n,
                m_over_N=m / total[j],
                n_over_m=n / m if m else np.nan,
                n_over_N=n / total[j],
            )
        )
    output["mouse_counts"] = pd.DataFrame(rows)
    output["mouse_responses"] = pd.DataFrame(
        dict(feature=mri + path, difference=diffs[obs], p=p[obs], q=q[obs])
    )
    directional = directional_counts(kept, output["mouse_responses"], human_edges)
    if "type" in directional:
        directional = directional.merge(output["mouse_counts"][["type", "n"]], on="type")
        directional["directional_among_concordant"] = (
            directional.n_directional / directional.n.replace(0, np.nan)
        )
    output["mouse_directional"] = directional
    output["mouse_trend"] = pd.DataFrame(
        [dict(statistic=trend[obs], one_sided_p=np.mean(trend >= trend[obs] - 1e-12))]
    )
    return output
