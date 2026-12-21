import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
import SimpleITK as sitk
from .transmission import SEED

TEXTURE_WIDTH = {"ADC": 0.25, "MU": 0.25, "TP": 0.25, "UR": 0.25, "WR": 0.25}
T2_BINS = 32
HISTOGRAM_BINS = 32
SPACING = (1.0, 1.0, 1.0)


def n4(image):
    mask = sitk.OtsuThreshold(image, 0, 1, 200)
    f = sitk.N4BiasFieldCorrectionImageFilter()
    f.SetMaximumNumberOfIterations([50, 50, 30, 20])
    f.Execute(image, mask)
    return sitk.Exp(f.GetLogBiasFieldAsImage(image))


def rigid(fixed, moving):
    initial = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    r = sitk.ImageRegistrationMethod()
    r.SetInitialTransform(initial, inPlace=False)
    r.SetMetricAsMattesMutualInformation(50)
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(0.2, SEED)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetOptimizerAsRegularStepGradientDescent(2.0, 0.001, 200)
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([4, 2, 1])
    r.SetSmoothingSigmasPerLevel([2, 1, 0])
    r.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    return r.Execute(fixed, moving)


def resample(image, reference, transform, mask=False):
    return sitk.Resample(
        image,
        reference,
        transform,
        sitk.sitkNearestNeighbor if mask else sitk.sitkBSpline,
        0,
        sitk.sitkUInt8 if mask else sitk.sitkFloat32,
    )


def maps(seq, stack, t):
    if seq == "FS-T2W":
        if len(stack) != 1:
            raise ValueError("Exactly one T2 volume is required")
        return {seq: stack[0]}
    if seq == "DW":
        if tuple(t) not in ((0, 800), (0, 100, 600, 800)):
            raise ValueError(f"Unrecognized b-values {t}")
        centered = t - t.mean()
        adc = -np.tensordot(centered, np.log(np.maximum(stack, 1e-12)), axes=(0, 0)) / (
            centered @ centered
        )
        return {"ADC": np.where((stack > 0).all(0), adc, np.nan)}
    if seq != "DCE" or len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("DCE requires strictly increasing acquisition times")
    baseline = np.where(stack[0] > 1e-12, stack[0], np.nan)
    peak = stack.max(0)
    when = t[stack.argmax(0)]
    mu = (peak - baseline) / baseline
    tp = when - t[0]
    end = t[-1] - when
    ur = np.divide(mu, tp, where=tp > 0, out=np.zeros_like(mu))
    wr = np.divide((peak - stack[-1]) / baseline, end, where=end > 0, out=np.zeros_like(mu))
    return dict(MU=mu, TP=tp, UR=ur, WR=wr)


def sequence(folder, group, seq, breast):
    key = "b_value" if seq == "DW" else "time_seconds"
    rows = list(group.sort_values(key).itertuples())
    images = [sitk.ReadImage(str(folder / r.image), sitk.sitkFloat32) for r in rows]
    if seq != "DCE":
        images = [im / n4(im) for im in images]
    ref = images[0]
    transforms = [sitk.Transform(3, sitk.sitkIdentity)] + [rigid(ref, im) for im in images[1:]]
    size = [
        int(round((n - 1) * s / v)) + 1 for n, s, v in zip(ref.GetSize(), ref.GetSpacing(), SPACING)
    ]
    grid = sitk.Image(size, sitk.sitkFloat32)
    grid.SetOrigin(ref.GetOrigin())
    grid.SetDirection(ref.GetDirection())
    grid.SetSpacing(SPACING)
    masks = []
    aligned = []
    field = n4(ref) if seq == "DCE" else None
    identity = sitk.Transform(3, sitk.sitkIdentity)
    for row, im, tr in zip(rows, images, transforms):
        moved = resample(im, ref, tr)
        if field is not None:
            moved = moved / field
        aligned.append(sitk.GetArrayFromImage(resample(moved, grid, identity)))
        if pd.notna(row.mask):
            mask = sitk.ReadImage(str(folder / row.mask)) > 0
            if not same_grid(im, mask):
                raise ValueError(f"Misaligned annotation {row.mask}")
            masks.append(sitk.GetArrayFromImage(resample(mask, grid, tr, True)) > 0)
    if not masks or any(not np.array_equal(v, masks[0]) for v in masks[1:]):
        raise ValueError("Missing or inconsistent tumor annotation")
    tissue = sitk.ReadImage(str(folder / breast))
    if not same_grid(tissue, grid):
        raise ValueError("Breast mask must use the resampled sequence grid")
    it = masks[0]
    pt = (
        (distance_transform_edt(~it, sampling=SPACING[::-1]) <= 5)
        & ~it
        & (sitk.GetArrayFromImage(tissue) > 0)
    )
    times = np.array([getattr(r, key) for r in rows], float)
    return maps(seq, np.stack(aligned).astype(float), times), {"IT": it, "PT5mm": pt}, grid


def same_grid(a, b):
    return a.GetSize() == b.GetSize() and all(
        np.allclose(x, y)
        for x, y in [
            (a.GetOrigin(), b.GetOrigin()),
            (a.GetSpacing(), b.GetSpacing()),
            (a.GetDirection(), b.GetDirection()),
        ]
    )


def quantify(source, array, mask, grid):
    from radiomics import featureextractor
    from radiomics.shape import RadiomicsShape

    def image(v):
        result = sitk.GetImageFromArray(v)
        result.CopyInformation(grid)
        return result

    values = array[mask]
    if not len(values) or not np.isfinite(values).all():
        raise ValueError(f"Invalid {source} VOI")
    clipped = np.clip(values, *np.percentile(values, [1, 99]))
    if not clipped.std() > 0:
        raise ValueError("Constant VOI")
    raw = np.zeros_like(array, dtype=float)
    raw[mask] = clipped
    normalized = np.zeros_like(raw)
    normalized[mask] = np.clip((clipped - clipped.mean()) / clipped.std(), -3, 3)
    roi = image(mask.astype(np.uint8))
    original = image(raw)
    shape = RadiomicsShape(original, roi, label=1)
    shape.enableAllFeatures()
    shape.enableFeatureByName("SphericalDisproportion")
    result = {"shape_" + k: float(v) for k, v in shape.execute().items()}
    bins = {"binCount": T2_BINS} if source == "FS-T2W" else {"binWidth": TEXTURE_WIDTH[source]}
    for data, classes, settings in [
        (original, ["firstorder"], {"binCount": HISTOGRAM_BINS}),
        (image(normalized), ["glcm", "glrlm", "glszm", "gldm", "ngtdm"], bins),
    ]:
        f = featureextractor.RadiomicsFeatureExtractor(
            normalize=False, additionalInfo=False, distances=[1], label=1, **settings
        )
        f.disableAllFeatures()
        for cls in classes:
            f.enableFeatureClassByName(cls)
        for key, val in f.execute(data, roi).items():
            if key.startswith("original_"):
                result[key.removeprefix("original_")] = float(val)
    if len(result) != 108:
        raise ValueError(f"Expected 108 features, found {len(result)}")
    return result


def extract(folder):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    keys = ["case_id", "rater", "sequence"]
    files = pd.read_csv(folder / "mri_manifest.csv", dtype={"case_id": str, "rater": str})
    breast = pd.read_csv(
        folder / "breast_masks.csv", dtype={"case_id": str, "rater": str}
    ).set_index(keys, verify_integrity=True)
    output = {}
    for (case, rater), group in files.groupby(keys[:2], sort=False):
        if set(group.sequence) != {"FS-T2W", "DW", "DCE"}:
            raise ValueError(f"Incomplete MRI sequences for {case}")
        row = {"case_id": case}
        for seq, sub in group.groupby("sequence"):
            volumes, masks, grid = sequence(folder, sub, seq, breast.at[(case, rater, seq), "mask"])
            for source, array in volumes.items():
                for region, mask in masks.items():
                    for name, value in quantify(source, array, mask, grid).items():
                        row[f"{region}_{source}_{name}"] = value
        output.setdefault(rater, []).append(row)
    return {r: pd.DataFrame(v).set_index("case_id") for r, v in output.items()}
