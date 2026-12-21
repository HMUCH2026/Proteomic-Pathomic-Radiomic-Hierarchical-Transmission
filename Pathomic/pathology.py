import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree, Delaunay, distance, QhullError
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.affinity import translate, scale

ANGLE_WIDTH = 10
PAIR_RADIUS = 50.0
RGB_BINS = 32
CLASSES = {
    "Tumor": "TC",
    "Tumor cell": "TC",
    "Immune": "TIL",
    "Lymphocyte": "TIL",
    "Stroma": "SC",
    "Stromal": "SC",
    "Other": "OC",
}


def summarize(row, name, values):
    row[name + "_mean"] = np.mean(values) if len(values) else np.nan
    row[name + "_sd"] = np.std(values, ddof=1) if len(values) > 1 else np.nan


def axes(poly):
    hull = np.asarray(poly.convex_hull.exterior.coords[:-1])
    edges = np.roll(hull, -1, axis=0) - hull
    perp = edges[:, ::-1] * [1, -1] / np.linalg.norm(edges, axis=1)[:, None]
    return distance.pdist(hull).max(), np.ptp(hull @ perp.T, axis=0).min()


def orientation(poly):
    g = translate(poly, -poly.centroid.x, -poly.centroid.y)
    xx = yy = xy = 0.0
    for i, ring in enumerate([g.exterior, *g.interiors]):
        p = np.asarray(ring.coords)
        x, y = p[:-1].T
        u, v = p[1:].T
        cross = x * v - u * y
        cross *= (1 if i == 0 else -1) * np.sign(cross.sum())
        xx += cross @ (x * x + x * u + u * u) / 12
        yy += cross @ (y * y + y * v + v * v) / 12
        xy += cross @ (2 * x * y + x * v + u * y + 2 * u * v) / 24
    return np.degrees(0.5 * np.arctan2(2 * xy, xx - yy)) % 180


def angular_features(tree, angles):
    names = "contrast_energy contrast_inverse_moment contrast_average contrast_variance contrast_entropy intensity_average intensity_variance intensity_entropy entropy energy correlation".split()
    pairs = tree.query_pairs(PAIR_RADIUS, output_type="ndarray")
    if not len(pairs):
        return dict.fromkeys(["orientation_" + k for k in names], np.nan)
    bins = 180 // ANGLE_WIDTH
    p = np.zeros((bins, bins))
    idx = (np.asarray(angles) // ANGLE_WIDTH).astype(int) % bins
    np.add.at(p, tuple(idx[pairs].T), 1)
    p = (p + p.T) / (2 * p.sum())
    i, j = np.indices(p.shape)
    d, s = abs(i - j), i + j

    def entropy(v):
        a = v[v > 0]
        return -a @ np.log2(a)

    def moments(k):
        center = (k * p).sum()
        return (
            center,
            ((k - center) ** 2 * p).sum(),
            entropy(np.bincount(k.ravel(), weights=p.ravel())),
        )

    mean = (i * p).sum()
    var = ((i - mean) ** 2 * p).sum()
    corr = ((i - mean) * (j - mean) * p).sum() / var if var else np.nan
    vals = [
        (p * d * d).sum(),
        (p / (1 + d * d)).sum(),
        *moments(d),
        *moments(s),
        entropy(p),
        (p * p).sum(),
        corr,
    ]
    return {"orientation_" + k: v for k, v in zip(names, vals)}


def architecture(row, points, angles):
    try:
        from histomicstk.features.compute_global_cell_graph_features import (
            compute_global_cell_graph_features, _dist, _poly_peri, _pop_stats,
        )
    except ImportError as exc:
        raise ImportError(
            "WSI graph extraction requires HistomicsTK 1.4.0 and its dependencies"
        ) from exc

    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite tumor nuclear centroids in micrometers")
    if len(points) != len(angles) or not np.isfinite(angles).all():
        raise ValueError("Each tumor nucleus requires one finite orientation")
    if len(points) < 4 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        raise ValueError("A bounded Voronoi cell requires at least four noncollinear nuclei")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("Duplicate tumor nuclear centroids in ROI")

    counts = (5, 7)
    radii = (25, 50)
    try:
        graph = compute_global_cell_graph_features(
            points,
            neighbor_distances=radii,
            neighbor_counts=range(1, min(len(points), max(counts) + 1)),
        ).iloc[0]
        triangles = Delaunay(points).simplices
    except (QhullError, AssertionError, ValueError) as exc:
        raise ValueError(
            "HistomicsTK could not resolve the nuclear graph. Check for unbounded "
            "Voronoi cells or degenerate Delaunay triangles."
        ) from exc

    def collect(name, source):
        for suffix, field in (("mean", "mean"), ("sd", "stddev")):
            value = float(graph[f"{source}_{field}"])
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite HistomicsTK measurement: {source}_{field}")
            row[f"{name}_{suffix}"] = value

    def aggregate(name, values):
        stats = _pop_stats(values)
        row[name + "_mean"] = stats.mean
        row[name + "_sd"] = stats.stddev

    tree = cKDTree(points)
    indices = tree.query(points, k=min(len(points), max(counts) + 1))[1][:, 1:]
    distances = _dist(points[:, None, :], points[indices])
    for k in counts:
        name = f"density_distance_{k}nn"
        if len(points) > k:
            aggregate(name, distances[:, :k].mean(axis=1))
        else:
            row[name + "_mean"] = row[name + "_sd"] = np.nan
    for index, radius in enumerate(radii):
        collect(f"density_count_{radius}um", f"density_neighbors_in_distance_{index}")
    row.update(angular_features(tree, angles))
    collect("voronoi_area", "voronoi_area")
    collect("voronoi_perimeter", "voronoi_peri")
    collect("voronoi_max_distance", "voronoi_max_dist")
    collect("delaunay_area", "delaunay_area")
    aggregate("delaunay_perimeter", _poly_peri(points[triangles]))
    collect("mst_edge_length", "mst_branches")


def roi_features(rgb, roi, sx, sy):
    import SimpleITK as sitk
    from skimage.draw import polygon
    from skimage.measure import regionprops
    from radiomics.firstorder import RadiomicsFirstOrder
    from radiomics.glcm import RadiomicsGLCM

    physical = scale(roi, sx, sy, origin=(0, 0))
    mask = np.zeros(rgb.shape[:2], np.uint8)
    for geom in roi.geoms if roi.geom_type == "MultiPolygon" else [roi]:
        for i, ring in enumerate([geom.exterior, *geom.interiors]):
            x, y = np.array(ring.coords).T
            mask[polygon(y, x, shape=mask.shape)] = int(i == 0)
    props = regionprops(mask, spacing=(sy, sx))[0]
    area, length = physical.area, physical.length
    circle = 4 * np.pi * area / length**2
    row = dict(
        roi_Circularity=circle,
        roi_CircularDisproportion=1 / circle,
        roi_Surface=area,
        roi_PixelSurface=mask.sum(),
        roi_Perimeter=length,
        roi_PerimeterSurfaceRatio=length / area,
        roi_Maximum2DDiameter=axes(physical)[0],
        roi_MajorAxisLength=props.axis_major_length,
        roi_MinorAxisLength=props.axis_minor_length,
        roi_Elongation=props.axis_minor_length / props.axis_major_length,
    )
    region = sitk.GetImageFromArray(mask)
    region.SetSpacing((sx, sy))
    for k, channel in enumerate("RGB"):
        im = sitk.GetImageFromArray(rgb[:, :, k].astype(float))
        im.CopyInformation(region)
        for family, cls in [("firstorder", RadiomicsFirstOrder), ("glcm", RadiomicsGLCM)]:
            extractor = cls(im, region, binCount=RGB_BINS, label=1)
            extractor.enableAllFeatures()
            for name, value in extractor.execute().items():
                row[f"{channel}_{family}_{name}"] = float(value)
    return row


def objects(path):
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    return obj["features"] if obj.get("type") == "FeatureCollection" else [obj]


def measure(folder, record, normalizer):
    import openslide

    roi = unary_union([shape(v["geometry"]) for v in objects(folder / record.roi_geojson)])
    sx, sy = float(record.mpp_x), float(record.mpp_y)
    if not roi.is_valid or roi.area <= 0 or min(sx, sy) <= 0:
        raise ValueError("Invalid WSI geometry")
    left, top, right, bottom = np.array(
        [f(v) for f, v in zip([np.floor, np.floor, np.ceil, np.ceil], roi.bounds)], int
    )
    with openslide.OpenSlide(str(folder / record.slide)) as slide:
        if left < 0 or top < 0 or right > slide.dimensions[0] or bottom > slide.dimensions[1]:
            raise ValueError("ROI outside slide")
        rgb = np.asarray(
            slide.read_region(
                (int(left), int(top)), 0, (int(right - left), int(bottom - top))
            ).convert("RGB")
        )
    row = roi_features(normalizer.transform(rgb), translate(roi, -left, -top), sx, sy)
    classes, measurements, points, angles = [], [], [], []
    for obj in objects(folder / record.cells_geojson):
        nucleus = shape(obj["nucleusGeometry"])
        if not roi.covers(nucleus.centroid):
            continue
        label = obj["properties"]["classification"]
        key = label["name"] if isinstance(label, dict) else label
        cls = CLASSES.get(key, key)
        if cls not in ("TC", "TIL", "SC", "OC"):
            raise ValueError(f"Unknown cell class {key}")
        classes.append(cls)
        if cls == "TC":
            n = scale(nucleus, sx, sy, origin=(0, 0))
            cell = scale(shape(obj["geometry"]), sx, sy, origin=(0, 0))
            if (
                not n.is_valid
                or n.area <= 0
                or not cell.is_valid
                or not cell.buffer(1e-6).covers(n)
            ):
                raise ValueError("Invalid nucleus or cell boundary")
            measurements.append(
                [
                    n.area,
                    n.length,
                    n.area / n.convex_hull.area,
                    4 * np.pi * n.area / n.length**2,
                    *axes(n),
                    n.area / cell.area,
                ]
            )
            points.append(n.centroid.coords[0])
            angles.append(orientation(n))
    if not points:
        raise ValueError("ROI has no tumor cells")
    for cls in ("TC", "TIL", "SC", "OC"):
        row["composition_" + cls] = classes.count(cls) / len(classes)
    for key, v in zip(
        [
            "area",
            "length",
            "solidity",
            "circularity",
            "maximum_diameter",
            "minimum_diameter",
            "nucleus_cell_area_ratio",
        ],
        zip(*measurements),
    ):
        summarize(row, "nuclear_" + key, v)
    try:
        architecture(row, points, angles)
    except ValueError as exc:
        raise ValueError(f"Case {record.case_id}, rater {record.rater}: {exc}") from exc
    if len(row) != 185:
        raise ValueError(f"Expected 185 pathomic features, found {len(row)}")
    return row


def extract(folder):
    import staintools
    from PIL import Image

    normalizer = staintools.StainNormalizer(method="vahadane")
    normalizer.fit(np.asarray(Image.open(folder / "stain_reference.png").convert("RGB")))
    files = pd.read_csv(folder / "wsi_manifest.csv", dtype={"case_id": str, "rater": str})
    frames = {}
    for rater, group in files.groupby("rater"):
        rows = [
            dict(case_id=r.case_id, **measure(folder, r, normalizer)) for r in group.itertuples()
        ]
        frames[rater] = pd.DataFrame(rows).set_index("case_id", verify_integrity=True)
    return frames
