"""
Permutation control for the distance vs. lifetime-difference (ring MAE) correlation.

Reviewer request (revision): permute lifetime values *within each core*, keeping the
nuclei coordinates and the core's lifetime distribution unchanged, then recompute the
ring MAE and the Pearson correlation between radius and MAE. If the observed
correlation reflects real spatial organisation of chromatin compaction, it should
disappear under the permutation. If it comes from geometry alone (density, tissue
borders, ring sizes), it would stay.

The ring definition matches the published analysis (``FLIM_features_full_tissue_with_mae.csv``,
``extract_features.filter_neighbors`` / ``calculate_mae_radii.calculate_ring_mae_batched``):

    mae_radius_r = mean |lifetime_i - lifetime_j| over nuclei j with r - radius_size < d_ij <= r, j != i
    empty ring -> 0 (as stored in the published file)

Neighbour rings depend only on coordinates, so they are built once per core and reused
for every permutation. Only ``lifetime_mean`` is shuffled.

Outputs (new folder, nothing existing is overwritten):
    {FULL_TISSUE_DIR}/{sample_type}/mae_permutation_control_{radius_size}_until_{end_radius}/
        Leap{id}_permutation_summary.csv   one row per permutation (+ one observed row):
                                           mean MAE per ring, tissue-wise r, nucleus-wise r summary
        Leap{id}_mae_rings_shuffled_example.csv
                                           per-nucleus shuffled MAE for the first permutation
                                           (same layout as the published per-nucleus columns)
"""

import os
import gc
import argparse

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import config.const as const
from flim_analysis.spatial_analysis.calculate_mae_radii import calculate_ring_mae_batched
from flim_analysis.feature_extraction.extract_features import calculate_neighbors_features


# ----------------------------------------------------------------------------------------
# Local settings (kept here on purpose; config/ is frozen)
# ----------------------------------------------------------------------------------------

DEFAULT_INPUT_PATH = os.path.join(const.FULL_TISSUE_DIR, "core", "FLIM_features_full_tissue_with_mae.csv")
IDENTIFIER_COLUMNS = ["leap_ID", "nucleus_label", "X coordinate", "Y coordinate", "lifetime_mean"]


# ----------------------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------------------

def load_leap_nuclei(input_path, leap_id, radii, chunksize=500000):
    """
    Read one core's nuclei (and the published MAE columns, if present) from a full-tissue CSV.

    Parameters
    ----------
    input_path : str
        Full-tissue CSV with one row per nucleus.
    leap_id : str
        Zero-padded LEAP ID (e.g. '015').
    radii : list of int
        Outer radii of the rings; matching ``mae_radius_{r}`` columns are loaded for validation.
    chunksize : int
        Rows per chunk when streaming the CSV.

    Returns
    -------
    pd.DataFrame
        Nuclei of this core, in the original file order.
    """
    available_columns = pd.read_csv(input_path, nrows=0).columns.tolist()
    published_mae_columns = [f"mae_radius_{r}" for r in radii if f"mae_radius_{r}" in available_columns]
    columns_to_read = IDENTIFIER_COLUMNS + (["category"] if "category" in available_columns else []) + published_mae_columns

    leap_chunks = []
    for chunk in pd.read_csv(input_path, usecols=columns_to_read, dtype={"leap_ID": str}, chunksize=chunksize):
        chunk["leap_ID"] = chunk["leap_ID"].astype(str).str.strip().str.zfill(3)
        leap_chunk = chunk.loc[chunk["leap_ID"] == leap_id]
        if not leap_chunk.empty:
            leap_chunks.append(leap_chunk.copy())

    if not leap_chunks:
        raise ValueError(f"No nuclei were found for leap_ID {leap_id} in {input_path}")

    leap_df = pd.concat(leap_chunks, ignore_index=True)
    for column in ["X coordinate", "Y coordinate", "lifetime_mean"]:
        leap_df[column] = pd.to_numeric(leap_df[column], errors="raise")

    return leap_df


# ----------------------------------------------------------------------------------------
# Ring construction (coordinates only, built once per core)
# ----------------------------------------------------------------------------------------

def build_ring_neighbors(coordinates, radii, radius_size):
    """
    Build the neighbour list of every ring for every nucleus, in a flat (CSR-like) layout.

    A neighbour j of nucleus i belongs to ring r when r - radius_size < d_ij <= r, which is
    the same set as ``radius_neighbors(r) \\ radius_neighbors(r - radius_size)`` used in the
    published code.

    Parameters
    ----------
    coordinates : np.ndarray, shape (n_nuclei, 2)
        X/Y coordinates in pixels.
    radii : list of int
        Ring outer radii, equally spaced by ``radius_size``.
    radius_size : int
        Ring width in pixels.

    Returns
    -------
    dict
        radius -> (center_index, neighbor_index, ring_counts), all int arrays.
        ``center_index``/``neighbor_index`` list every (i, j) pair of the ring;
        ``ring_counts[i]`` is the number of neighbours of nucleus i in that ring.
    """
    n_nuclei = len(coordinates)
    max_radius = max(radii)

    nbrs = NearestNeighbors(radius=max_radius, algorithm="auto").fit(coordinates)
    distances, indices = nbrs.radius_neighbors(coordinates, max_radius, return_distance=True)

    counts = np.fromiter((len(idx) for idx in indices), dtype=np.int64, count=n_nuclei)
    center_index = np.repeat(np.arange(n_nuclei, dtype=np.int32), counts)
    neighbor_index = np.concatenate(indices).astype(np.int32, copy=False)
    pair_distance = np.concatenate(distances)
    del distances, indices
    gc.collect()

    not_self = neighbor_index != center_index
    center_index, neighbor_index, pair_distance = center_index[not_self], neighbor_index[not_self], pair_distance[not_self]

    rings = {}
    for outer_radius in radii:
        inner_radius = outer_radius - radius_size
        in_ring = (pair_distance > inner_radius) & (pair_distance <= outer_radius)
        ring_center = center_index[in_ring]
        rings[outer_radius] = (ring_center, neighbor_index[in_ring], np.bincount(ring_center, minlength=n_nuclei))

    del center_index, neighbor_index, pair_distance
    gc.collect()
    return rings


# ----------------------------------------------------------------------------------------
# MAE and correlations
# ----------------------------------------------------------------------------------------

def ring_mae(lifetime_values, rings, radii):
    """
    Mean absolute lifetime difference between each nucleus and its ring neighbours.

    Parameters
    ----------
    lifetime_values : np.ndarray, shape (n_nuclei,)
        Lifetime per nucleus (original or permuted).
    rings : dict
        Output of ``build_ring_neighbors``.
    radii : list of int
        Ring outer radii (column order of the output).

    Returns
    -------
    np.ndarray, shape (n_nuclei, n_radii)
        MAE per nucleus per ring; empty rings are 0, as in the published file.
    """
    n_nuclei = len(lifetime_values)
    mae = np.zeros((n_nuclei, len(radii)), dtype=np.float64)

    for column, outer_radius in enumerate(radii):
        ring_center, ring_neighbor, ring_counts = rings[outer_radius]
        abs_diff = np.abs(lifetime_values[ring_neighbor] - lifetime_values[ring_center])
        sums = np.bincount(ring_center, weights=abs_diff, minlength=n_nuclei)
        non_empty = ring_counts > 0
        mae[non_empty, column] = sums[non_empty] / ring_counts[non_empty]

    return mae


def nuclei_wise_correlations(mae, radii):
    """
    Pearson r between radius and MAE for every nucleus (vectorised ``np.corrcoef`` per row).

    Nuclei with constant MAE across rings get NaN, like ``np.corrcoef`` in the published notebook.
    """
    radii_centered = np.asarray(radii, dtype=float) - np.mean(radii)
    mae_centered = mae - mae.mean(axis=1, keepdims=True)
    numerator = mae_centered @ radii_centered
    denominator = np.sqrt((mae_centered ** 2).sum(axis=1) * (radii_centered ** 2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        return numerator / denominator


def summarize(mae, radii, permutation_id, is_observed):
    """
    One summary row for a single run (observed or one permutation).

    Uses the published definition only: an empty ring counts as MAE = 0 (as in
    FLIM_features_full_tissue_with_mae.csv), and every nucleus is included.
    Besides Pearson r (scale-free, so a nearly flat curve can still give a high r), the
    effect size is stored as the linear slope (MAE per px) and MAE(last ring) - MAE(first ring).

    Parameters
    ----------
    mae : np.ndarray, shape (n_nuclei, n_radii)
    radii : list of int
    permutation_id : int
        -1 for the observed (un-permuted) data.
    is_observed : bool
    """
    radii_array = np.asarray(radii, dtype=float)
    mean_curve = mae.mean(axis=0)
    nuclei_corr = nuclei_wise_correlations(mae, radii)

    row = {"permutation_id": permutation_id, "is_observed": is_observed}
    row.update({f"mean_mae_radius_{r}": value for r, value in zip(radii, mean_curve)})
    row["tissue_wise_correlation"] = np.corrcoef(radii_array, mean_curve)[0, 1]
    row["tissue_wise_slope"] = np.polyfit(radii_array, mean_curve, 1)[0]
    row["tissue_wise_delta_mae"] = mean_curve[-1] - mean_curve[0]
    row["nuclei_wise_correlation_mean"] = np.nanmean(nuclei_corr)
    row["nuclei_wise_correlation_median"] = np.nanmedian(nuclei_corr)
    row["nuclei_wise_correlation_nan_count"] = int(np.isnan(nuclei_corr).sum())
    row["n_nuclei"] = len(mae)
    return row


# ----------------------------------------------------------------------------------------
# Validation against the published MAE values / existing implementation
# ----------------------------------------------------------------------------------------

def validate_observed(leap_df, observed_mae, radii, radius_size, crop_size=1500):
    """
    Check that the un-permuted MAE reproduces (1) the published ``mae_radius_*`` columns and
    (2) the existing ``calculate_ring_mae_batched`` implementation.

    Check (2) runs the existing function on a square crop around the core's centre (it is
    slow on a full core). Only nuclei at least ``max(radii)`` px from the crop border are
    compared, because their rings lie fully inside the crop.
    """
    published_columns = [f"mae_radius_{r}" for r in radii]
    if all(column in leap_df.columns for column in published_columns):
        published = leap_df[published_columns].to_numpy(dtype=float)
        max_diff = np.nanmax(np.abs(published - observed_mae))
        print(f"[validate] max |observed - published mae_radius_*| = {max_diff:.2e}", flush=True)
    else:
        print("[validate] published mae_radius_* columns not in input; skipping that check", flush=True)

    x, y = leap_df["X coordinate"].to_numpy(), leap_df["Y coordinate"].to_numpy()
    cx, cy = np.median(x), np.median(y)
    half = crop_size / 2
    in_crop = (np.abs(x - cx) <= half) & (np.abs(y - cy) <= half)
    crop_df = leap_df.loc[in_crop, ["X coordinate", "Y coordinate", "lifetime_mean"]].reset_index(drop=True)
    crop_rows = np.flatnonzero(in_crop)
    interior = ((np.abs(crop_df["X coordinate"] - cx) <= half - max(radii)) &
                (np.abs(crop_df["Y coordinate"] - cy) <= half - max(radii))).to_numpy()

    if interior.sum() == 0:
        print("[validate] no interior nuclei in crop; skipping existing-function check", flush=True)
        return

    max_diff = 0.0
    inner_indices = calculate_neighbors_features(crop_df, radii[0] - radius_size)
    for column, outer_radius in enumerate(radii):
        outer_indices = calculate_neighbors_features(crop_df, outer_radius)
        reference = calculate_ring_mae_batched(crop_df, inner_indices, outer_indices)
        reference = np.nan_to_num(reference, nan=0.0)
        diff = np.abs(reference[interior] - observed_mae[crop_rows[interior], column])
        max_diff = max(max_diff, float(diff.max()))
        inner_indices = outer_indices
    print(f"[validate] max |observed - calculate_ring_mae_batched| on {interior.sum()} interior nuclei = {max_diff:.2e}", flush=True)


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------

def main(sample_type, leap_id, input_path, end_radius, radius_size, n_permutations, validate=True):
    leap_id = str(leap_id).strip().zfill(3)
    radii = list(range(radius_size, end_radius + 1, radius_size))

    output_directory = os.path.join(const.FULL_TISSUE_DIR, sample_type, f"mae_permutation_control_{radius_size}_until_{end_radius}")
    summary_path = os.path.join(output_directory, f"Leap{leap_id}_permutation_summary.csv")
    example_path = os.path.join(output_directory, f"Leap{leap_id}_mae_rings_shuffled_example.csv")
    os.makedirs(output_directory, exist_ok=True)

    if os.path.isfile(summary_path):
        print(f"Output already exists, skipping leap {leap_id}: {summary_path}", flush=True)
        return

    print(f"Leap {leap_id} | radii {radii} | {n_permutations} permutations", flush=True)
    leap_df = load_leap_nuclei(input_path, leap_id, radii)
    print(f"Loaded {len(leap_df)} nuclei", flush=True)

    coordinates = leap_df[["X coordinate", "Y coordinate"]].to_numpy(dtype=np.float64)
    lifetime_values = leap_df["lifetime_mean"].to_numpy(dtype=np.float64)

    rings = build_ring_neighbors(coordinates, radii, radius_size)
    print("Built rings: " + ", ".join(f"{r}px={len(rings[r][0])} pairs" for r in radii), flush=True)

    observed_mae = ring_mae(lifetime_values, rings, radii)
    if validate:
        validate_observed(leap_df, observed_mae, radii, radius_size)

    summary_rows = [summarize(observed_mae, radii, permutation_id=-1, is_observed=True)]
    del observed_mae

    # Reproducible, core-specific stream of permutations
    rng = np.random.default_rng([const.PRIMARY_SEED, int(leap_id)])

    for permutation_id in range(n_permutations):
        shuffled_lifetime = rng.permutation(lifetime_values)
        shuffled_mae = ring_mae(shuffled_lifetime, rings, radii)
        summary_rows.append(summarize(shuffled_mae, radii, permutation_id=permutation_id, is_observed=False))

        if permutation_id == 0:
            example_df = leap_df[[c for c in IDENTIFIER_COLUMNS + ["category"] if c in leap_df.columns]].copy()
            example_df["lifetime_mean_shuffled"] = shuffled_lifetime
            for column, r in enumerate(radii):
                example_df[f"mae_radius_{r}"] = shuffled_mae[:, column]
            example_df.to_csv(example_path, index=False)
            del example_df

        if (permutation_id + 1) % 50 == 0:
            print(f"  permutation {permutation_id + 1}/{n_permutations}", flush=True)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.insert(0, "leap_ID", leap_id)
    if "category" in leap_df.columns:
        summary_df.insert(1, "category", leap_df["category"].iloc[0])
    summary_df.to_csv(summary_path, index=False)

    for column in ["tissue_wise_correlation", "tissue_wise_slope", "nuclei_wise_correlation_mean"]:
        observed_value = summary_df.loc[summary_df["is_observed"], column].iloc[0]
        null_values = summary_df.loc[~summary_df["is_observed"], column]
        print(f"{column}: observed={observed_value:.4g} | permuted mean={null_values.mean():.4g}, "
              f"95th pct={null_values.quantile(0.95):.4g}", flush=True)
    print(f"Saved: {summary_path}", flush=True)
    print(f"Saved: {example_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Within-core lifetime permutation control for ring MAE vs distance.")
    parser.add_argument("--sample-type", default="core", choices=["core", "resection"])
    parser.add_argument("--leap-id", required=True)
    parser.add_argument("--input-path", default=DEFAULT_INPUT_PATH, help="Full-tissue CSV (one row per nucleus)")
    parser.add_argument("--end-radius", type=int, default=120)
    parser.add_argument("--radius-size", type=int, default=20)
    parser.add_argument("--n-permutations", type=int, default=1000)
    parser.add_argument("--no-validate", action="store_true", help="Skip the check against published MAE values")
    args = parser.parse_args()

    main(args.sample_type, args.leap_id, args.input_path, args.end_radius, args.radius_size,
         args.n_permutations, validate=not args.no_validate)
