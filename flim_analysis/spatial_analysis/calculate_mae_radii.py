import os
import gc
import argparse
import numpy as np
import pandas as pd

from tqdm.auto import tqdm

import config.const as const
from flim_analysis.feature_extraction.extract_features import calculate_neighbors_features


def calculate_ring_mae_batched(df, inner_indices, outer_indices, batch_size=1000):
    lifetime_values = df["lifetime_mean"].to_numpy(dtype=np.float32, copy=False)
    mae_values = np.full(len(df), np.nan, dtype=np.float32)

    for batch_start in range(0, len(df), batch_size):
        batch_end = min(batch_start + batch_size, len(df))

        for nucleus_index in range(batch_start, batch_end):
            ring_neighbors = np.setdiff1d(outer_indices[nucleus_index], inner_indices[nucleus_index], assume_unique=True)
            ring_neighbors = ring_neighbors[ring_neighbors != nucleus_index]

            if ring_neighbors.size > 0:
                mae_values[nucleus_index] = np.mean(np.abs(lifetime_values[ring_neighbors] - lifetime_values[nucleus_index]), dtype=np.float32)

        gc.collect()

    return mae_values


def get_radius(column_name):
    try:
        return int(column_name.split("_")[-1])
    except ValueError:
        return None


def main(sample_type, leap_id, input_path, start_radius, end_radius, radius_size, batch_size=1000, chunksize=100000):
    leap_id = str(leap_id).strip().zfill(3)


    available_columns = pd.read_csv(input_path, nrows=0).columns.tolist()
    identifier_columns = ["leap_ID", "nucleus_label", "X coordinate", "Y coordinate", "lifetime_mean"]

    if "category" in available_columns:
        identifier_columns.append("category")

    available_mae_columns = [col for col in available_columns if col.startswith("mae_radius_") and get_radius(col) is not None]
    available_mae_columns = sorted(available_mae_columns, key=get_radius)
    available_radii = [get_radius(col) for col in available_mae_columns]

    usable_mae_columns = [col for col in available_mae_columns if get_radius(col) <= end_radius]
    usable_radii = [get_radius(col) for col in usable_mae_columns]

    reuse_existing = False

    if len(usable_radii) >= 2:
        existing_differences = np.diff(usable_radii)
        reuse_existing = bool(np.all(existing_differences == radius_size))

    if reuse_existing:
        effective_start_radius = max(usable_radii)
        columns_to_read = identifier_columns + usable_mae_columns
        print(f"Existing MAE columns match radius size {radius_size}", flush=True)
        print(f"Reusing radii: {usable_radii}", flush=True)
        print(f"Continuing from radius {effective_start_radius}", flush=True)
    else:
        effective_start_radius = start_radius
        columns_to_read = identifier_columns
        usable_mae_columns = []
        usable_radii = []
        print(f"No compatible existing MAE columns were found for radius size {radius_size}", flush=True)
        print(f"Creating a new DataFrame starting from radius {effective_start_radius}", flush=True)

    if effective_start_radius > end_radius:
        raise ValueError(f"Starting radius {effective_start_radius} is greater than end radius {end_radius}")

    if effective_start_radius < end_radius and (end_radius - effective_start_radius) % radius_size != 0:
        raise ValueError(f"The range from {effective_start_radius} to {end_radius} must be divisible by radius size {radius_size}")

    output_folder = f"mae_rings_{radius_size}_until_{end_radius}"
    output_directory = os.path.join(const.FULL_TISSUE_DIR, sample_type, output_folder)
    output_name = f"Leap{leap_id}_mae_rings_{radius_size}_until_{end_radius}.csv"
    output_path = os.path.join(output_directory, output_name)

    os.makedirs(output_directory, exist_ok=True)

    if os.path.isfile(output_path):
        print(f"Output file already exists, skipping leap {leap_id}: {output_path}", flush=True)
        return

    print(f"Processing leap {leap_id}", flush=True)
    print(f"Input: {input_path}", flush=True)
    print(f"Output: {output_path}", flush=True)
    print(f"End radius: {end_radius}", flush=True)
    print(f"Radius size: {radius_size}", flush=True)

    leap_chunks = []

    for chunk in pd.read_csv(input_path, usecols=columns_to_read, dtype={"leap_ID": str}, chunksize=chunksize):
        chunk["leap_ID"] = chunk["leap_ID"].astype(str).str.strip().str.zfill(3)
        leap_chunk = chunk.loc[chunk["leap_ID"] == leap_id].copy()

        if not leap_chunk.empty:
            leap_chunks.append(leap_chunk)

        del chunk
        gc.collect()

    if not leap_chunks:
        raise ValueError(f"No nuclei were found for leap_ID {leap_id} in {input_path}")

    processed_df = pd.concat(leap_chunks, ignore_index=True)

    del leap_chunks
    gc.collect()

    processed_df["X coordinate"] = pd.to_numeric(processed_df["X coordinate"], errors="raise").astype(np.float32)
    processed_df["Y coordinate"] = pd.to_numeric(processed_df["Y coordinate"], errors="raise").astype(np.float32)
    processed_df["lifetime_mean"] = pd.to_numeric(processed_df["lifetime_mean"], errors="raise").astype(np.float32)

    print(f"Extracted {len(processed_df)} nuclei for leap_ID {leap_id}", flush=True)

    new_radii = list(range(effective_start_radius + radius_size, end_radius + 1, radius_size))

    print(f"New radii to calculate: {new_radii}", flush=True)

    if new_radii:
        inner_indices = calculate_neighbors_features(processed_df, effective_start_radius)

        for outer_radius in tqdm(new_radii, desc=f"Leap {leap_id}"):
            print(f"Calculating radius {outer_radius}", flush=True)

            outer_indices = calculate_neighbors_features(processed_df, outer_radius)
            processed_df[f"mae_radius_{outer_radius}"] = calculate_ring_mae_batched(processed_df, inner_indices, outer_indices, batch_size=batch_size)

            del inner_indices
            inner_indices = outer_indices
            gc.collect()

        del inner_indices
        gc.collect()
    else:
        print(f"All requested radii already exist through radius {end_radius}", flush=True)

    all_mae_columns = sorted([col for col in processed_df.columns if col.startswith("mae_radius_") and get_radius(col) <= end_radius], key=get_radius)
    processed_df[all_mae_columns] = processed_df[all_mae_columns].fillna(0)
    columns_to_save = identifier_columns + all_mae_columns

    processed_df[columns_to_save].to_csv(output_path, index=False)

    print(f"Saved: {output_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-type", default="core", choices=["core", "resection"])
    parser.add_argument("--leap-id", required=True)
    parser.add_argument("--input-path", required=True, help="Full-tissue CSV or an existing per-leap MAE CSV")
    parser.add_argument("--start-radius", type=int, default=0, help="Starting radius when no compatible existing MAE columns are found")
    parser.add_argument("--end-radius", type=int, required=True)
    parser.add_argument("--radius-size", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--chunksize", type=int, default=100000)
    args = parser.parse_args()

    main(args.sample_type, args.leap_id, args.input_path, args.start_radius, args.end_radius, args.radius_size, args.batch_size, args.chunksize)