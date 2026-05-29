import zstandard as zstd # type: ignore
import pandas as pd
import io
import os

# Location of Rhode Island/Mass/Connecticut Coast
LAT_MIN, LAT_MAX = 40.0, 42.5
LON_MIN, LON_MAX = -72.0, -69.5

dates = [
    "2025-01-01",
    "2025-01-02",
    "2025-01-03",
    "2025-01-04",
    "2025-01-05",
]

frames = []

for date in dates:
    filename = f"data/raw/ais-{date}.tgz"
    if not os.path.exists(filename):
        print(f"Skipping {filename} - not found")
        continue

    print(f"Processing {date}...")
    with open(filename, "rb") as f:
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(f)
        df = pd.read_csv(io.TextIOWrapper(reader))

    df_ri = df[
        (df["latitude"] >= LAT_MIN) & (df["latitude"] <= LAT_MAX) &
        (df["longitude"] >= LON_MIN) & (df["longitude"] <= LON_MAX)
    ]
    frames.append(df_ri)
    print(f"  {date}: {len(df_ri)} records")

combined = pd.concat(frames, ignore_index=True)
combined = combined.drop_duplicates()
print(f"\nTotal records: {len(combined)}")
combined.to_csv("data/processed/ais_ri_sample.csv", index=False)
print("Saved to data/processed/ais_ri_sample.csv")