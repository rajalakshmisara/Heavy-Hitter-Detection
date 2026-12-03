
import pandas as pd
import os

# ==========================================
# HEAVY HITTER DETECTION
# DATASET INSPECTION
# ==========================================

FILE_PATH = "dataset/raw/ceos2_eth3.csv"
CHUNK_SIZE = 100000

print("=" * 60)
print("       HEAVY HITTER DATASET INSPECTION")
print("=" * 60)

# 1. Check dataset existence
if not os.path.exists(FILE_PATH):
    print("ERROR: Dataset file not found!")
    raise SystemExit

print("\nDataset found successfully!")

# 2. File information
file_size = os.path.getsize(FILE_PATH) / (1024 ** 3)

print(f"File Size: {file_size:.2f} GB")

# 3. Read column names
columns = pd.read_csv(FILE_PATH, nrows=0).columns.tolist()

print("\n========== DATASET COLUMNS ==========")
for col in columns:
    print(col)

# 4. Dataset inspection using chunks
total_rows = 0
missing_values = None
duplicate_count = 0
feature_min = {}
feature_max = {}
feature_sum = {}
numeric_count = {}
class_protocol = {}

print("\n========== PROCESSING DATA ==========")

for chunk in pd.read_csv(FILE_PATH, chunksize=CHUNK_SIZE):

    total_rows += len(chunk)

    if missing_values is None:
        missing_values = chunk.isnull().sum()
    else:
        missing_values += chunk.isnull().sum()

    duplicate_count += int(chunk.duplicated().sum())

    numeric_cols = chunk.select_dtypes(
        include="number"
    ).columns

    for col in numeric_cols:

        values = chunk[col].dropna()

        if len(values) == 0:
            continue

        feature_min[col] = min(
            feature_min.get(col, values.min()),
            values.min()
        )

        feature_max[col] = max(
            feature_max.get(col, values.max()),
            values.max()
        )

        feature_sum[col] = (
            feature_sum.get(col, 0) + values.sum()
        )

        numeric_count[col] = (
            numeric_count.get(col, 0) + len(values)
        )

    if "proto" in chunk.columns:
        counts = chunk["proto"].value_counts()

        for protocol, count in counts.items():
            class_protocol[protocol] = (
                class_protocol.get(protocol, 0) + int(count)
            )

    print(f"Processed rows: {total_rows:,}")

# 5. Final results
print("\n" + "=" * 60)
print("             INSPECTION RESULTS")
print("=" * 60)

print(f"\nTotal Rows: {total_rows:,}")
print(f"Total Columns: {len(columns)}")
print(f"Duplicate Rows Within Chunks: {duplicate_count:,}")

print("\n========== MISSING VALUES ==========")
print(missing_values)

print("\n========== NUMERIC FEATURE SUMMARY ==========")

for col in numeric_count:

    mean_value = (
        feature_sum[col] / numeric_count[col]
    )

    print(f"\nFeature: {col}")
    print(f"Minimum: {feature_min[col]}")
    print(f"Maximum: {feature_max[col]}")
    print(f"Mean: {mean_value:.4f}")

print("\n========== PROTOCOL DISTRIBUTION ==========")

for protocol, count in sorted(class_protocol.items()):
    print(f"Protocol {protocol}: {count:,}")

print("\n========== LABEL INFORMATION ==========")

if "label" in columns:
    print("Label column found.")
else:
    print("No label column found.")
    print("Ground-truth labeling must be investigated.")

print("\n========== INSPECTION COMPLETED ==========")
