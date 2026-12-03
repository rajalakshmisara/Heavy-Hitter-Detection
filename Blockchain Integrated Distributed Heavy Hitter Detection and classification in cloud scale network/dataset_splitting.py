
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================

INPUT_FILE = "dataset/processed/engineered_features.csv"

OUTPUT_DIR = "dataset/splits"
RESULTS_DIR = "results"
GRAPHS_DIR = "graphs"

CHUNK_SIZE = 100000
RANDOM_STATE = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)

TRAIN_FILE = os.path.join(OUTPUT_DIR, "train.csv")
VALIDATION_FILE = os.path.join(OUTPUT_DIR, "validation.csv")
TEST_FILE = os.path.join(OUTPUT_DIR, "test.csv")

print("\n========== DATASET SPLITTING STARTED ==========")

# ==========================================
# CHECK INPUT FILE
# ==========================================

if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(
        f"Input dataset not found: {INPUT_FILE}"
    )

if not np.isclose(
    TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO,
    1.0
):
    raise ValueError("Split ratios must add up to 1.0")

# ==========================================
# REMOVE OLD OUTPUT FILES
# ==========================================

for file in [
    TRAIN_FILE,
    VALIDATION_FILE,
    TEST_FILE
]:
    if os.path.exists(file):
        os.remove(file)

# ==========================================
# INITIALIZE RANDOM GENERATOR
# ==========================================

rng = np.random.default_rng(RANDOM_STATE)

train_count = 0
validation_count = 0
test_count = 0

total_rows = 0
first_write = True

feature_columns = None

# ==========================================
# CHUNK-BASED DATASET SPLITTING
# ==========================================

for chunk in pd.read_csv(
    INPUT_FILE,
    chunksize=CHUNK_SIZE
):

    total_rows += len(chunk)

    if feature_columns is None:
        feature_columns = chunk.columns.tolist()

    # Generate random values for each record
    random_values = rng.random(len(chunk))

    train_mask = random_values < TRAIN_RATIO

    validation_mask = (
        (random_values >= TRAIN_RATIO) &
        (random_values < TRAIN_RATIO + VALIDATION_RATIO)
    )

    test_mask = (
        random_values >= TRAIN_RATIO + VALIDATION_RATIO
    )

    train_data = chunk.loc[train_mask]
    validation_data = chunk.loc[validation_mask]
    test_data = chunk.loc[test_mask]

    # Save training data
    train_data.to_csv(
        TRAIN_FILE,
        mode="w" if first_write else "a",
        header=first_write,
        index=False
    )

    # Save validation data
    validation_data.to_csv(
        VALIDATION_FILE,
        mode="w" if first_write else "a",
        header=first_write,
        index=False
    )

    # Save testing data
    test_data.to_csv(
        TEST_FILE,
        mode="w" if first_write else "a",
        header=first_write,
        index=False
    )

    train_count += len(train_data)
    validation_count += len(validation_data)
    test_count += len(test_data)

    first_write = False

    print(
        f"Processed: {total_rows:,} records",
        end="\r"
    )

# ==========================================
# SPLIT SUMMARY
# ==========================================

print("\n\n========== DATASET SPLITTING SUMMARY ==========")

print("Total Records:", f"{total_rows:,}")

print(
    f"Training Records: {train_count:,} "
    f"({train_count / total_rows * 100:.2f}%)"
)

print(
    f"Validation Records: {validation_count:,} "
    f"({validation_count / total_rows * 100:.2f}%)"
)

print(
    f"Testing Records: {test_count:,} "
    f"({test_count / total_rows * 100:.2f}%)"
)

print(
    "Total Split Records:",
    f"{train_count + validation_count + test_count:,}"
)

# ==========================================
# SAVE SPLIT SUMMARY CSV
# ==========================================

split_summary = pd.DataFrame({
    "Dataset": [
        "Training",
        "Validation",
        "Testing"
    ],
    "Records": [
        train_count,
        validation_count,
        test_count
    ],
    "Percentage": [
        train_count / total_rows * 100,
        validation_count / total_rows * 100,
        test_count / total_rows * 100
    ]
})

split_summary.to_csv(
    os.path.join(RESULTS_DIR, "dataset_split_summary.csv"),
    index=False
)

# ==========================================
# GRAPH 1: DATASET SPLIT DISTRIBUTION
# ==========================================

plt.figure(figsize=(9, 6))

plt.bar(
    split_summary["Dataset"],
    split_summary["Records"]
)

plt.xlabel("Dataset Category")
plt.ylabel("Number of Records")
plt.title("Training, Validation and Testing Distribution")

for i, value in enumerate(split_summary["Records"]):
    plt.text(
        i,
        value,
        f"{value:,}",
        ha="center",
        va="bottom"
    )

plt.tight_layout()

plt.savefig(
    os.path.join(GRAPHS_DIR, "15_dataset_split_distribution.png"),
    dpi=200
)

plt.close()

# ==========================================
# GRAPH 2: DATASET SPLIT PERCENTAGE
# ==========================================

plt.figure(figsize=(8, 8))

plt.pie(
    split_summary["Records"],
    labels=split_summary["Dataset"],
    autopct="%1.2f%%",
    startangle=90
)

plt.title("Dataset Splitting Percentage")
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPHS_DIR, "16_dataset_split_percentage.png"),
    dpi=200
)

plt.close()

# ==========================================
# VERIFY OUTPUT FILES
# ==========================================

print("\n========== OUTPUT FILE VERIFICATION ==========")

for file in [
    TRAIN_FILE,
    VALIDATION_FILE,
    TEST_FILE
]:

    if os.path.exists(file):
        print(
            os.path.basename(file),
            "- CREATED SUCCESSFULLY"
        )
    else:
        print(
            os.path.basename(file),
            "- NOT FOUND"
        )

# ==========================================
# FINAL STATUS
# ==========================================

print("\n========== GENERATED GRAPHS ==========")

print("15_dataset_split_distribution.png")
print("16_dataset_split_percentage.png")

print("\n========== GENERATED CSV FILES ==========")

print("dataset/splits/train.csv")
print("dataset/splits/validation.csv")
print("dataset/splits/test.csv")
print("results/dataset_split_summary.csv")

print("\nDATASET SPLITTING COMPLETED SUCCESSFULLY!")
