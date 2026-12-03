
import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================

RAW_FILE = "dataset/raw/ceos2_eth3.csv"

SOURCE_HH_FILE = "results/source_heavy_hitter_candidates.csv"
DESTINATION_HH_FILE = "results/destination_heavy_hitter_candidates.csv"

OUTPUT_DIR = "dataset/processed"
RESULTS_DIR = "results"
GRAPHS_DIR = "graphs"

CHUNK_SIZE = 100000

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "engineered_features.csv"
)

print("\n========== FEATURE ENGINEERING STARTED ==========")

if not os.path.exists(RAW_FILE):
    raise FileNotFoundError(RAW_FILE)

# ==========================================
# LOAD HEAVY HITTER IP INFORMATION
# ==========================================

source_hh = set()
destination_hh = set()

if os.path.exists(SOURCE_HH_FILE):

    source_data = pd.read_csv(SOURCE_HH_FILE)

    if "ip" in source_data.columns:
        source_hh = set(source_data["ip"].astype(str))

    elif "srcAddr" in source_data.columns:
        source_hh = set(source_data["srcAddr"].astype(str))

if os.path.exists(DESTINATION_HH_FILE):

    destination_data = pd.read_csv(DESTINATION_HH_FILE)

    if "ip" in destination_data.columns:
        destination_hh = set(
            destination_data["ip"].astype(str)
        )

    elif "dstAddr" in destination_data.columns:
        destination_hh = set(
            destination_data["dstAddr"].astype(str)
        )

print("Source HH IPs:", len(source_hh))
print("Destination HH IPs:", len(destination_hh))

# ==========================================
# FEATURE ENGINEERING
# ==========================================

if os.path.exists(OUTPUT_FILE):
    os.remove(OUTPUT_FILE)

total_rows = 0
feature_columns = None
first_write = True

for chunk in pd.read_csv(
    RAW_FILE,
    chunksize=CHUNK_SIZE
):

    # ------------------------------
    # Numeric conversion
    # ------------------------------

    numeric_columns = [
        "duration",
        "proto",
        "srcPort",
        "dstPort",
        "packets",
        "bytes",
        "flows"
    ]

    for col in numeric_columns:
        chunk[col] = pd.to_numeric(
            chunk[col],
            errors="coerce"
        )

    chunk[numeric_columns] = chunk[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    chunk[numeric_columns] = chunk[numeric_columns].fillna(0)

    # ------------------------------
    # Time features
    # ------------------------------

    timestamps = pd.to_datetime(
        chunk["firstSeen"],
        errors="coerce"
    )

    chunk["hour"] = timestamps.dt.hour.fillna(0)
    chunk["minute"] = timestamps.dt.minute.fillna(0)
    chunk["second"] = timestamps.dt.second.fillna(0)

    # ------------------------------
    # Traffic features
    # ------------------------------

    chunk["bytes_per_packet"] = (
        chunk["bytes"] /
        chunk["packets"].replace(0, np.nan)
    ).fillna(0)

    chunk["packets_per_second"] = (
        chunk["packets"] /
        chunk["duration"].replace(0, np.nan)
    ).fillna(0)

    chunk["bytes_per_second"] = (
        chunk["bytes"] /
        chunk["duration"].replace(0, np.nan)
    ).fillna(0)

    chunk["source_port_is_well_known"] = (
        chunk["srcPort"] < 1024
    ).astype(int)

    chunk["destination_port_is_well_known"] = (
        chunk["dstPort"] < 1024
    ).astype(int)

    # ------------------------------
    # Heavy Hitter candidate flags
    # ------------------------------

    chunk["source_hh_candidate"] = (
        chunk["srcAddr"].astype(str).isin(source_hh)
    ).astype(int)

    chunk["destination_hh_candidate"] = (
        chunk["dstAddr"].astype(str).isin(destination_hh)
    ).astype(int)

    # ------------------------------
    # Protocol features
    # ------------------------------

    chunk["is_icmp"] = (chunk["proto"] == 1).astype(int)
    chunk["is_tcp"] = (chunk["proto"] == 6).astype(int)
    chunk["is_udp"] = (chunk["proto"] == 17).astype(int)

    # ------------------------------
    # IP category features
    # ------------------------------

    chunk["source_ip_private"] = (
        chunk["srcAddr"].astype(str).str.startswith(
            ("10.", "172.", "192.168.")
        )
    ).astype(int)

    chunk["destination_ip_private"] = (
        chunk["dstAddr"].astype(str).str.startswith(
            ("10.", "172.", "192.168.")
        )
    ).astype(int)

    # ------------------------------
    # Select ML features
    # ------------------------------

    features = chunk[
        [
            "duration",
            "proto",
            "srcPort",
            "dstPort",
            "packets",
            "bytes",
            "flows",
            "hour",
            "minute",
            "second",
            "bytes_per_packet",
            "packets_per_second",
            "bytes_per_second",
            "source_port_is_well_known",
            "destination_port_is_well_known",
            "source_hh_candidate",
            "destination_hh_candidate",
            "is_icmp",
            "is_tcp",
            "is_udp",
            "source_ip_private",
            "destination_ip_private"
        ]
    ].copy()

    # Replace invalid values
    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    features = features.clip(
        lower=-1e12,
        upper=1e12
    )

    # ------------------------------
    # Save processed chunk
    # ------------------------------

    features.to_csv(
        OUTPUT_FILE,
        mode="w" if first_write else "a",
        header=first_write,
        index=False
    )

    if first_write:
        feature_columns = features.columns.tolist()
        first_write = False

    total_rows += len(features)

    print(
        f"Processed rows: {total_rows:,}",
        end="\r"
    )

# ==========================================
# FEATURE SUMMARY
# ==========================================

print("\n\n========== FEATURE ENGINEERING SUMMARY ==========")

print("Total Processed Rows:", f"{total_rows:,}")
print("Total Features:", len(feature_columns))

print("\nFeature Columns:")

for col in feature_columns:
    print(col)

print("\nSaved:", OUTPUT_FILE)

# ==========================================
# FEATURE DISTRIBUTION ANALYSIS
# Read a sample to limit RAM use
# ==========================================

sample = pd.read_csv(
    OUTPUT_FILE,
    nrows=50000
)

# ==========================================
# GRAPH 1: FEATURE CORRELATION
# ==========================================

correlation = sample.corr(numeric_only=True)

plt.figure(figsize=(15, 12))

plt.imshow(
    correlation,
    aspect="auto"
)

plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title("Feature Correlation Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPHS_DIR, "14_feature_correlation.png"),
    dpi=200
)

plt.close()

# ==========================================
# GRAPH 2: FEATURE DISTRIBUTION
# ==========================================

selected_features = [
    "duration",
    "packets",
    "bytes",
    "bytes_per_packet",
    "packets_per_second",
    "bytes_per_second"
]

for feature in selected_features:

    plt.figure(figsize=(9, 5))

    plt.hist(
        sample[feature],
        bins=50
    )

    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.title(f"Distribution of {feature}")

    plt.tight_layout()

    safe_name = feature.replace("/", "_")

    plt.savefig(
        os.path.join(
            GRAPHS_DIR,
            f"feature_distribution_{safe_name}.png"
        ),
        dpi=200
    )

    plt.close()

# ==========================================
# FINAL OUTPUT
# ==========================================

print("\n========== GENERATED GRAPHS ==========")

print("14_feature_correlation.png")

for feature in selected_features:
    print(
        f"feature_distribution_{feature.replace('/', '_')}.png"
    )

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
