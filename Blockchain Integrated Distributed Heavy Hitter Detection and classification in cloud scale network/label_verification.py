
import os
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_PATH = "dataset/raw/ceos2_eth3.csv"
RESULTS_DIR = "results"
GRAPHS_DIR = "graphs"

CHUNK_SIZE = 100000

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)

print("\n========== LABEL VERIFICATION STARTED ==========")

# ==========================================
# CHECK DATASET
# ==========================================

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

# ==========================================
# COLUMN ANALYSIS
# ==========================================

first_chunk = pd.read_csv(DATASET_PATH, nrows=5)

columns = first_chunk.columns.tolist()

print("\n========== DATASET COLUMNS ==========")

for col in columns:
    print(col)

possible_label_columns = [
    col for col in columns
    if any(word in col.lower() for word in [
        "label", "class", "attack", "category",
        "malicious", "benign", "scenario", "type"
    ])
]

print("\n========== LABEL COLUMN CHECK ==========")

if possible_label_columns:
    print("Possible label columns found:")
    print(possible_label_columns)
else:
    print("No explicit label column found.")

# ==========================================
# IP AND TRAFFIC ANALYSIS
# ==========================================

source_stats = {}
destination_stats = {}
protocol_stats = {}

total_rows = 0
total_bytes = 0
total_packets = 0

for chunk in pd.read_csv(
    DATASET_PATH,
    chunksize=CHUNK_SIZE
):

    total_rows += len(chunk)

    total_bytes += chunk["bytes"].sum()
    total_packets += chunk["packets"].sum()

    source_group = chunk.groupby("srcAddr").agg(
        total_bytes=("bytes", "sum"),
        total_packets=("packets", "sum"),
        total_flows=("flows", "sum")
    )

    destination_group = chunk.groupby("dstAddr").agg(
        total_bytes=("bytes", "sum"),
        total_packets=("packets", "sum"),
        total_flows=("flows", "sum")
    )

    protocol_group = chunk.groupby("proto").agg(
        total_bytes=("bytes", "sum"),
        total_packets=("packets", "sum"),
        total_flows=("flows", "sum")
    )

    for ip, row in source_group.iterrows():

        if ip not in source_stats:
            source_stats[ip] = [0, 0, 0]

        source_stats[ip][0] += row["total_bytes"]
        source_stats[ip][1] += row["total_packets"]
        source_stats[ip][2] += row["total_flows"]

    for ip, row in destination_group.iterrows():

        if ip not in destination_stats:
            destination_stats[ip] = [0, 0, 0]

        destination_stats[ip][0] += row["total_bytes"]
        destination_stats[ip][1] += row["total_packets"]
        destination_stats[ip][2] += row["total_flows"]

    for proto, row in protocol_group.iterrows():

        if proto not in protocol_stats:
            protocol_stats[proto] = [0, 0, 0]

        protocol_stats[proto][0] += row["total_bytes"]
        protocol_stats[proto][1] += row["total_packets"]
        protocol_stats[proto][2] += row["total_flows"]

    print(f"Processed rows: {total_rows:,}", end="\r")

# ==========================================
# CREATE DATAFRAMES
# ==========================================

source_df = pd.DataFrame.from_dict(
    source_stats,
    orient="index",
    columns=["total_bytes", "total_packets", "total_flows"]
)

source_df.index.name = "ip"
source_df = source_df.reset_index()

destination_df = pd.DataFrame.from_dict(
    destination_stats,
    orient="index",
    columns=["total_bytes", "total_packets", "total_flows"]
)

destination_df.index.name = "ip"
destination_df = destination_df.reset_index()

protocol_df = pd.DataFrame.from_dict(
    protocol_stats,
    orient="index",
    columns=["total_bytes", "total_packets", "total_flows"]
)

protocol_df.index.name = "protocol"
protocol_df = protocol_df.reset_index()

# ==========================================
# SAVE ANALYSIS FILES
# ==========================================

source_df.to_csv(
    os.path.join(RESULTS_DIR, "label_source_ip_analysis.csv"),
    index=False
)

destination_df.to_csv(
    os.path.join(RESULTS_DIR, "label_destination_ip_analysis.csv"),
    index=False
)

protocol_df.to_csv(
    os.path.join(RESULTS_DIR, "label_protocol_analysis.csv"),
    index=False
)

# ==========================================
# SOURCE IP GRAPH
# ==========================================

top_source = source_df.nlargest(15, "total_bytes")

plt.figure(figsize=(12, 7))

plt.barh(
    top_source["ip"].astype(str),
    top_source["total_bytes"]
)

plt.xlabel("Total Bytes")
plt.ylabel("Source IP Address")
plt.title("Top 15 Source IPs - Label Verification")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPHS_DIR, "11_label_source_ip_analysis.png"),
    dpi=200
)

plt.close()

# ==========================================
# DESTINATION IP GRAPH
# ==========================================

top_destination = destination_df.nlargest(
    15, "total_bytes"
)

plt.figure(figsize=(12, 7))

plt.barh(
    top_destination["ip"].astype(str),
    top_destination["total_bytes"]
)

plt.xlabel("Total Bytes")
plt.ylabel("Destination IP Address")
plt.title("Top 15 Destination IPs - Label Verification")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPHS_DIR, "12_label_destination_ip_analysis.png"),
    dpi=200
)

plt.close()

# ==========================================
# PROTOCOL GRAPH
# ==========================================

plt.figure(figsize=(9, 6))

plt.bar(
    protocol_df["protocol"].astype(str),
    protocol_df["total_bytes"]
)

plt.xlabel("Protocol")
plt.ylabel("Total Bytes")
plt.title("Protocol-wise Traffic Distribution")

plt.tight_layout()

plt.savefig(
    os.path.join(GRAPHS_DIR, "13_label_protocol_analysis.png"),
    dpi=200
)

plt.close()

# ==========================================
# FINAL REPORT
# ==========================================

print("\n\n========== LABEL VERIFICATION SUMMARY ==========")

print("Total Dataset Rows:", f"{total_rows:,}")
print("Total Traffic Bytes:", f"{total_bytes:,}")
print("Total Traffic Packets:", f"{total_packets:,}")

print("Unique Source IPs:", len(source_df))
print("Unique Destination IPs:", len(destination_df))
print("Unique Protocols:", len(protocol_df))

print("\nPossible Label Columns:")

if possible_label_columns:
    print(possible_label_columns)
else:
    print("No explicit label column found.")

print("\n========== LABEL VERIFICATION STATUS ==========")

if possible_label_columns:
    print("Potential label metadata detected.")
    print("Further validation of label values is required.")
else:
    print("Explicit labels are not available in this CSV.")
    print("External dataset metadata or traffic-generation")
    print("records are required to verify traffic classes.")

print("\n========== GENERATED GRAPHS ==========")

print("11_label_source_ip_analysis.png")
print("12_label_destination_ip_analysis.png")
print("13_label_protocol_analysis.png")

print("\n========== GENERATED CSV FILES ==========")

print("label_source_ip_analysis.csv")
print("label_destination_ip_analysis.csv")
print("label_protocol_analysis.csv")

print("\nLABEL VERIFICATION COMPLETED!")
