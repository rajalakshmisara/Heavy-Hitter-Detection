
import os
import ipaddress
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================

SOURCE_FILE = "results/source_heavy_hitter_candidates.csv"
DESTINATION_FILE = "results/destination_heavy_hitter_candidates.csv"

RESULTS_DIR = "results"
GRAPHS_DIR = "graphs"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)

print("\n========== LABEL MAPPING ANALYSIS STARTED ==========")

# ==========================================
# CHECK FILES
# ==========================================

for file in [SOURCE_FILE, DESTINATION_FILE]:
    if not os.path.exists(file):
        raise FileNotFoundError(f"Missing file: {file}")

# ==========================================
# LOAD CANDIDATE DATA
# ==========================================

source_df = pd.read_csv(SOURCE_FILE)
destination_df = pd.read_csv(DESTINATION_FILE)

required_columns = [
    "ip",
    "total_bytes",
    "total_packets",
    "total_flows",
    "traffic_share_percent"
]

for name, df in [
    ("Source", source_df),
    ("Destination", destination_df)
]:
    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} file missing columns: {missing}"
        )

# ==========================================
# IP ADDRESS CLASSIFICATION
# ==========================================

def get_ip_type(ip):

    try:
        address = ipaddress.ip_address(str(ip).strip())

        if address.is_private:
            return "Private"

        if address.is_global:
            return "Public"

        return "Special"

    except ValueError:
        return "Invalid"


# ==========================================
# COMBINE IP INFORMATION
# ==========================================

source_df["role"] = "Source"
destination_df["role"] = "Destination"

combined = pd.concat(
    [source_df, destination_df],
    ignore_index=True
)

combined["ip"] = combined["ip"].astype(str)

combined["ip_type"] = combined["ip"].apply(
    get_ip_type
)

# ==========================================
# UNIQUE IP ANALYSIS
# ==========================================

ip_summary = combined.groupby("ip").agg(
    total_candidate_records=("ip", "size"),
    total_bytes=("total_bytes", "sum"),
    total_packets=("total_packets", "sum"),
    total_flows=("total_flows", "sum"),
    maximum_traffic_share=("traffic_share_percent", "max"),
    roles=("role", lambda x: ", ".join(sorted(set(x))))
).reset_index()

ip_types = combined[
    ["ip", "ip_type"]
].drop_duplicates("ip")

ip_summary = ip_summary.merge(
    ip_types,
    on="ip",
    how="left"
)

ip_summary = ip_summary.sort_values(
    "total_bytes",
    ascending=False
)

# ==========================================
# CREATE MAPPING TEMPLATE
# ==========================================

mapping = ip_summary.copy()

mapping["traffic_class"] = ""
mapping["evidence_source"] = ""
mapping["verification_status"] = "Pending"

mapping.to_csv(
    os.path.join(
        RESULTS_DIR,
        "traffic_class_mapping_template.csv"
    ),
    index=False
)

# ==========================================
# SAVE IP ANALYSIS
# ==========================================

ip_summary.to_csv(
    os.path.join(
        RESULTS_DIR,
        "combined_ip_mapping_analysis.csv"
    ),
    index=False
)

# ==========================================
# IP TYPE SUMMARY
# ==========================================

ip_type_summary = (
    ip_summary.groupby("ip_type")
    .size()
    .reset_index(name="unique_ip_count")
)

ip_type_summary.to_csv(
    os.path.join(
        RESULTS_DIR,
        "ip_type_distribution.csv"
    ),
    index=False
)

# ==========================================
# GRAPH 1: TOP IP ADDRESSES
# ==========================================

top_ips = ip_summary.nlargest(
    15,
    "total_bytes"
)

plt.figure(figsize=(12, 7))

plt.barh(
    top_ips["ip"],
    top_ips["total_bytes"]
)

plt.xlabel("Total Candidate Traffic Bytes")
plt.ylabel("IP Address")
plt.title("Top 15 IP Addresses - Mapping Analysis")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    os.path.join(
        GRAPHS_DIR,
        "17_top_ips_mapping_analysis.png"
    ),
    dpi=200
)

plt.close()

# ==========================================
# GRAPH 2: PRIVATE / PUBLIC IP DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 6))

plt.bar(
    ip_type_summary["ip_type"],
    ip_type_summary["unique_ip_count"]
)

plt.xlabel("IP Address Type")
plt.ylabel("Number of Unique IPs")
plt.title("Private and Public IP Distribution")

plt.tight_layout()

plt.savefig(
    os.path.join(
        GRAPHS_DIR,
        "18_ip_type_distribution.png"
    ),
    dpi=200
)

plt.close()

# ==========================================
# GRAPH 3: SOURCE / DESTINATION RECORDS
# ==========================================

role_summary = combined.groupby(
    "role"
).size().reset_index(name="records")

plt.figure(figsize=(8, 6))

plt.bar(
    role_summary["role"],
    role_summary["records"]
)

plt.xlabel("Traffic Role")
plt.ylabel("Candidate Records")
plt.title("Source and Destination Candidate Records")

plt.tight_layout()

plt.savefig(
    os.path.join(
        GRAPHS_DIR,
        "19_source_destination_records.png"
    ),
    dpi=200
)

plt.close()

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n========== LABEL MAPPING SUMMARY ==========")

print("Source Candidate Records:", len(source_df))
print("Destination Candidate Records:", len(destination_df))
print("Combined Candidate Records:", len(combined))
print("Unique IP Addresses:", len(ip_summary))

print("\n========== IP TYPE SUMMARY ==========")

print(ip_type_summary.to_string(index=False))

print("\n========== TOP 10 IP ADDRESSES ==========")

print(
    ip_summary[
        [
            "ip",
            "total_candidate_records",
            "total_bytes",
            "ip_type",
            "roles"
        ]
    ].head(10).to_string(index=False)
)

print("\n========== GENERATED CSV FILES ==========")

print("combined_ip_mapping_analysis.csv")
print("traffic_class_mapping_template.csv")
print("ip_type_distribution.csv")

print("\n========== GENERATED GRAPHS ==========")

print("17_top_ips_mapping_analysis.png")
print("18_ip_type_distribution.png")
print("19_source_destination_records.png")

print("\nLABEL MAPPING ANALYSIS COMPLETED!")
print("NOTE: IP type is NOT a benign/malicious label.")
