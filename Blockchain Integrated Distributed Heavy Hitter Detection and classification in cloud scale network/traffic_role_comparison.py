
import os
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

print("\n========== TRAFFIC ROLE COMPARISON STARTED ==========")

# ==========================================
# LOAD DATA
# ==========================================

source = pd.read_csv(SOURCE_FILE)
destination = pd.read_csv(DESTINATION_FILE)

source["ip"] = source["ip"].astype(str)
destination["ip"] = destination["ip"].astype(str)

# ==========================================
# AGGREGATE BY IP
# ==========================================

source_summary = source.groupby("ip").agg(
    source_bytes=("total_bytes", "sum"),
    source_packets=("total_packets", "sum"),
    source_records=("ip", "size")
).reset_index()

destination_summary = destination.groupby("ip").agg(
    destination_bytes=("total_bytes", "sum"),
    destination_packets=("total_packets", "sum"),
    destination_records=("ip", "size")
).reset_index()

# ==========================================
# MERGE SOURCE AND DESTINATION
# ==========================================

comparison = pd.merge(
    source_summary,
    destination_summary,
    on="ip",
    how="outer"
).fillna(0)

comparison["total_bytes"] = (
    comparison["source_bytes"] +
    comparison["destination_bytes"]
)

comparison["role"] = "Common"

comparison.loc[
    (comparison["source_records"] > 0) &
    (comparison["destination_records"] == 0),
    "role"
] = "Source Only"

comparison.loc[
    (comparison["source_records"] == 0) &
    (comparison["destination_records"] > 0),
    "role"
] = "Destination Only"

comparison = comparison.sort_values(
    "total_bytes",
    ascending=False
)

# ==========================================
# SAVE COMPARISON
# ==========================================

comparison.to_csv(
    os.path.join(RESULTS_DIR, "traffic_role_comparison.csv"),
    index=False
)

# ==========================================
# ROLE SUMMARY
# ==========================================

role_summary = comparison.groupby("role").agg(
    unique_ips=("ip", "count"),
    total_bytes=("total_bytes", "sum")
).reset_index()

role_summary.to_csv(
    os.path.join(RESULTS_DIR, "traffic_role_summary.csv"),
    index=False
)

# ==========================================
# GRAPH 1: TOP COMMON IP TRAFFIC
# ==========================================

top_ips = comparison.nlargest(15, "total_bytes")

plt.figure(figsize=(12, 7))

plt.barh(
    top_ips["ip"],
    top_ips["source_bytes"],
    label="Source Traffic"
)

plt.barh(
    top_ips["ip"],
    top_ips["destination_bytes"],
    left=top_ips["source_bytes"],
    label="Destination Traffic"
)

plt.xlabel("Total Bytes")
plt.ylabel("IP Address")
plt.title("Source vs Destination Traffic Comparison")
plt.legend()
plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPHS_DIR, "20_source_destination_comparison.png"),
    dpi=200
)

plt.close()

# ==========================================
# GRAPH 2: IP ROLE DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 6))

plt.bar(
    role_summary["role"],
    role_summary["unique_ips"]
)

plt.xlabel("IP Role")
plt.ylabel("Number of Unique IPs")
plt.title("Source and Destination IP Role Distribution")

plt.tight_layout()

plt.savefig(
    os.path.join(GRAPHS_DIR, "21_ip_role_distribution.png"),
    dpi=200
)

plt.close()

# ==========================================
# FINAL SUMMARY
# ==========================================

common_ips = set(source["ip"]) & set(destination["ip"])
source_only = set(source["ip"]) - set(destination["ip"])
destination_only = set(destination["ip"]) - set(source["ip"])

print("\n========== COMPARISON SUMMARY ==========")

print("Unique Source IPs:", source["ip"].nunique())
print("Unique Destination IPs:", destination["ip"].nunique())
print("Common IPs:", len(common_ips))
print("Source Only IPs:", len(source_only))
print("Destination Only IPs:", len(destination_only))

print("\n========== TOP 10 IPs ==========")

print(
    comparison[
        ["ip", "source_bytes", "destination_bytes", "role"]
    ].head(10).to_string(index=False)
)

print("\n========== GENERATED FILES ==========")

print("traffic_role_comparison.csv")
print("traffic_role_summary.csv")
print("20_source_destination_comparison.png")
print("21_ip_role_distribution.png")

print("\nTRAFFIC ROLE COMPARISON COMPLETED!")
