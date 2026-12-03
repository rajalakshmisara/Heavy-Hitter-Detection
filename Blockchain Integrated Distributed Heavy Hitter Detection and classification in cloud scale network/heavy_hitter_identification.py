
import os
import sqlite3
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION
# ==========================================

DB_PATH = "results/traffic_aggregation.db"
RESULTS_DIR = "results"
GRAPHS_DIR = "graphs"

THRESHOLD_PERCENT = 1.0

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(GRAPHS_DIR, exist_ok=True)

# ==========================================
# LOAD AGGREGATED DATA
# ==========================================

print("\n========== HEAVY HITTER IDENTIFICATION ==========")

if not os.path.exists(DB_PATH):
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

conn = sqlite3.connect(DB_PATH)

source = pd.read_sql_query(
    'SELECT "window", ip, total_bytes, total_packets, total_flows '
    'FROM source_traffic',
    conn
)

destination = pd.read_sql_query(
    'SELECT "window", ip, total_bytes, total_packets, total_flows '
    'FROM destination_traffic',
    conn
)

overall = pd.read_sql_query(
    'SELECT "window", total_bytes, total_packets, total_flows '
    'FROM overall_traffic',
    conn
)

conn.close()

print("Source records:", len(source))
print("Destination records:", len(destination))
print("Time windows:", len(overall))

# ==========================================
# IDENTIFY HEAVY HITTERS
# ==========================================

def identify_heavy_hitters(traffic, overall_data, traffic_type):

    merged = traffic.merge(
        overall_data[["window", "total_bytes"]],
        on="window",
        how="left",
        suffixes=("", "_overall")
    )

    merged.rename(
        columns={"total_bytes_overall": "window_total_bytes"},
        inplace=True
    )

    merged["traffic_share_percent"] = (
        merged["total_bytes"] /
        merged["window_total_bytes"].replace(0, pd.NA)
    ) * 100

    merged["is_heavy_hitter"] = (
        merged["traffic_share_percent"] >= THRESHOLD_PERCENT
    )

    candidates = merged[
        merged["is_heavy_hitter"]
    ].copy()

    # Save per-window analysis
    merged.to_csv(
        f"{RESULTS_DIR}/{traffic_type}_traffic_share.csv",
        index=False
    )

    candidates.to_csv(
        f"{RESULTS_DIR}/{traffic_type}_heavy_hitter_candidates.csv",
        index=False
    )

    # Summarize candidate IPs
    summary = (
        candidates.groupby("ip")
        .agg(
            total_bytes=("total_bytes", "sum"),
            total_packets=("total_packets", "sum"),
            total_flows=("total_flows", "sum"),
            heavy_hitter_windows=("window", "nunique"),
            average_share_percent=("traffic_share_percent", "mean"),
            maximum_share_percent=("traffic_share_percent", "max")
        )
        .reset_index()
        .sort_values("total_bytes", ascending=False)
    )

    summary.to_csv(
        f"{RESULTS_DIR}/{traffic_type}_heavy_hitter_summary.csv",
        index=False
    )

    print(f"\n========== {traffic_type.upper()} HEAVY HITTERS ==========")
    print("Candidate IPs:", len(summary))
    print(summary.head(10).to_string(index=False))

    return merged, candidates, summary


source_all, source_candidates, source_summary = (
    identify_heavy_hitters(source, overall, "source")
)

destination_all, destination_candidates, destination_summary = (
    identify_heavy_hitters(destination, overall, "destination")
)

# ==========================================
# GRAPH 1: TOP SOURCE HEAVY HITTERS
# ==========================================

def plot_top_heavy_hitters(data, title, filename):

    top = data.head(20).sort_values("total_bytes")

    if top.empty:
        print("No candidates available for:", title)
        return

    plt.figure(figsize=(12, 7))
    plt.barh(top["ip"], top["total_bytes"])
    plt.xlabel("Total Bytes")
    plt.ylabel("IP Address")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(f"{GRAPHS_DIR}/{filename}", dpi=200)
    plt.close()


plot_top_heavy_hitters(
    source_summary,
    "Top 20 Source Heavy Hitter Candidates",
    "07_top_source_heavy_hitters.png"
)

# ==========================================
# GRAPH 2: TOP DESTINATION HEAVY HITTERS
# ==========================================

plot_top_heavy_hitters(
    destination_summary,
    "Top 20 Destination Heavy Hitter Candidates",
    "08_top_destination_heavy_hitters.png"
)

# ==========================================
# GRAPH 3: HEAVY HITTER COUNT PER TIME WINDOW
# ==========================================

def plot_window_counts(candidates, title, filename):

    counts = (
        candidates.groupby("window")["ip"]
        .nunique()
        .reset_index(name="heavy_hitter_count")
    )

    if counts.empty:
        print("No time-window candidates for:", title)
        return

    counts["window"] = pd.to_datetime(
        counts["window"], errors="coerce"
    )
    counts = counts.dropna(subset=["window"]).sort_values("window")

    plt.figure(figsize=(14, 6))
    plt.plot(
        counts["window"],
        counts["heavy_hitter_count"],
        marker="o",
        markersize=3
    )
    plt.xlabel("Time")
    plt.ylabel("Number of Heavy Hitter IPs")
    plt.title(title)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{GRAPHS_DIR}/{filename}", dpi=200)
    plt.close()


plot_window_counts(
    source_candidates,
    "Source Heavy Hitter Count per Second",
    "09_source_heavy_hitter_time_series.png"
)

plot_window_counts(
    destination_candidates,
    "Destination Heavy Hitter Count per Second",
    "10_destination_heavy_hitter_time_series.png"
)

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n========== FINAL IDENTIFICATION SUMMARY ==========")
print("Threshold:", THRESHOLD_PERCENT, "%")

print(
    "Source Heavy Hitter Candidate IPs:",
    len(source_summary)
)

print(
    "Destination Heavy Hitter Candidate IPs:",
    len(destination_summary)
)

print(
    "Source Candidate Records:",
    len(source_candidates)
)

print(
    "Destination Candidate Records:",
    len(destination_candidates)
)

print("\n========== GENERATED GRAPHS ==========")
print("07_top_source_heavy_hitters.png")
print("08_top_destination_heavy_hitters.png")
print("09_source_heavy_hitter_time_series.png")
print("10_destination_heavy_hitter_time_series.png")

print("\n========== GENERATED CSV FILES ==========")
print("source_traffic_share.csv")
print("destination_traffic_share.csv")
print("source_heavy_hitter_candidates.csv")
print("destination_heavy_hitter_candidates.csv")
print("source_heavy_hitter_summary.csv")
print("destination_heavy_hitter_summary.csv")

print("\nHEAVY HITTER IDENTIFICATION COMPLETED!")
