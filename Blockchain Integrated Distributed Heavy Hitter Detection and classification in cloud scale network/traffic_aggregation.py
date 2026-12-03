
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import sqlite3
import os

# ==============================================
# HEAVY HITTER DETECTION
# TRAFFIC AGGREGATION AND VISUALIZATION
# ==============================================

FILE_PATH = "dataset/raw/ceos2_eth3.csv"

CHUNK_SIZE = 100000
TIME_WINDOW = "1s"

RESULT_DIR = "results"
GRAPH_DIR = "graphs"

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

DB_PATH = os.path.join(RESULT_DIR, "traffic_aggregation.db")

# Start fresh for reproducible aggregation
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError("Dataset not found!")

conn = sqlite3.connect(DB_PATH)

# ==============================================
# DATABASE TABLES
# ==============================================

conn.execute("""
CREATE TABLE source_traffic (
    window TEXT,
    ip TEXT,
    total_bytes INTEGER,
    total_packets INTEGER,
    total_flows INTEGER,
    PRIMARY KEY(window, ip)
)
""")

conn.execute("""
CREATE TABLE destination_traffic (
    window TEXT,
    ip TEXT,
    total_bytes INTEGER,
    total_packets INTEGER,
    total_flows INTEGER,
    PRIMARY KEY(window, ip)
)
""")

conn.execute("""
CREATE TABLE overall_traffic (
    window TEXT PRIMARY KEY,
    total_bytes INTEGER,
    total_packets INTEGER,
    total_flows INTEGER
)
""")

conn.commit()

# ==============================================
# SQL INSERT FUNCTIONS
# ==============================================

UPSERT_SQL = """
INSERT INTO {table}
(window, ip, total_bytes, total_packets, total_flows)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(window, ip) DO UPDATE SET
total_bytes = total_bytes + excluded.total_bytes,
total_packets = total_packets + excluded.total_packets,
total_flows = total_flows + excluded.total_flows
"""

def save_ip_aggregation(data, table):

    records = [
        (
            str(row.window),
            str(row.ip),
            int(row.total_bytes),
            int(row.total_packets),
            int(row.total_flows)
        )
        for row in data.itertuples(index=False)
    ]

    conn.executemany(
        UPSERT_SQL.format(table=table),
        records
    )


# ==============================================
# MAIN TRAFFIC AGGREGATION
# ==============================================

print("=" * 65)
print("       HEAVY HITTER TRAFFIC AGGREGATION")
print("=" * 65)

total_rows = 0
invalid_timestamps = 0

for chunk_number, chunk in enumerate(
    pd.read_csv(FILE_PATH, chunksize=CHUNK_SIZE),
    start=1
):

    total_rows += len(chunk)

    # Convert timestamp
    timestamps = pd.to_datetime(
        chunk["firstSeen"],
        errors="coerce"
    )

    invalid_timestamps += int(timestamps.isna().sum())

    chunk = chunk.loc[timestamps.notna()].copy()
    chunk["window"] = timestamps[timestamps.notna()].dt.floor(
        TIME_WINDOW
    ).astype(str)

    # Ensure numeric traffic features
    for col in ["bytes", "packets", "flows"]:
        chunk[col] = pd.to_numeric(
            chunk[col], errors="coerce"
        ).fillna(0)

    # ------------------------------------------
    # 1. SOURCE IP AGGREGATION
    # ------------------------------------------

    source_group = (
        chunk.groupby(["window", "srcAddr"], as_index=False)
        .agg(
            total_bytes=("bytes", "sum"),
            total_packets=("packets", "sum"),
            total_flows=("flows", "sum")
        )
        .rename(columns={"srcAddr": "ip"})
    )

    save_ip_aggregation(source_group, "source_traffic")

    # ------------------------------------------
    # 2. DESTINATION IP AGGREGATION
    # ------------------------------------------

    destination_group = (
        chunk.groupby(["window", "dstAddr"], as_index=False)
        .agg(
            total_bytes=("bytes", "sum"),
            total_packets=("packets", "sum"),
            total_flows=("flows", "sum")
        )
        .rename(columns={"dstAddr": "ip"})
    )

    save_ip_aggregation(
        destination_group,
        "destination_traffic"
    )

    # ------------------------------------------
    # 3. OVERALL TIME-WINDOW TRAFFIC
    # ------------------------------------------

    overall_group = (
        chunk.groupby("window", as_index=False)
        .agg(
            total_bytes=("bytes", "sum"),
            total_packets=("packets", "sum"),
            total_flows=("flows", "sum")
        )
    )

    overall_records = [
        (
            str(row.window),
            int(row.total_bytes),
            int(row.total_packets),
            int(row.total_flows)
        )
        for row in overall_group.itertuples(index=False)
    ]

    conn.executemany("""
        INSERT INTO overall_traffic
        VALUES (?, ?, ?, ?)
        ON CONFLICT(window) DO UPDATE SET
        total_bytes = total_bytes + excluded.total_bytes,
        total_packets = total_packets + excluded.total_packets,
        total_flows = total_flows + excluded.total_flows
    """, overall_records)

    conn.commit()

    print(
        f"Chunk {chunk_number} completed | "
        f"Rows processed: {total_rows:,}"
    )


# ==============================================
# FINAL AGGREGATED DATA
# ==============================================

print("\n========== AGGREGATION COMPLETED ==========")

source_totals = pd.read_sql_query("""
SELECT
    ip,
    SUM(total_bytes) AS total_bytes,
    SUM(total_packets) AS total_packets,
    SUM(total_flows) AS total_flows
FROM source_traffic
GROUP BY ip
ORDER BY total_bytes DESC
""", conn)

destination_totals = pd.read_sql_query("""
SELECT
    ip,
    SUM(total_bytes) AS total_bytes,
    SUM(total_packets) AS total_packets,
    SUM(total_flows) AS total_flows
FROM destination_traffic
GROUP BY ip
ORDER BY total_bytes DESC
""", conn)

overall = pd.read_sql_query("""
SELECT *
FROM overall_traffic
ORDER BY window
""", conn)

overall["window"] = pd.to_datetime(overall["window"])

# ==============================================
# CALCULATE ONE-SECOND TRAFFIC RATES
# ==============================================

# Each window is exactly one second.
# Therefore bytes and packets in each bucket
# represent observed bytes/second and packets/second.

overall["bytes_per_second"] = overall["total_bytes"]
overall["packets_per_second"] = overall["total_packets"]

# ==============================================
# SAVE CSV RESULTS
# ==============================================

source_totals.to_csv(
    f"{RESULT_DIR}/source_ip_aggregation.csv",
    index=False
)

destination_totals.to_csv(
    f"{RESULT_DIR}/destination_ip_aggregation.csv",
    index=False
)

overall.to_csv(
    f"{RESULT_DIR}/time_window_aggregation.csv",
    index=False
)

source_totals.head(20).to_csv(
    f"{RESULT_DIR}/top_20_source_heavy_hitters.csv",
    index=False
)

destination_totals.head(20).to_csv(
    f"{RESULT_DIR}/top_20_destination_heavy_hitters.csv",
    index=False
)

# ==============================================
# DISPLAY SUMMARY
# ==============================================

print("\n========== TRAFFIC SUMMARY ==========")

print(f"Total Input Rows: {total_rows:,}")
print(f"Invalid Timestamps: {invalid_timestamps:,}")

print(
    f"Unique Source IPs: {len(source_totals):,}"
)

print(
    f"Unique Destination IPs: {len(destination_totals):,}"
)

print(
    f"Time Windows: {len(overall):,}"
)

print("\n========== TOP 10 SOURCE IPs ==========")
print(source_totals.head(10).to_string(index=False))

print("\n========== TOP 10 DESTINATION IPs ==========")
print(destination_totals.head(10).to_string(index=False))


# ==============================================
# MATPLOTLIB GRAPH FUNCTIONS
# ==============================================

def plot_top_traffic(data, value_column, title, xlabel, filename):

    top = data.nlargest(20, value_column).sort_values(
        value_column, ascending=True
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(top["ip"], top[value_column])

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("IP Address")

    ax.grid(axis="x", alpha=0.3)
    ax.ticklabel_format(
        axis="x", style="plain", useOffset=False
    )

    fig.tight_layout()

    fig.savefig(
        f"{GRAPH_DIR}/{filename}",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==============================================
# GRAPH 1 - TOP SOURCE IP BY BYTES
# ==============================================

plot_top_traffic(
    source_totals,
    "total_bytes",
    "Top 20 Source IPs by Total Bytes",
    "Total Bytes",
    "01_top_source_bytes.png"
)

# ==============================================
# GRAPH 2 - TOP DESTINATION IP BY BYTES
# ==============================================

plot_top_traffic(
    destination_totals,
    "total_bytes",
    "Top 20 Destination IPs by Total Bytes",
    "Total Bytes",
    "02_top_destination_bytes.png"
)

# ==============================================
# GRAPH 3 - TOP SOURCE IP BY PACKETS
# ==============================================

plot_top_traffic(
    source_totals,
    "total_packets",
    "Top 20 Source IPs by Total Packets",
    "Total Packets",
    "03_top_source_packets.png"
)

# ==============================================
# GRAPH 4 - TOP DESTINATION IP BY PACKETS
# ==============================================

plot_top_traffic(
    destination_totals,
    "total_packets",
    "Top 20 Destination IPs by Total Packets",
    "Total Packets",
    "04_top_destination_packets.png"
)

# ==============================================
# GRAPH 5 - BYTES PER SECOND
# ==============================================

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    overall["window"],
    overall["bytes_per_second"],
    linewidth=1
)

ax.set_title(
    "Network Traffic Volume - Bytes per Second",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Time")
ax.set_ylabel("Bytes per Second")
ax.grid(alpha=0.3)

fig.autofmt_xdate()
fig.tight_layout()

fig.savefig(
    f"{GRAPH_DIR}/05_bytes_per_second.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

# ==============================================
# GRAPH 6 - PACKETS PER SECOND
# ==============================================

fig, ax = plt.subplots(figsize=(14, 6))

ax.plot(
    overall["window"],
    overall["packets_per_second"],
    linewidth=1
)

ax.set_title(
    "Network Traffic Volume - Packets per Second",
    fontsize=14,
    fontweight="bold"
)

ax.set_xlabel("Time")
ax.set_ylabel("Packets per Second")
ax.grid(alpha=0.3)

fig.autofmt_xdate()
fig.tight_layout()

fig.savefig(
    f"{GRAPH_DIR}/06_packets_per_second.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

# ==============================================
# FINAL OUTPUT
# ==============================================

print("\n========== GRAPHS GENERATED ==========")

for file in sorted(os.listdir(GRAPH_DIR)):
    print(file)

print("\n========== RESULTS SAVED ==========")

for file in sorted(os.listdir(RESULT_DIR)):
    print(file)

conn.close()

print("\nTRAFFIC AGGREGATION COMPLETED SUCCESSFULLY!")
