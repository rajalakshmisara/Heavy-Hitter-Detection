
import pandas as pd
import os
import sqlite3

# ==========================================
# HEAVY HITTER DETECTION
# DATASET QUALITY ANALYSIS
# ==========================================

FILE_PATH = "dataset/raw/ceos2_eth3.csv"
CHUNK_SIZE = 100000
OUTPUT_DIR = "results"

os.makedirs(OUTPUT_DIR, exist_ok=True)

DB_PATH = os.path.join(OUTPUT_DIR, "ip_analysis_temp.db")

print("=" * 65)
print("          DATASET QUALITY ANALYSIS")
print("=" * 65)

if not os.path.exists(FILE_PATH):
    raise FileNotFoundError("Dataset file not found!")

# Disk-based database for memory-efficient unique IP counting
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS source_ips (
    ip TEXT PRIMARY KEY,
    count INTEGER NOT NULL
)
""")

cursor.execute("""
CREATE TABLE IF NOT EXISTS destination_ips (
    ip TEXT PRIMARY KEY,
    count INTEGER NOT NULL
)
""")

conn.commit()

total_rows = 0
duplicate_rows = 0
missing_values = {}
protocol_counts = {}

min_timestamp = None
max_timestamp = None
invalid_timestamps = 0

top_bytes = pd.DataFrame()
top_packets = pd.DataFrame()

print("\nStarting chunk-based analysis...\n")

try:
    for chunk_number, chunk in enumerate(
        pd.read_csv(FILE_PATH, chunksize=CHUNK_SIZE),
        start=1
    ):

        total_rows += len(chunk)

        # 1. Missing values
        missing = chunk.isnull().sum()

        for col, count in missing.items():
            missing_values[col] = (
                missing_values.get(col, 0) + int(count)
            )

        # 2. Duplicate rows within each chunk
        duplicate_rows += int(chunk.duplicated().sum())

        # 3. Source IP occurrence counts
        src_counts = chunk["srcAddr"].value_counts()

        cursor.executemany("""
            INSERT INTO source_ips (ip, count)
            VALUES (?, ?)
            ON CONFLICT(ip) DO UPDATE SET
            count = count + excluded.count
        """, [
            (str(ip), int(count))
            for ip, count in src_counts.items()
        ])

        # 4. Destination IP occurrence counts
        dst_counts = chunk["dstAddr"].value_counts()

        cursor.executemany("""
            INSERT INTO destination_ips (ip, count)
            VALUES (?, ?)
            ON CONFLICT(ip) DO UPDATE SET
            count = count + excluded.count
        """, [
            (str(ip), int(count))
            for ip, count in dst_counts.items()
        ])

        # 5. Protocol distribution
        for protocol, count in chunk["proto"].value_counts().items():
            protocol_counts[protocol] = (
                protocol_counts.get(protocol, 0) + int(count)
            )

        # 6. Timestamp range
        timestamps = pd.to_datetime(
            chunk["firstSeen"],
            errors="coerce"
        )

        invalid_timestamps += int(timestamps.isna().sum())

        valid_timestamps = timestamps.dropna()

        if not valid_timestamps.empty:

            chunk_min = valid_timestamps.min()
            chunk_max = valid_timestamps.max()

            if min_timestamp is None or chunk_min < min_timestamp:
                min_timestamp = chunk_min

            if max_timestamp is None or chunk_max > max_timestamp:
                max_timestamp = chunk_max

        # 7. Top 20 highest byte-volume flows
        top_bytes = pd.concat([
            top_bytes,
            chunk.nlargest(20, "bytes")
        ]).nlargest(20, "bytes").reset_index(drop=True)

        # 8. Top 20 highest packet-volume flows
        top_packets = pd.concat([
            top_packets,
            chunk.nlargest(20, "packets")
        ]).nlargest(20, "packets").reset_index(drop=True)

        conn.commit()

        print(
            f"Chunk {chunk_number} completed | "
            f"Rows processed: {total_rows:,}"
        )

    # ======================================
    # FINAL ANALYSIS
    # ======================================

    print("\n" + "=" * 65)
    print("                FINAL RESULTS")
    print("=" * 65)

    print(f"\nTotal Records: {total_rows:,}")
    print(f"Total Columns: 10")
    print(f"Within-chunk Duplicate Rows: {duplicate_rows:,}")

    print("\n========== MISSING VALUES ==========")

    for col, count in missing_values.items():
        print(f"{col}: {count:,}")

    print("\n========== UNIQUE IP COUNTS ==========")

    cursor.execute("SELECT COUNT(*) FROM source_ips")
    unique_sources = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM destination_ips")
    unique_destinations = cursor.fetchone()[0]

    print(f"Unique Source IPs: {unique_sources:,}")
    print(f"Unique Destination IPs: {unique_destinations:,}")

    print("\n========== TOP 20 SOURCE IPs ==========")

    cursor.execute("""
        SELECT ip, count FROM source_ips
        ORDER BY count DESC LIMIT 20
    """)

    for ip, count in cursor.fetchall():
        print(f"{ip}: {count:,}")

    print("\n========== TOP 20 DESTINATION IPs ==========")

    cursor.execute("""
        SELECT ip, count FROM destination_ips
        ORDER BY count DESC LIMIT 20
    """)

    for ip, count in cursor.fetchall():
        print(f"{ip}: {count:,}")

    print("\n========== PROTOCOL DISTRIBUTION ==========")

    for protocol, count in sorted(protocol_counts.items()):
        print(f"Protocol {protocol}: {count:,}")

    print("\n========== TIMESTAMP RANGE ==========")

    print(f"Start Time: {min_timestamp}")
    print(f"End Time: {max_timestamp}")
    print(f"Invalid Timestamps: {invalid_timestamps:,}")

    # Save top traffic records
    top_bytes.to_csv(
        os.path.join(OUTPUT_DIR, "top_20_bytes.csv"),
        index=False
    )

    top_packets.to_csv(
        os.path.join(OUTPUT_DIR, "top_20_packets.csv"),
        index=False
    )

    # Save protocol distribution
    pd.DataFrame(
        list(protocol_counts.items()),
        columns=["Protocol", "Count"]
    ).to_csv(
        os.path.join(OUTPUT_DIR, "protocol_distribution.csv"),
        index=False
    )

    print("\n========== OUTPUT FILES SAVED ==========")
    print("results/top_20_bytes.csv")
    print("results/top_20_packets.csv")
    print("results/protocol_distribution.csv")

    print("\nDATASET QUALITY ANALYSIS COMPLETED!")

finally:
    conn.close()

