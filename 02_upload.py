"""Step 2 — Export the SQLite history to CSV and upload it into HDFS."""

import sqlite3
import subprocess

import pandas as pd

from config import CSV_EXPORT_DIR, DB, banner

HDFS_COMMANDS = [
    "docker exec namenode hdfs dfs -mkdir -p /user/flights/raw/arrivals",
    "docker exec namenode hdfs dfs -mkdir -p /user/flights/clean/arrivals",
    "docker exec namenode hdfs dfs -mkdir -p /user/flights/streaming",
    "docker exec namenode hdfs dfs -mkdir -p /user/flights/results",
    "docker exec namenode hdfs dfs -put -f /csv_export/arrivals_raw.csv "
    "/user/flights/raw/arrivals/",
    "docker exec namenode hdfs dfs -ls /user/flights",
]


def export_csv():
    CSV_EXPORT_DIR.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB)
    df = pd.read_sql("SELECT * FROM arrivals", conn)
    conn.close()

    target = CSV_EXPORT_DIR / "arrivals_raw.csv"
    df.to_csv(target, index=False)
    print(f"\nExported {len(df):,} records to {target}")


def upload_to_hdfs():
    print("\nUploading to HDFS...")
    for cmd in HDFS_COMMANDS:
        print(f"  > {cmd}")
        res = subprocess.run(cmd, shell=True, capture_output=True,
                             text=True, timeout=120)
        for line in res.stdout.strip().splitlines():
            if line.strip():
                print(f"      {line}")
        if res.returncode != 0:
            for line in res.stderr.splitlines():
                if line.strip() and "WARN" not in line:
                    print(f"      [error] {line}")


def main():
    banner("02_upload.py — Export CSV + Upload to HDFS")
    export_csv()
    upload_to_hdfs()
    print("\nDone. Next: python 03_etl.py")


if __name__ == "__main__":
    main()
