 # utils.py
import pandas as pd
import os
import csv

HISTORY_CSV = "history.csv"

def append_history(row: dict):
    """Append a row to the CSV, quoting all fields to handle commas."""
    file_exists = os.path.exists(HISTORY_CSV)
    with open(HISTORY_CSV, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys(), quoting=csv.QUOTE_ALL)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def load_history():
    """Load history CSV safely, skip malformed rows."""
    if os.path.exists(HISTORY_CSV):
        try:
            return pd.read_csv(HISTORY_CSV, on_bad_lines='skip')
        except Exception as e:
            print("Error reading history:", e)
            # Return empty dataframe with expected columns
            return pd.DataFrame(columns=["timestamp", "filename", "model", "caption_en",
                                         "caption_translated", "lang", "runtime"])
    return pd.DataFrame(columns=["timestamp", "filename", "model", "caption_en",
                                 "caption_translated", "lang", "runtime"])
