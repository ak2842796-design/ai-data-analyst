import sqlite3
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")
DB_PATH = "olist.db"

conn = sqlite3.connect(DB_PATH)

for csv in sorted(DATA_DIR.glob("*.csv")):
    # olist_orders_dataset.csv -> orders
    name = csv.stem.replace("olist_", "").replace("_dataset", "")
    df = pd.read_csv(csv)
    df.to_sql(name, conn, if_exists="replace", index=False)
    print(f"{name}: {len(df)} rows")

conn.close()
print("Done")