import re
import sqlite3
import time
import uuid
from io import BytesIO
from pathlib import Path

import pandas as pd

UPLOAD_DIR = Path("uploads")
MAX_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_ROWS = 200_000
MAX_COLS = 60
KEEP_SECONDS = 24 * 3600  # purani uploads 24 ghante baad delete


def _clean(name, fallback: str) -> str:
    name = re.sub(r"\W+", "_", str(name).strip().lower()).strip("_")
    if not name:
        name = fallback
    if name[0].isdigit():
        name = "c_" + name
    return name


def _cleanup_old():
    if not UPLOAD_DIR.exists():
        return
    now = time.time()
    for f in UPLOAD_DIR.glob("*.db"):
        if now - f.stat().st_mtime > KEEP_SECONDS:
            f.unlink(missing_ok=True)


def csv_to_db(filename: str, data: bytes) -> dict:
    """CSV bytes ko naye chhote SQLite file mein save karta hai. Galat input par ValueError."""
    if not filename.lower().endswith(".csv"):
        raise ValueError("Sirf .csv file allowed hai.")
    if len(data) > MAX_BYTES:
        raise ValueError("File 10 MB se badi hai.")

    df = None
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(BytesIO(data), encoding=enc, nrows=MAX_ROWS + 1)
            break
        except UnicodeDecodeError:
            continue
        except Exception:
            raise ValueError("CSV padh nahi paya. Check karo ki file sahi CSV hai.")

    if df is None or df.empty:
        raise ValueError("CSV khaali hai.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"CSV mein {MAX_ROWS:,} se zyada rows hain.")
    if df.shape[1] > MAX_COLS:
        raise ValueError(f"CSV mein {MAX_COLS} se zyada columns hain.")

    # column names saaf karo (SQL mein safe), duplicate ho to number lagao
    cols, seen = [], {}
    for i, c in enumerate(df.columns):
        base = _clean(c, f"col_{i}")
        seen[base] = seen.get(base, 0) + 1
        cols.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    df.columns = cols

    table = _clean(Path(filename).stem, "data")
    dataset_id = uuid.uuid4().hex

    UPLOAD_DIR.mkdir(exist_ok=True)
    _cleanup_old()
    conn = sqlite3.connect(UPLOAD_DIR / f"{dataset_id}.db")
    try:
        df.to_sql(table, conn, index=False)
    finally:
        conn.close()

    return {
        "dataset_id": dataset_id,
        "table": table,
        "rows": int(len(df)),
        "columns": [{"name": c, "type": str(t)} for c, t in df.dtypes.items()],
    }
HEX32 = re.compile(r"^[0-9a-f]{32}$")


def db_path_for(dataset_id: str) -> str:
    """dataset_id ko safe tarike se file path mein badalta hai."""
    if not HEX32.match(dataset_id or ""):
        raise ValueError("Galat dataset id.")
    p = UPLOAD_DIR / f"{dataset_id}.db"
    if not p.exists():
        raise ValueError("Ye upload expire ho gaya hai. File dobara upload karo.")
    return str(p)