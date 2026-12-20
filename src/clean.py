"""Clean CSE-CIC-IDS2018 day files. Streams each file, so it runs on files larger than RAM.

Steps:
  1  drop repeated header rows, unparseable or non-2018 timestamps, negative Flow Duration
  2  drop identifier columns (20 Feb only) and the 8 features constant across the dataset;
     Dst Port and Timestamp are kept in the output as metadata, NOT as model inputs
  3  +/-inf in Flow Byts/s and Flow Pkts/s -> NaN (imputed later, inside the model pipeline,
     fitted on training data only); Init Fwd/Bwd Win Byts = -1 kept, plus a 0/1 flag column
  4  keep one row per (feature vector, label) -- the earliest -- with dup_count = how many
     rows it stood for; vectors that occur under more than one label are quarantined
  5  AM/PM reconstruction: the files store 12-hour times without AM/PM. Capture ran roughly
     08:00-19:59, so hours 1-7 are PM (+12) and 8-12 are AM/noon. Hours 6-7 are rare
     (~9k of 16M rows) and get ts_ambiguous = 1. Checked against the published attack schedule.
  6  small classes kept as separate labels
  7  row counts after every step -> reports/cleaning/<day>.json

Deduplication is within each day file; duplicates across days are not removed.

Every CSV in a folder:
    python src/clean.py all data/raw data/processed reports/cleaning
One file:
    python src/clean.py run data/raw/<day>.csv data/processed reports/cleaning
In parts (for short-lived shells): plan -> pass1 <i> ... -> decide -> pass2 <i> ... -> finish
    python src/clean.py plan   <csv> <state_dir> [rows_per_part]
    python src/clean.py pass1  <csv> <state_dir> <part>
    python src/clean.py decide <csv> <state_dir>
    python src/clean.py pass2  <csv> <state_dir> <out_dir> <part>
    python src/clean.py finish <csv> <state_dir> <out_dir> <report_dir>
Output: <out_dir>/<day>/part-NN.parquet (read the folder with pandas.read_parquet).
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ID_COLS = ["Flow ID", "Src IP", "Src Port", "Dst IP"]
CONSTANT_COLS = ["Bwd Blk Rate Avg", "Bwd Byts/b Avg", "Bwd PSH Flags", "Bwd Pkts/b Avg",
                 "Bwd URG Flags", "Fwd Blk Rate Avg", "Fwd Byts/b Avg", "Fwd Pkts/b Avg"]
INF_COLS = ["Flow Byts/s", "Flow Pkts/s"]
SENTINEL_COLS = ["Init Fwd Win Byts", "Init Bwd Win Byts"]
TS_FMT = "%d/%m/%Y %H:%M:%S"
CHUNK = 250_000


def day_of(csv):
    return Path(csv).stem.split("_")[0]


def header(csv):
    with open(csv, "rb") as f:
        return f.readline().decode().strip().split(",")


def plan(csv, state, rows_per_part=1_000_000):
    """Byte offsets of every rows_per_part-th line, so each part can be read independently."""
    state = Path(state); state.mkdir(parents=True, exist_ok=True)
    offsets, n, buf = [], 0, 1 << 24
    with open(csv, "rb") as f:
        f.readline()                       # header
        pos = f.tell(); offsets.append(pos)
        while True:
            block = f.read(buf)
            if not block:
                break
            start = 0
            while True:
                i = block.find(b"\n", start)
                if i < 0:
                    break
                n += 1
                if n % rows_per_part == 0:
                    offsets.append(pos + i + 1)
                start = i + 1
            pos += len(block)
    size = Path(csv).stat().st_size
    offsets = [o for o in offsets if o < size]
    parts = [(offsets[k], (offsets[k + 1] if k + 1 < len(offsets) else size)) for k in range(len(offsets))]
    (state / "plan.json").write_text(json.dumps({"columns": header(csv), "lines": n, "parts": parts}))
    print(f"{n} lines, {len(parts)} parts")


def read_part(csv, state, part):
    p = json.loads((Path(state) / "plan.json").read_text())
    a, b = p["parts"][part]
    with open(csv, "rb") as f:
        f.seek(a); raw = f.read(b - a)
    return pd.read_csv(io.BytesIO(raw), header=None, names=p["columns"], dtype=str,
                       chunksize=CHUNK, low_memory=False)


def step1_mask(chunk, counts):
    hdr = chunk["Label"].eq("Label")
    counts["header_rows"] += int(hdr.sum())
    ts = pd.to_datetime(chunk["Timestamp"], format=TS_FMT, errors="coerce")
    bad_ts = ~hdr & (ts.isna() | (ts.dt.year != 2018))
    counts["bad_timestamp_rows"] += int(bad_ts.sum())
    dur = pd.to_numeric(chunk["Flow Duration"], errors="coerce")
    neg = ~hdr & ~bad_ts & (dur < 0)
    counts["negative_duration_rows"] += int(neg.sum())
    return (~(hdr | bad_ts | neg)).to_numpy(), ts


def feat_cols(columns):
    return [c for c in columns if c not in ID_COLS + ["Timestamp", "Label"]]


def pass1(csv, state, part):
    counts = dict(rows=0, header_rows=0, bad_timestamp_rows=0, negative_duration_rows=0)
    H, L, T = [], [], []
    fc = None
    for chunk in read_part(csv, state, part):
        counts["rows"] += len(chunk)
        keep, ts = step1_mask(chunk, counts)
        chunk, ts = chunk.loc[keep], ts.loc[keep]
        fc = fc or feat_cols(chunk.columns)
        X = chunk[fc].apply(pd.to_numeric, errors="coerce")
        # Fingerprint: each row's 78 feature values -> one 64-bit number. Identical rows get
        # identical fingerprints, so 'have I seen this row?' becomes a cheap number comparison.
        # Timestamp and Label are not in X, so the same flow at another time counts as a copy.
        H.append(pd.util.hash_pandas_object(X, index=False).to_numpy())
        L.append(chunk["Label"].to_numpy().astype("S40"))  # bytes: 40 B/row, keeps 8M-row days in RAM
        T.append(ts.to_numpy().astype("datetime64[s]").astype("int64"))
    np.savez(Path(state) / f"p1-{part:02d}.npz", h=np.concatenate(H), l=np.concatenate(L), t=np.concatenate(T))
    (Path(state) / f"p1-{part:02d}.json").write_text(json.dumps(counts))
    print(part, counts)


def _labels(arr):
    cat = pd.Categorical(arr)
    return cat.rename_categories([c.decode() if isinstance(c, bytes) else str(c) for c in cat.categories])


def decide(csv, state):
    state = Path(state)
    nparts = len(json.loads((state / "plan.json").read_text())["parts"])
    zs = [np.load(state / f"p1-{k:02d}.npz") for k in range(nparts)]
    sizes = [len(z["h"]) for z in zs]
    df = pd.DataFrame({"h": np.concatenate([z["h"] for z in zs]),
                       "label": _labels(np.concatenate([z["l"] for z in zs])),
                       "t": np.concatenate([z["t"] for z in zs])})
    del zs
    c = {}
    # Same fingerprint under 2+ labels = contradiction -> quarantined, not kept.
    nlab = df.groupby("h", sort=False)["label"].nunique()
    conflict = df["h"].isin(nlab.index[nlab > 1]).to_numpy()
    c["conflicting_vectors"] = int((nlab > 1).sum())
    c["conflicting_rows_quarantined"] = int(conflict.sum())
    c["conflicting_rows_by_label"] = df.loc[conflict, "label"].value_counts().loc[lambda s: s > 0].to_dict()
    ok = df.loc[~conflict, ["h", "label", "t"]]
    c["rows_before_dedup_by_label"] = ok["label"].value_counts().loc[lambda s: s > 0].to_dict()
    ok = ok.assign(pos=ok.index.to_numpy()).sort_values(["t", "pos"], kind="stable")
    g = ok.groupby(["h", "label"], sort=False, observed=True)["pos"]
    size = g.transform("size").to_numpy()
    first = ~ok.duplicated(["h", "label"]).to_numpy()
    keep_pos, keep_dup = ok["pos"].to_numpy()[first], size[first]
    order = np.argsort(keep_pos)
    keep_pos, keep_dup = keep_pos[order], keep_dup[order]
    c["duplicate_rows_removed"] = int(len(ok) - len(keep_pos))
    c["rows_kept"] = int(len(keep_pos))
    c["rows_kept_by_label"] = df["label"].iloc[keep_pos].value_counts().loc[lambda s: s > 0].to_dict()
    bounds = np.cumsum([0] + sizes)
    np.savez(state / "keep.npz", pos=keep_pos, dup=keep_dup, bounds=bounds)
    (state / "decide.json").write_text(json.dumps({k: (v if not isinstance(v, dict) else {str(a): int(b) for a, b in v.items()}) for k, v in c.items()}))
    print({k: v for k, v in c.items() if not isinstance(v, dict)})


def pass2(csv, state, out_dir, part):
    state, day = Path(state), day_of(csv)
    k = np.load(state / "keep.npz")
    lo, hi = k["bounds"][part], k["bounds"][part + 1]
    sel = (k["pos"] >= lo) & (k["pos"] < hi)
    pos, dup = k["pos"][sel] - lo, k["dup"][sel]
    out = Path(out_dir) / day; out.mkdir(parents=True, exist_ok=True)
    writer, base, hours = None, 0, {}
    dummy = dict(header_rows=0, bad_timestamp_rows=0, negative_duration_rows=0)
    for chunk in read_part(csv, state, part):
        keep, ts = step1_mask(chunk, dummy)
        chunk, ts = chunk.loc[keep], ts.loc[keep]
        n = len(chunk)
        idx = np.arange(base, base + n); base += n
        m = np.isin(idx, pos, assume_unique=True)
        if not m.any():
            continue
        chunk, ts, idx = chunk.loc[m], ts.loc[m], idx[m]
        d = dup[np.searchsorted(pos, idx)]
        fc = [c for c in feat_cols(chunk.columns) if c not in CONSTANT_COLS + ["Dst Port"]]
        X = chunk[fc].apply(pd.to_numeric, errors="coerce").astype("float64")
        for col in INF_COLS:
            X[col] = X[col].replace([np.inf, -np.inf], np.nan)
        for col in SENTINEL_COLS:
            X[col + " missing"] = (X[col] == -1).astype("int8")
        X = X.astype({col: "float32" for col in fc})
        h = ts.dt.hour
        # AM/PM fix: capture ran ~08:00-20:00, so hours 1-7 must be afternoon -> add 12 h.
        fixed = ts + pd.to_timedelta(np.where((h >= 1) & (h <= 7), 12, 0), unit="h")
        for hh, v in fixed.dt.hour.value_counts().items():
            hours[int(hh)] = hours.get(int(hh), 0) + int(v)
        meta = pd.DataFrame({"Day": day, "Timestamp": fixed.to_numpy(),
                             "ts_ambiguous": h.isin([6, 7]).astype("int8").to_numpy(),
                             "Dst Port": pd.to_numeric(chunk["Dst Port"]).astype("int32").to_numpy(),
                             "dup_count": d.astype("int32"), "Label": chunk["Label"].to_numpy()})
        t = pa.Table.from_pandas(pd.concat([meta, X.reset_index(drop=True)], axis=1), preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out / f"part-{part:02d}.parquet", t.schema, compression="zstd")
        writer.write_table(t)
    if writer:
        writer.close()
    (state / f"p2-{part:02d}.json").write_text(json.dumps({"rows_written": int(len(pos)), "hours": hours}))
    print(part, len(pos))


def finish(csv, state, out_dir, rep_dir):
    state, day = Path(state), day_of(csv)
    nparts = len(json.loads((state / "plan.json").read_text())["parts"])
    c = dict(day=day, file=Path(csv).name, rows_in_file=0, header_rows=0, bad_timestamp_rows=0, negative_duration_rows=0)
    for k in range(nparts):
        p = json.loads((state / f"p1-{k:02d}.json").read_text())
        c["rows_in_file"] += p["rows"]
        for key in ("header_rows", "bad_timestamp_rows", "negative_duration_rows"):
            c[key] += p[key]
    c["rows_after_step1"] = c["rows_in_file"] - c["header_rows"] - c["bad_timestamp_rows"] - c["negative_duration_rows"]
    c.update(json.loads((state / "decide.json").read_text()))
    hours, written = {}, 0
    for k in range(nparts):
        p = json.loads((state / f"p2-{k:02d}.json").read_text())
        written += p["rows_written"]
        for hh, v in p["hours"].items():
            hours[hh] = hours.get(hh, 0) + v
    assert written == c["rows_kept"], (written, c["rows_kept"])
    c["clock_hours_after_ampm_fix"] = dict(sorted(hours.items(), key=lambda x: int(x[0])))
    Path(rep_dir).mkdir(parents=True, exist_ok=True)
    (Path(rep_dir) / f"{day}.json").write_text(json.dumps(c, indent=2))
    print({k: v for k, v in c.items() if not isinstance(v, dict)})


def run(csv, out_dir, rep_dir, state=None):
    state = state or Path(out_dir) / f".state-{day_of(csv)}"
    plan(csv, state)
    n = len(json.loads((Path(state) / "plan.json").read_text())["parts"])
    for k in range(n):
        pass1(csv, state, k)
    decide(csv, state)
    for k in range(n):
        pass2(csv, state, out_dir, k)
    finish(csv, state, out_dir, rep_dir)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "all":
        files = sorted(Path(a[0]).glob("*.csv"))
        if not files:
            sys.exit(f"no CSV files in {a[0]}")
        for csv in files:
            run(csv, a[1], a[2])
    elif cmd == "run": run(*a[:3])
    elif cmd == "plan": plan(a[0], a[1], *(int(x) for x in a[2:3]))
    elif cmd == "pass1": pass1(a[0], a[1], int(a[2]))
    elif cmd == "decide": decide(a[0], a[1])
    elif cmd == "pass2": pass2(a[0], a[1], a[2], int(a[3]))
    elif cmd == "finish": finish(*a[:4])
