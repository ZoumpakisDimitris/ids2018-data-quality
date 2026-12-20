"""Each bad row is planted on purpose, so the expected counts are known exactly."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import clean  # noqa: E402

COLS = (["Dst Port", "Protocol", "Timestamp", "Flow Duration", "Tot Fwd Pkts", "Flow Byts/s", "Flow Pkts/s",
         "Init Fwd Win Byts", "Init Bwd Win Byts"] + clean.CONSTANT_COLS + ["Label"])


def row(ts, dur, label="Benign", rate="1.5", win="100"):
    return ["80", "6", ts, str(dur), "3", rate, "2.0", win, "200"] + ["0"] * len(clean.CONSTANT_COLS) + [label]


ROWS = [
    row("14/02/2018 08:30:00", 10),
    row("14/02/2018 09:00:00", 10),                                   # copy of the first at another time
    COLS,                                                            # repeated header
    row("01/01/1970 08:00:00", 11),                                   # impossible date
    row("14/02/2018 08:00:00", -5),                                   # negative duration
    row("14/02/2018 10:00:00", 20),                                   # same flow, two labels:
    row("14/02/2018 10:00:01", 20, "Infilteration"),                  # both quarantined
    row("14/02/2018 02:01:00", 30, "SSH-Bruteforce"),                 # really 14:01
    row("14/02/2018 12:15:00", 40, rate="Infinity", win="-1"),        # noon stays 12
    row("14/02/2018 07:10:00", 50),                                   # 19:10, flagged ambiguous
]


def run(tmp_path, rows_per_part):
    src = tmp_path / "Wednesday-14-02-2018_x.csv"
    src.write_text("\n".join(",".join(r) for r in [COLS] + ROWS) + "\n")
    state, out, rep = tmp_path / "state", tmp_path / "out", tmp_path / "rep"
    clean.plan(src, state, rows_per_part)
    n = len(json.loads((state / "plan.json").read_text())["parts"])
    for k in range(n):
        clean.pass1(src, state, k)
    clean.decide(src, state)
    for k in range(n):
        clean.pass2(src, state, out, k)
    clean.finish(src, state, out, rep)
    day = "Wednesday-14-02-2018"
    df = pd.concat([pd.read_parquet(p) for p in sorted((out / day).glob("*.parquet"))])
    return df.set_index("Flow Duration").sort_index(), json.loads((rep / f"{day}.json").read_text())


@pytest.fixture(params=[1000, 3], ids=["one-part", "many-parts"])
def result(request, tmp_path):
    return run(tmp_path, request.param)


def test_every_row_is_accounted_for(result):
    _, r = result
    assert (r["rows_in_file"], r["header_rows"], r["bad_timestamp_rows"], r["negative_duration_rows"]) == (10, 1, 1, 1)
    assert r["conflicting_rows_quarantined"] == 2
    assert r["duplicate_rows_removed"] == 1
    assert r["rows_kept"] == 4


def test_duplicates_keep_earliest_and_count(result):
    df, _ = result
    assert df.loc[10, "dup_count"] == 2
    assert df.loc[10, "Timestamp"] == pd.Timestamp("2018-02-14 08:30")


def test_contradictory_labels_are_gone(result):
    df, _ = result
    assert 20 not in df.index


def test_am_pm_is_rebuilt(result):
    df, _ = result
    assert df["Timestamp"].dt.hour.to_dict() == {10: 8, 30: 14, 40: 12, 50: 19}
    assert df["ts_ambiguous"].to_dict() == {10: 0, 30: 0, 40: 0, 50: 1}


def test_invalid_values(result):
    df, _ = result
    assert pd.isna(df.loc[40, "Flow Byts/s"])
    assert df["Init Fwd Win Byts missing"].to_dict() == {10: 0, 30: 0, 40: 1, 50: 0}
    assert not set(clean.CONSTANT_COLS) & set(df.columns)
