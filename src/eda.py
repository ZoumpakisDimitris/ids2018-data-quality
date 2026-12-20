"""Exploratory analysis of the cleaned CSE-CIC-IDS2018 data.

Input:  <processed>/<day>/part-*.parquet  (made by src/clean.py)
        <reports>/<day>.json             (row counts after every cleaning step)
Output: figures and tables in <out_dir>.

Two views of the data are used on purpose:
  - "traffic" view: every distinct row weighted by dup_count = what the network actually carried
    (used for volumes and timing, i.e. alert workload);
  - "distinct" view: one row per distinct flow (used for feature distributions, so that a
    few flows repeated 100,000 times do not dominate).

Usage: python src/eda.py data/processed reports/cleaning results
Peaks at about 2 GB of RAM: it reads only the columns it needs, day by day.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if len(sys.argv) != 4:
    sys.exit("usage: python src/eda.py <processed> <reports> <out_dir>")
DATA, REPORTS, OUT = (Path(p) for p in sys.argv[1:])
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(7)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

FAMILY = {
    "Benign": "Benign",
    "FTP-BruteForce": "Brute force", "SSH-Bruteforce": "Brute force",
    "DoS attacks-GoldenEye": "DoS", "DoS attacks-Slowloris": "DoS",
    "DoS attacks-SlowHTTPTest": "DoS", "DoS attacks-Hulk": "DoS",
    "DDoS attacks-LOIC-HTTP": "DDoS", "DDOS attack-LOIC-UDP": "DDoS", "DDOS attack-HOIC": "DDoS",
    "Brute Force -Web": "Web attack", "Brute Force -XSS": "Web attack", "SQL Injection": "Web attack",
    "Infilteration": "Infiltration", "Bot": "Botnet",
}
FAM_COLORS = {"Benign": "#9aa5b1", "Brute force": "#d1495b", "DoS": "#edae49", "DDoS": "#00798c",
              "Web attack": "#8e5ea2", "Infiltration": "#30638e", "Botnet": "#3c8d2f"}
DAYS = sorted({Path(p).parent.name for p in DATA.glob("*/part-*.parquet")},
              key=lambda d: pd.to_datetime(d.split("-", 1)[1], format="%d-%m-%Y"))
FEATS = ["Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts", "TotLen Fwd Pkts", "TotLen Bwd Pkts",
         "Flow Pkts/s", "Fwd Pkt Len Mean", "Bwd Pkt Len Mean", "Flow IAT Mean", "Init Fwd Win Byts"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- load, day by day
# Parquet is column-based: asking for 17 of 77 columns means the rest are never read.
# One day at a time keeps memory near 2 GB; each day is summarised, then deleted.
by_hour, by_day, by_port, volume, samples = [], [], [], [], []
corr_sample = []
for day in DAYS:
    cols = ["Timestamp", "Label", "dup_count", "Dst Port", "Protocol", "TotLen Fwd Pkts", "TotLen Bwd Pkts"] + FEATS
    d = pd.read_parquet(DATA / day, columns=list(dict.fromkeys(cols)))
    d["Family"] = d["Label"].map(FAMILY)
    d["Bytes"] = d["TotLen Fwd Pkts"].astype("float64") + d["TotLen Bwd Pkts"]
    # dup_count = how many identical raw rows this distinct flow stands for.
    # Volumes/timing (what the network carried) are weighted by it; distributions are not.
    w = d["dup_count"]
    # groupby(...).sum() is SQL's GROUP BY ... SUM(...)
    by_hour.append(d.assign(hour=d["Timestamp"].dt.floor("h"), attack=d["Label"].ne("Benign"))
                   .groupby(["hour", "attack"])["dup_count"].sum())
    by_day.append(d.groupby(["Label"])["dup_count"].agg(["sum", "size"]).assign(Day=day))
    by_port.append(d.assign(attack=d["Label"].ne("Benign")).groupby(["attack", "Dst Port"])["dup_count"].sum())
    volume.append(d.assign(B=d["Bytes"] * w).groupby("Label")["B"].sum())
    for lab, g in d.groupby("Label"):           # distinct-flow sample per class, per day
        k = min(len(g), 20_000 if lab != "Benign" else 4_000)
        samples.append(g.sample(k, random_state=1)[["Label", "Family", "Bytes"] + FEATS])
    corr_sample.append(d.sample(min(len(d), 30_000), random_state=2))
    del d

hour = pd.concat(by_hour).groupby(level=[0, 1]).sum().unstack(fill_value=0)
daytab = pd.concat(by_day).reset_index()
port = pd.concat(by_port).groupby(level=[0, 1]).sum()
vol = pd.concat(volume).groupby(level=0).sum()
S = pd.concat(samples, ignore_index=True)
C = pd.concat(corr_sample, ignore_index=True)

# ---------------------------------------------------------------- cleaning summary table
rep = [json.loads(p.read_text()) for p in sorted(REPORTS.glob("*.json"))]
steps = pd.DataFrame(rep).set_index("day").reindex(DAYS)
steps_tab = steps[["rows_in_file", "header_rows", "bad_timestamp_rows", "negative_duration_rows",
                   "conflicting_rows_quarantined", "duplicate_rows_removed", "rows_kept"]].copy()
steps_tab.loc["Total"] = steps_tab.sum()
steps_tab.to_csv(OUT / "t1_cleaning_steps.csv")
kept = daytab.groupby("Label")["size"].sum()
quar = pd.Series(dtype="int64")
raw = pd.Series(dtype="int64")  # valid rows per class before dedup = distinct + duplicate + quarantined
for r in rep:
    raw = raw.add(pd.Series(r["rows_before_dedup_by_label"], dtype="int64"), fill_value=0)
    quar = quar.add(pd.Series(r["conflicting_rows_by_label"], dtype="int64"), fill_value=0)
raw = raw.add(quar, fill_value=0)
cls = pd.DataFrame({"raw_rows": raw, "after_cleaning": kept, "quarantined_conflicts": quar}).fillna(0).astype(int)
cls["kept_share"] = (cls["after_cleaning"] / cls["raw_rows"]).round(4)
cls = cls.sort_values("raw_rows", ascending=False)
cls.to_csv(OUT / "t2_rows_per_class.csv")

# ---------------------------------------------------------------- B1 traffic mix
fig, ax = plt.subplots(figsize=(8, 4.2))
y = np.arange(len(cls))
ax.barh(y + 0.2, cls["raw_rows"], 0.4, label="Raw rows", color="#c9d1d9")
ax.barh(y - 0.2, cls["after_cleaning"], 0.4, label="Distinct flows after cleaning", color="#00798c")
ax.set_yticks(y, cls.index); ax.invert_yaxis(); ax.set_xscale("log")
ax.set_xlabel("Flows (log scale)"); ax.legend(frameon=False, loc="lower right")
ax.set_title("Figure 1. Flows per class, before and after cleaning")
save(fig, "fig1_class_counts.png")

# ---------------------------------------------------------------- B2 volume share
vs = (vol / vol.sum() * 100).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.bar(vs.index, vs.values, color=[FAM_COLORS[FAMILY[l]] for l in vs.index])
ax.set_yscale("log"); ax.set_ylabel("Share of all bytes (%, log scale)")
ax.tick_params(axis="x", rotation=60); plt.setp(ax.get_xticklabels(), ha="right")
for i, v in enumerate(vs.values[:4]):
    ax.text(i, v * 1.15, f"{v:.1f}%", ha="center", fontsize=8)
ax.set_title("Figure 2. Share of total traffic volume (bytes) by class")
save(fig, "fig2_volume_share.png")
vs.round(4).to_csv(OUT / "t3_volume_share.csv")

# ---------------------------------------------------------------- B3 services
top_b = port.loc[False].sort_values(ascending=False).head(10)
top_a = port.loc[True].sort_values(ascending=False).head(10)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, s, t, c in [(axs[0], top_b, "Benign", "#9aa5b1"), (axs[1], top_a, "Attack", "#d1495b")]:
    ax.barh([str(p) for p in s.index], s.values / s.sum() * 100, color=c)
    ax.invert_yaxis(); ax.set_xlabel("% of flows in top 10"); ax.set_title(f"{t} traffic: top destination ports")
fig.suptitle("Figure 3. Which services are contacted (destination port)", x=0.02, ha="left")
save(fig, "fig3_ports.png")
pd.concat({"benign": top_b, "attack": top_a}).to_csv(OUT / "t4_top_ports.csv")

# ---------------------------------------------------------------- B4 time
fig, axs = plt.subplots(2, 5, figsize=(11, 4.2), sharey=True)
for ax, day in zip(axs.flat, DAYS):
    date = pd.to_datetime(day.split("-", 1)[1], format="%d-%m-%Y")
    h = hour[(hour.index >= date) & (hour.index < date + pd.Timedelta(days=1))]
    hh = h.index.hour
    ax.bar(hh, h.get(False, 0), color="#9aa5b1", width=0.9, label="Benign")
    ax.bar(hh, h.get(True, 0), bottom=h.get(False, 0), color="#d1495b", width=0.9, label="Attack")
    ax.set_title(date.strftime("%a %d %b"), fontsize=8); ax.set_yscale("log"); ax.set_xlim(7, 20)
axs[0, 0].legend(frameon=False, fontsize=7)
for ax in axs[1]: ax.set_xlabel("Hour (corrected)")
for ax in axs[:, 0]: ax.set_ylabel("Flows (log)")
fig.suptitle("Figure 4. Traffic per hour on each capture day, benign vs attack", x=0.02, ha="left")
save(fig, "fig4_hourly.png")

# ---------------------------------------------------------------- B5 class x day
# pivot_table = Excel pivot: rows = class, columns = day, cells = flows
pv = daytab.pivot_table(index="Label", columns="Day", values="sum", aggfunc="sum").reindex(columns=DAYS)
pv = pv.drop(index="Benign").fillna(0)
fig, ax = plt.subplots(figsize=(9, 4.2))
im = ax.imshow(np.log10(pv.values + 1), cmap="Reds", aspect="auto")
ax.set_xticks(range(len(DAYS)), [pd.to_datetime(d.split('-', 1)[1], format='%d-%m-%Y').strftime('%a %d %b') for d in DAYS], rotation=45, ha="right")
ax.set_yticks(range(len(pv)), pv.index)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        if pv.values[i, j] > 0:
            ax.text(j, i, f"{int(pv.values[i, j]):,}", ha="center", va="center", fontsize=6.5)
fig.colorbar(im, ax=ax, label="log10(flows + 1)")
ax.set_title("Figure 5. Attack flows by class and day")
save(fig, "fig5_class_by_day.png")
pv.astype(int).to_csv(OUT / "t5_class_by_day.csv")

# ---------------------------------------------------------------- B6 correlation heatmap
num = C.select_dtypes("number").drop(columns=["dup_count", "Dst Port", "Protocol"], errors="ignore")
num = num.loc[:, num.std() > 0]
cm = num.corr()  # Pearson r for every pair of columns
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cm)), cm.columns, rotation=90, fontsize=7); ax.set_yticks(range(len(cm)), cm.columns, fontsize=7)
fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
ax.set_title("Figure 6. Correlation between key numerical features")
save(fig, "fig6_correlation.png")
cm.round(3).to_csv(OUT / "t6_correlation.csv")

# ---------------------------------------------------------------- B7 box plots
fams = list(FAM_COLORS)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, f in zip(axs, ["Flow Duration", "Tot Fwd Pkts", "Flow Pkts/s"]):
    data = [np.log10(S.loc[S["Family"] == fm, f].dropna().clip(lower=0) + 1) for fm in fams]
    b = ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.6)
    for patch, fm in zip(b["boxes"], fams): patch.set_facecolor(FAM_COLORS[fm])
    ax.set_xticks(range(1, len(fams) + 1), fams, rotation=45, ha="right"); ax.set_ylabel(f"log10({f} + 1)")
    ax.set_title(f)
fig.suptitle("Figure 7. Distribution of three flow features by traffic family (distinct flows)", x=0.02, ha="left")
save(fig, "fig7_boxplots.png")
S.groupby("Family")[["Flow Duration", "Tot Fwd Pkts", "Flow Pkts/s"]].median().to_csv(OUT / "t7_medians.csv")

# ---------------------------------------------------------------- B8 scatter
fig, ax = plt.subplots(figsize=(6.5, 5))
for fm in ["Benign", "Infiltration", "Botnet", "DoS", "DDoS", "Brute force", "Web attack"]:  # benign first, rare on top
    s = S[S["Family"] == fm]
    s = s.sample(min(len(s), 6000), random_state=3)
    jit = RNG.normal(0, 0.015, (2, len(s)))  # small jitter: packet counts are integers, points would stack
    ax.scatter(np.log10(s["Tot Fwd Pkts"] + 1) + jit[0], np.log10(s["Tot Bwd Pkts"] + 1) + jit[1], s=4, alpha=0.35,
               color=FAM_COLORS[fm], label=fm)
ax.set_xlabel("log10(forward packets + 1)"); ax.set_ylabel("log10(backward packets + 1)")
ax.legend(markerscale=4, frameon=False, fontsize=7)
ax.set_title("Figure 8. Packets sent vs received per flow, by family")
save(fig, "fig8_scatter.png")

# ---------------------------------------------------------------- B9 unusual flows
thr = S["Bytes"].quantile(0.999)
big = S[S["Bytes"] >= thr]["Family"].value_counts(normalize=True).mul(100).round(1)
big.to_csv(OUT / "t8_top01pct_bytes_by_family.csv")
fig, ax = plt.subplots(figsize=(8, 3.6))
q = steps_tab.loc["Total"]
bars = {"Repeated headers, bad timestamps": q["header_rows"] + q["bad_timestamp_rows"] + q["negative_duration_rows"],
        "Contradictory labels (quarantined)": q["conflicting_rows_quarantined"],
        "Duplicate flows (merged)": q["duplicate_rows_removed"], "Kept": q["rows_kept"]}
ax.barh(list(bars), list(bars.values()), color=["#edae49", "#d1495b", "#c9d1d9", "#00798c"])
for i, v in enumerate(bars.values()):
    ax.text(v, i, f" {int(v):,} ({v / q['rows_in_file'] * 100:.1f}%)", va="center", fontsize=8)
ax.set_xscale("log"); ax.invert_yaxis(); ax.set_xlabel("Rows (log scale)")
ax.set_title(f"Figure 9. What cleaning removed from {int(q['rows_in_file']):,} rows")
save(fig, "fig9_cleaning.png")
print("done", len(S), "sampled rows;", OUT)
