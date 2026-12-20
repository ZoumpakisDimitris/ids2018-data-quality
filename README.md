# What's really inside 16 million intrusion-detection records?

A data-quality study of [CSE-CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html), a public benchmark for detecting network attacks. Published models often score close to 100% on it. Before trusting that, I checked the data.

**Short version:** almost a quarter of the rows are copies, some attacks are a handful of flows repeated thousands of times, and seven of the ten files appear to be cut off.

![Flows per class before and after cleaning](results/fig1_class_counts.png)

## Findings

1. **22.9% of rows are duplicates.** Cleaning takes 16,233,002 rows down to 12,248,442 distinct flows. A random train/test split would put identical flows on both sides and inflate the score.
2. **Two attack types almost disappear.** Of 193,360 FTP brute-force rows, 169,745 are identical to SSH brute-force rows, and the rest are copies of just 47 flows. DoS-SlowHTTPTest goes from 139,890 rows to 55 flows.
3. **266,419 rows contradict each other:** the same measurements under different labels. On 1 March that is 13.5% of the file, infiltration and benign flows that no model could tell apart from these features.
4. **Timestamps lost AM/PM.** Every time falls between 01:00 and 12:59. After rebuilding them, SSH brute force lands at 14:01, matching the published attack schedule.
5. **Seven of ten files stop at exactly 1,048,575 rows,** which is Excel's row limit minus the header. Whole hours are missing on 16 and 21 February.

![Traffic per hour on each day](results/fig4_hourly.png)

## Why it matters for a small office

Accuracy is the wrong target: 83% of rows are benign, so a detector that never raises an alert scores 83%. False alarms decide whether a tool is usable.

The only full-size day (20 February) has about 7.4 million benign flows from roughly 450 machines. Scaled to 25 people, that is around 410,000 flows a day, so wrongly flagging just 0.1% means **about 410 false alerts a day**. This is a rough estimate from simulated traffic. Averaging all ten files gives 75, but that is too low because most of them are cut off.

## How the cleaning works

`src/clean.py` streams each file in two passes, and records how many rows every step removes.

| Step | Rows |
|---|---:|
| In the ten files | 16,233,002 |
| Repeated header rows | 59 |
| Impossible dates (1970) | 14 |
| Same flow, different labels (set aside) | 266,419 |
| Duplicates (merged, with a count) | 3,718,068 |
| **Distinct flows kept** | **12,248,442** |

The first pass hashes each row's 78 features to a 64-bit fingerprint, so finding copies is a cheap number comparison. The second writes the kept rows to Parquet. Each kept flow has a `dup_count`, so traffic volume can still be measured.

## Run it

Python 3.12 was used.

```bash
pip install -r requirements.txt
pytest

# about 6.5 GB; needs the AWS CLI, no account
aws s3 sync --no-sign-request "s3://cse-cic-ids2018/Processed Traffic Data for ML Algorithms/" data/raw/

python src/clean.py all data/raw data/processed reports/cleaning
python src/eda.py data/processed reports/cleaning results
```

The analysis peaks at about 2 GB of RAM. Cleaning the 4 GB file for 20 February needs more; `clean.py` can also run it in parts. All figures and tables are in [`results/`](results).

## Limits

- No model is trained here. The figures suggest which attacks look distinctive, not how well a detector would catch them.
- Duplicates are removed within each day, not across days.
- The traffic is simulated and from 2018, so a real network will differ.
- Hours 6 and 7 are ambiguous after the AM/PM fix and are flagged in the data.

## Credits

Data: Canadian Institute for Cybersecurity and the Communications Security Establishment. I. Sharafaldin, A. H. Lashkari and A. A. Ghorbani, "Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization", ICISSP 2018. The dataset is not included here and has its own terms.

Started as coursework for CIS405 Data Mining at European University Cyprus. The cleaning script is shared with my BSc thesis. Code is under the [MIT License](LICENSE).
