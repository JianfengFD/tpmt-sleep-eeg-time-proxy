"""Export and check only the 33 previously released Kumral recording numbers."""
import argparse
import csv
import gzip
import hashlib
import math
from pathlib import Path
from statistics import correlation

OLD = "data/core/global_g/all_final_model_record_predictions.csv"
DIGEST = "00501f7d7f619e9ea401305d4b80602a420aa3462980146be32b32170de14ac4"
P = {"W": 0.0, "N1": .849, "N2": .532, "N3": .508, "REM": .834}
FILES = ("Kumral_v2_records.csv", "Kumral_v2_windows.csv")
RECORDS = "ID split reference_s valid_s T_s D_s".split()
WINDOWS = "ID start_s qc rate stage p f_bar T_s D_s".split()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def verify(summary, windows):
    ids = set(range(6, 43)) - {10, 19, 29, 33}
    require(len(summary) == 33 and set(summary) == ids, "Unexpected recording list")
    counts = {i: 0 for i in ids}
    last = {}
    totals = {i: [0, 0., 0.] for i in ids}
    for row in windows:
        i = int(row["ID"])
        start = int(row["start_s"])
        require(start == last[i]+5 if i in last else 0 <= start < 30, "Grid mismatch")
        last[i] = start
        counts[i] += 1
        p = P[row["stage"]]
        require(p == float(row["p"]), "Stage weight mismatch")
        acc = totals[i]
        if row["qc"] == "ok":
            r, u = map(float, (row["rate"], row["f_bar"]))
            require(0 <= r <= 1 and 0 <= u <= 1, "Score out of range")
            rate = r**6 / (r**6 + math.exp(3)*(1-r)**6)
            require(abs(rate-u) < 1e-10, "Calibration mismatch")
            acc[0] += 5
            acc[1] += 5*u
            acc[2] += 5*p*u
        else:
            require(row["qc"] in {"flat", "excursion"} and not row["rate"] and not row["f_bar"], "QC mismatch")
        require(abs(acc[1]-float(row["T_s"])) < 1e-7 and abs(acc[2]-float(row["D_s"])) < 1e-7, "Cumulative mismatch")
    for i, row in summary.items():
        require(row["split"] == ("train" if i < 26 else "test"), "Split mismatch")
        for a, key in zip(totals[i], ["valid_s", "T_s", "D_s"]):
            require(abs(a-float(row[key])) < 1e-7, "Record total mismatch")
    for split, n, nw, valid in [("train",18,14970,74505), ("test",15,12780,61655)]:
        selected = [i for i in ids if summary[i]["split"] == split]
        require((len(selected),sum(counts[i] for i in selected),sum(totals[i][0] for i in selected)) == (n,nw,valid), "Coverage mismatch")
        print(split, n, "records,", nw, "windows,", valid, "valid seconds")
    test = [r for r in summary.values() if r["split"] == "test"]
    x, t, d = [[float(row[k]) for row in test] for k in ("reference_s", "T_s", "D_s")]
    values = (round(correlation(x,t),3), round(correlation(x,d),3), round(sum(abs(a-b) for a,b in zip(x,d))/len(d)/60,2))
    require(values == (.143,.196,17.35), "Test metric mismatch")
    print("Test Pearson T, Pearson D, D MAE (min):", values)
    print("ID 035 valid_s, T_s, D_s:", totals[35])


def export(args):
    legacy = args.repo / OLD
    require(hashlib.sha256(legacy.read_bytes()).hexdigest() == DIGEST, "Unexpected source; check Git line endings")
    old = {int(r["annotation_order"]):r for r in read(legacy)}
    summary, windows = {}, []
    for row in read(args.analysis / "records.csv"):
        i = int(row["annotation_order"])
        require(i not in summary and all(old[i][k] == row[k] for k in ("split","eeg_filename","consensus_mean_s")), "Record not on public list")
        summary[i] = dict(zip(RECORDS, [i,row["split"],row["consensus_mean_s"],row["valid_s"],row["scalar_T"],row["scalar_D"]]))
    require(set(old) == set(summary), "Public ID mismatch")
    for split in ("train","test"):
        for row in read(args.analysis / (split + "_trajectory.csv.gz")):
            i = int(row["num"])
            require(row["source"] == "kumral" and old[i]["split"] == split and old[i]["eeg_filename"] == row["filename"], "Wrong source")
            window = {k:row[k] for k in WINDOWS[2:]}
            window.update(ID=i, start_s=int(float(row["start_s"])))
            windows.append(window)
    verify(summary, windows)
    args.out.mkdir(parents=True, exist_ok=True)
    require(not any((args.out/f).exists() for f in FILES), "Choose a fresh output directory")
    for name, keys, rows in [(FILES[0],RECORDS,summary.values()),(FILES[1],WINDOWS,windows)]:
        with (args.out/name).open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--analysis", type=Path, default=Path("tphen_v2/ordinal"))
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--check", action="store_true", help="Verify exported tables without any source data")
    args = parser.parse_args()
    if args.check:
        rows = list(read(args.out / FILES[0]))
        require(len(rows) == 33, "Unexpected row count")
        verify({int(r["ID"]):r for r in rows}, read(args.out / FILES[1]))
    else:
        export(args)
