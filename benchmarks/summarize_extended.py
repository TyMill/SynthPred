"""Verify complete benchmark design and summarize repeated-seed results."""
import csv
import math
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
seeds = {str(s) for s in (101,103,107,109,113,127,131,137,139,149)}
series = ("AR1","seasonal_trend","airquality_Temp","airquality_Wind")
masks = ("random_eval","block_eval")
imputers = ("past_mean","ffill","arima","rnn")
rates = (0.0,0.1,0.3)
classifiers = ("majority","GaussianNB","KNN3","AutoML")

def load(name):
    with (root/name).open(newline="") as f:
        return list(csv.DictReader(f))

def finite_nonneg(value):
    v = float(value)
    assert math.isfinite(v) and v >= 0
    return v

imp = load("imputation_extended.csv")
clf = load("classification_extended.csv")
expected = {(s,d,m,a) for s in seeds for d in series for m in masks for a in imputers}
assert len(imp) == len(expected)
assert {(r["seed"],r["series"],r["mask"],r["method"]) for r in imp} == expected
expected_clf = {(s,m,a) for s in seeds for m in rates for a in classifiers}
assert len(clf) == len(expected_clf)
assert {(r["seed"],float(r["mask_rate"]),r["method"]) for r in clf} == expected_clf
for r in imp:
    assert int(r["masked"]) == 13
    assert 0 <= int(r["filled"]) <= int(r["masked"])
    assert abs(float(r["coverage"])-int(r["filled"])/int(r["masked"])) < 1e-10
    finite_nonneg(r["seconds"])
    if int(r["filled"]):
        finite_nonneg(r["mae"]); finite_nonneg(r["rmse"])
    else:
        assert r["mae"] == r["rmse"] == ""
for r in clf:
    assert int(r["n_test"]) == 30
    for key in ("accuracy","balanced_accuracy","macro_f1"):
        assert 0 <= finite_nonneg(r[key]) <= 1
    finite_nonneg(r["seconds"])

def mean_sd(rows,key):
    vals = [float(r[key]) for r in rows if r[key] != ""]
    if not vals:
        return "N/A"
    return f"{statistics.mean(vals):.4f} ± {statistics.stdev(vals):.4f}" if len(vals)>1 else f"{vals[0]:.4f} (n=1)"

lines = ["# Extended validation (descriptive repeated-seed results)", "",
         "Results are per series in native units; different units must not be pooled. Mean ± sample SD across repeated seeds is descriptive, not an independent-sample confidence interval.",
         "", "| Series | Mask | Method | MAE | RMSE | Coverage |", "|---|---|---|---:|---:|---:|"]
for d in series:
    for m in masks:
        for a in imputers:
            rows = [r for r in imp if (r["series"],r["mask"],r["method"])==(d,m,a)]
            coverage = sum(int(r["filled"]) for r in rows)/sum(int(r["masked"]) for r in rows)
            lines.append(f"| {d} | {m} | {a} | {mean_sd(rows,'mae')} | {mean_sd(rows,'rmse')} | {coverage:.1%} |")
lines += ["", "| Missing feature rate | Classifier | Accuracy | Balanced accuracy | Macro F1 |", "|---:|---|---:|---:|---:|"]
for m in rates:
    for a in classifiers:
        rows = [r for r in clf if float(r["mask_rate"])==m and r["method"]==a]
        lines.append(f"| {m:.0%} | {a} | {mean_sd(rows,'accuracy')} | {mean_sd(rows,'balanced_accuracy')} | {mean_sd(rows,'macro_f1')} |")
lines += ["", "All methods share masks/splits within each seed. Temporal masks start after 24 observations. The repeated real-data masks are not independent datasets. Timings include compilation and are exploratory."]
report = "\n".join(lines)+"\n"
(root/"summary_extended.md").write_text(report)
print(report)
