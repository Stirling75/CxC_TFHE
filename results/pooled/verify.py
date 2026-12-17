#!/usr/bin/env python3
"""Recompute the main timing summary and assess the effect of the exclusions."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parent

def check(condition, message):
    if not condition:
        raise ValueError(message)

def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))

def key(row):
    return row["method"], int(row["width"]), int(row["threads"])

def group(rows):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(float(row["seconds"]))
    return result

def membership(k):
    m, w, _ = k
    if m in ("hybrid-grouped-rev-ld", "hybrid-grouped-rev-mvb",
             "hybrid-cached-rev-ld", "hybrid-cached-rev-mvb"):
        return "proposed"
    if (m in ("tfhe-rs-ks28", "st-sign-retuned", "bernard-mvb-ks36")
        or (m == "clot-bfv" and w <= 128)
        or (m == "bernard-mvb" and w in (16, 32))):
        return "eligible"
    return "other"

def verify():
    retained = read("retained_runs.csv")
    excluded = read("excluded_runs.csv")
    all_rows = retained + excluded
    check(len(retained) == 4363 and len(excluded) == 252, "Run count mismatch")
    check(all(r["ok"] == "True" for r in all_rows), "Incorrect product")
    keys = {(key(r), r["batch"], r["trial"]) for r in all_rows}
    check(len(keys) == len(all_rows), "Duplicate trial identifier")
    check(len({(key(r), r["batch"]) for r in all_rows}) == 739, "Process count mismatch")
    counts = Counter(r["reason"] for r in excluded)
    check(counts == dict(reference_retry=135, reference_flag=100, bernard_process=10,
                         tfhe_overlap=4, trifan_median=3), "Unexpected exclusion counts")
    # Check the two reference timings used for each of the six attempts.
    tests = read("reference_checks.csv")
    batch_counts = Counter(r["batch"] for r in tests)
    check(batch_counts == {f"C{i}":2 for i in range(1,7)}, "Reference count mismatch")
    failed = set()
    for r in tests:
        t = mean(float(r[f"trial{i}_s"]) for i in (1,2,3))
        ratio = t / float(r["reference_s"])
        check(abs(t - float(r["mean_s"])) < 1e-10, "Reference mean mismatch")
        check(abs(ratio - float(r["relative_to_reference"])) < 1e-10, "Reference ratio mismatch")
        if abs(ratio-1) > float(r["tolerance"]):
            failed.add(r["batch"])
    check(failed == set(batch_counts), "Expected a failed check for each excluded batch")
    check(Counter(r["batch"] for r in all_rows if r["batch"] in failed)
          == dict(C1=5,C2=5,C3=100,C4=100,C5=20,C6=5), "Batch size mismatch")
    for r in all_rows:
        reason = r.get("reason", "")
        check((r["batch"] in failed) == reason.startswith("reference_"), "Batch assignment mismatch")
        check((r["batch"]=="C4") == (reason=="reference_flag"), "Flag mismatch")
        check((r["batch"]=="B045" and key(r)==("bernard-mvb",128,1))
              == (reason=="bernard_process"), "Process assignment mismatch")
        is_overlap = ((r["batch"] == "B173" and key(r)==("tfhe-rs",256,8) and r["trial"] in ("1","2"))
                      or (r["batch"] == "B174" and key(r)==("tfhe-rs-ks28",256,8) and r["trial"] in ("2","3")))
        check(is_overlap == (reason=="tfhe_overlap"), "TFHE-rs assignment mismatch")
    unfiltered = [r for r in all_rows if r["batch"] not in failed]
    for m in ("trifan","st-sign-retuned"):
        rows = [r for r in unfiltered if key(r)==(m,256,1)]
        check(len(rows)==15, "Unexpected number of runs in median calculation")
        center = median(float(r["seconds"]) for r in rows)
        for r in rows:
            outside = abs(float(r["seconds"]) / center - 1) > 0.015
            check(outside == (r.get("reason")=="trifan_median"), "Median filter mismatch")
    cells = group(retained)
    expected = read("summary.csv")
    check(len(cells)==len(expected)==434 and set(cells)=={key(r) for r in expected},
          "Configuration mismatch")
    for r in expected:
        k = key(r)
        v = cells[k]
        check(len(v) == int(r["repetitions"]) >= 10, f"Number of runs for {k}")
        check(abs(mean(v)-float(r["mean_seconds"])) < 1e-9, f"Mean for {k}")
        check(abs(stdev(v)-float(r["sample_sd_seconds"])) < 1e-9, f"Sample SD for {k}")
        check(r["correct"] == "True", f"Incorrect product in summary for {k}")
        check(r["failure_target_met"] == str(membership(k) != "other"), f"Table 5 category for {k}")
    print("Verified 434 configurations, 4363 retained runs and 252 excluded runs.")
    return retained, unfiltered, all_rows

def report(title, rows):
    cells = group(rows)
    means = {k:mean(v) for k,v in cells.items()}
    cv = {k:100*stdev(v)/means[k] for k,v in cells.items()}
    maximum = [max(x for k,x in cv.items() if (k[2]==1) == single) for single in (True,False)]
    pairs = sorted({(w,t) for _,w,t in cells if w>=32})
    losses = []
    best_wins = 0
    for w,t in pairs:
        proposed = {k[0]:x for k,x in means.items() if k[1:] == (w,t) and membership(k)=="proposed"}
        baseline = min(x for k,x in means.items() if k[1:] == (w,t) and membership(k)=="eligible")
        check(len(proposed)==4, "Expected four variants")
        losses.extend((m,w,t) for m,x in proposed.items() if x>=baseline)
        best_wins += (min(proposed.values()) < baseline)
    n = 4*len(pairs)
    print(f"{title:<30} {len(rows):4}   {maximum[0]:7.3f}%   {maximum[1]:7.3f}%   "
          f"{n-len(losses):3}/{n}   {best_wins:2}/{len(pairs)}")
    for m,w,t in losses:
        print(f"  {m}, W={w}, T={t} did not beat the fastest eligible baseline.")
    return n-len(losses),best_wins

if __name__ == "__main__":
    kept, additional, full = verify()
    print("Scope                          Runs   Max T=1    Max T>1   Variants   Best")
    check(report("Retained",kept)==(112,28),"Check retained rankings")
    check(report("Restore 17 runs",additional)==(112,28),"Check rankings after restoring 17")
    check(report("Restore all 252 runs",full)==(109,28),"Check rankings after restoring all")
    print("Means in seconds for the four configurations affected by the 17 runs")
    a,b = group(kept),group(additional)
    for k in sorted(a):
        if len(a[k])!=len(b[k]):
            print(f"  {k}   {mean(a[k]):.6f} ({len(a[k])}) -> {mean(b[k]):.6f} ({len(b[k])})")
