"""Table 8. Single-thread stage means and operation counts for 128-bit products."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results/pooled/stages"
OUT = HERE / "out" / "breakdown-table.tex"
LABELS = {
    "hybrid-grouped-rev-ld": "Product-sum",
    "hybrid-cached-rev-ld": "Chunk-product",
    "hybrid-8x8-rev-ld-sks": r"\quad without row cache",
    "hybrid-8x8-rev-ld": r"\quad without row cache and shared KS",
    "hybrid-4x4-rev-ld": "Per product, 4-bit",
}
CONTROL = "hybrid-grouped-rev-no-cache-ld"
TIMES = ("cbs_ms", "ext_ms", "normalization_ms", "total_ms")


def read(name):
    with (DATA / name).open(newline="") as fp:
        return list(csv.DictReader(fp))


def common(rows, field):
    values = {int(row[field]) for row in rows}
    if len(values) != 1:
        raise ValueError(f"Inconsistent {field} for {rows[0]['method']}")
    return values.pop()


def table():
    groups = defaultdict(list)
    for row in read("trials.csv"):
        groups[row["method"]].append(row)
    summaries = read("summary.csv")
    methods = set(LABELS) | {CONTROL}
    if (set(groups) != methods or {r["method"] for r in summaries} != methods
            or len(summaries) != len(methods)):
        raise ValueError("Unexpected set of stage measurements")
    result = {}
    for summary in summaries:
        method = summary["method"]
        rows = groups[method]
        events = {(int(r["trial_index"]), int(r["warmup"])) for r in rows}
        if len(rows) != 11 or events != {(0, 1)} | {(i, 0) for i in range(1, 11)}:
            raise ValueError(f"Expected one warm-up and ten timed runs for {method}")
        if (common(rows, "width_bits"), common(rows, "rayon_threads")) != (128, 1):
            raise ValueError(f"Unexpected measurement configuration for {method}")
        if any(r["ok"].lower() != "true" for r in rows):
            raise ValueError(f"Incorrect product for {method}")
        timed = [r for r in rows if int(r["warmup"]) == 0]
        seconds = [float(r["total_ms"]) / 1000 for r in timed]
        if ((int(summary["width"]), int(summary["threads"]), int(summary["repetitions"])) != (128, 1, 10)
                or abs(mean(seconds) - float(summary["mean_seconds"])) > 1e-9
                or abs(stdev(seconds) - float(summary["sample_sd_seconds"])) > 1e-9):
            raise ValueError(f"Stage summary mismatch for {method}")
        ext = common(timed, "external_product_equivalents")
        pbs = common(timed, "normalization_pbs")
        values = [f"{v:,}".replace(",", "{,}") for v in (ext, pbs)]
        values += [f"{mean(float(r[k]) for r in timed) / 1000:.2f}" for k in TIMES]
        result[method] = " & ".join(f"${v}$" for v in values)
    return "\n".join(label + " & " + result[m] + r" \\" for m, label in LABELS.items()) + "\n"


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(table())
    print("Verified 6 variants with 10 timed runs each. Wrote the five rows of Table 8.")
