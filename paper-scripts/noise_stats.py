"""Reproduce Section 6.2 and the statistical checks in Supplementary Section S2.

Each data set uses one key set. The resampling unit is one multiplication,
except for the selector rows, where it is an input digit within a multiplication.
The measurements use separately prepared operands. These tests concern
intermediate errors in the observed range.

Run make noise-stats in paper-scripts. Results are written to out/noise-stats.
"""
import collections, csv, gzip, math, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ART = HERE.parent
N = ART / "results" / "noise"
OUT = HERE / "out" / "noise-stats"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ART / "code" / "scripts"))
sys.path.insert(0, str(ART / "code" / "code" / "ring-variant-multiplier" / "model" / "bernard"))
import cases  # noqa: E402
from estimates import restoration_variances

B = 50000
ALPHA = 0.05
rng = np.random.default_rng(20261124)


def rows(path):
    with gzip.open(path, "rt") as f:
        yield from csv.DictReader(f)


# ---------------------------------------------------------------------------
# Collect standardized values per comparison, keyed by cluster.
# Each comparison: dict(kind, category, width, unit, model_note, clusters={cid: np.array(values)},
#                       stat = "meansq" (mean of squares) or "var" (population variance) or "selmax")
comps = []
EVENT_TAILS = []
BERNARD_KINDS = []

# Selector rows: max over three row groups of mean(error^2) / modeled variance
for name, method in (("product-sum", "hybrid-grouped-rev-ld"), ("chunk-product", "hybrid-cached-rev-ld"),
                     ("4-bit", "hybrid-4x4-rev-ld")):
    model = 2.0 ** cases.resolve(method, 16)["analysis"]["selector_log2_variance"]
    cl = collections.defaultdict(lambda: collections.defaultdict(list))
    mults = set()
    for r in rows(N / "selectors" / name / "selectors.csv.gz"):
        g = "row0" if r["row"] == "0" else ("c0" if r["coefficient"] == "0" else "rest")
        cl[(r["trial"], r["operand"], r["index"])][g].append(int(r["error"]) / math.sqrt(model))
        mults.add(r["trial"])
    comps.append(dict(kind="selector", category=name, width=16, stat="selmax",
                      unit="digit refresh", n_mult=len(mults),
                      clusters={k: {g: np.array(v) for g, v in d.items()} for k, d in cl.items()}))

# Reduction and final-addition inputs: mean squared residual divided by the variance before key switching, by category
for w in (64, 128, 256):
    d = N / "restoration" / f"w{w}"
    model = restoration_variances(w)
    cats = collections.defaultdict(lambda: collections.defaultdict(list))
    events = collections.defaultdict(list)
    for r in rows(d / "probe.csv.gz"):
        wave, col, ev, unref = int(r["wave"]), int(r["column"]), int(r["event"]), int(r["unrefreshed"])
        if r["stage"] == "chunk":
            v = model["waves"][wave][ev]
            c = "wave 0" if wave == 0 else ("later wave, unrefreshed terms" if unref else "later wave, refreshed")
            ek = ("wave", wave, ev)
        else:
            v = model["final_blocks"][col]
            c = "final addition, unrefreshed terms" if unref else "final addition, refreshed"
            ek = ("final", col)
        z = float(r["residual"]) / math.sqrt(v)
        cats[c][r["label"]].append(z)
        events[(c, ek)].append(z)
    # shape check without ratio heterogeneity: scale each event (>=30 residuals) by its own RMS
    # Self-scaling shrinks the tails for small n: u = z/RMS(own event) gives T = u*sqrt((n-1)/(n-u^2)) ~ t_{n-1}
    # for Gaussian z, so the exact expected count of |u| > c is n * 2 * t.sf(c*sqrt((n-1)/(n-c^2)), n-1).
    from scipy.stats import t as tdist
    evs = [np.array(v) for v in events.values() if len(v) >= 30]
    evu = np.concatenate([v / math.sqrt(np.mean(np.square(v))) for v in evs])
    def expected(c):
        return sum(len(v) * 2 * tdist.sf(c * math.sqrt((len(v) - 1) / (len(v) - c * c)), len(v) - 1) for v in evs)
    EVENT_TAILS.append((w, len(evu), int(np.sum(np.abs(evu) > 3)), expected(3.0),
                        int(np.sum(np.abs(evu) > 3.5)), expected(3.5), float(np.max(np.abs(evu)))))
    for c in sorted(cats):
        ev_ratios = [float(np.mean(np.square(v))) for (cc, _), v in events.items() if cc == c and len(v) >= 30]
        comps.append(dict(kind="reduction", category=c, width=w, stat="meansq", unit="multiplication",
                          n_mult=len(cats[c]),
                          clusters={k: np.array(v) for k, v in cats[c].items()},
                          events=(len(ev_ratios), sum(x > 1 for x in ev_ratios), max(ev_ratios) if ev_ratios else float("nan"))))

# Ours+MVB digits: population variance / (8 V_PBS)
import heterogeneous_screen as screen  # noqa: E402  (importable after cases.resolve put its path on sys.path)
for w in (64, 128, 256):
    cap = {}
    def spy(plan, p, v, _orig=screen.analyze, **k):
        cap["v"] = v
        return _orig(plan, p, v, **k)
    screen.analyze, saved = spy, screen.analyze
    cases.resolve.cache_clear(); cases.resolve("hybrid-grouped-rev-mvb", w)
    screen.analyze = saved
    scale = math.sqrt(8 * cap["v"].normalizer_pbs_var)
    cl = collections.defaultdict(list)
    for r in rows(N / "mvb-digit" / f"w{w}" / "probe.csv.gz"):
        if r["stage"] == "mvb-digit":
            cl[r["label"]].append(float(r["residual"]) / scale)
    comps.append(dict(kind="mvb-digit", category="digit", width=w, stat="var", unit="multiplication",
                      n_mult=len(cl), clusters={k: np.array(v) for k, v in cl.items()}))

# Bernard et al.: blind-rotation inputs per weight class, variance / (||w||^2 V_PBS), classes with >= 200 samples
import failure as F  # noqa: E402
vpbs, _ = F.primitive((4, 4))
for w in (64, 128):
    g = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows(N / "bernard" / f"w{w}" / "probe.csv.gz"):
        nu2 = 17.0 if r["kind"] in ("pmvb", "plsb") else round(sum(F.V2[t] for t in r["in_types"].split("+")), 3)
        g[nu2][r["trial"]].append(int(r["pre_ks_error"]) / math.sqrt(nu2 * vpbs))
        if nu2 == 17.0:
            BERNARD_KINDS.append((w, r["kind"], r["in_types"], int(r["pre_ks_error"]) / math.sqrt(nu2 * vpbs)))
    for nu2 in sorted(g):
        if sum(len(v) for v in g[nu2].values()) >= 200:
            comps.append(dict(kind="bernard", category=f"||w||^2={nu2:g}", width=w, stat="var", unit="multiplication",
                              n_mult=len(g[nu2]), clusters={k: np.array(v) for k, v in g[nu2].items()}))

K = len(comps)

# ---------------------------------------------------------------------------
# Per-cluster sufficient statistics and bootstrap.
def moments(x):
    return np.array([len(x), x.sum(), (x ** 2).sum(), (x ** 3).sum(), (x ** 4).sum()])


def ratio_from(S, stat):
    n, s1, s2 = S[..., 0], S[..., 1], S[..., 2]
    if stat == "meansq":
        return s2 / n
    m = s1 / n
    return s2 / n - m * m


def exkurt_from(S):
    n, s1, s2, s3, s4 = (S[..., i] for i in range(5))
    m = s1 / n
    m2 = s2 / n - m * m
    m4 = s4 / n - 4 * m * s3 / n + 6 * m * m * s2 / n - 3 * m ** 4
    return m4 / m2 ** 2 - 3


results = []
q_bonf = 1 - ALPHA / K
for c in comps:
    keys = sorted(c["clusters"])
    G = len(keys)
    idx = rng.integers(0, G, size=(B, G))
    if c["stat"] == "selmax":
        groups = ("row0", "c0", "rest")
        M = np.stack([np.stack([moments(c["clusters"][k][g]) for k in keys]) for g in groups])  # (3, G, 5)
        point = max(ratio_from(M[i].sum(0), "meansq") for i in range(3))
        boot = np.max(np.stack([ratio_from(M[i][idx].sum(1), "meansq") for i in range(3)]), axis=0)
        allv = c["clusters"]  # kurtosis on the bulk group ("rest"), centred
        Mk = M[2]
        kpoint = exkurt_from(Mk.sum(0)); kboot = exkurt_from(Mk[idx].sum(1))
        n_res = int(M[:, :, 0].sum())
        pooled = np.concatenate([c["clusters"][k]["rest"] for k in keys])
        u = (pooled - pooled.mean()) / pooled.std()
        cl_u = {k: (c["clusters"][k]["rest"] - pooled.mean()) / pooled.std() for k in keys}
    else:
        M = np.stack([moments(c["clusters"][k]) for k in keys])  # (G, 5)
        point = ratio_from(M.sum(0), c["stat"])
        boot = ratio_from(M[idx].sum(1), c["stat"])
        kpoint = exkurt_from(M.sum(0)); kboot = exkurt_from(M[idx].sum(1))
        n_res = int(M[:, 0].sum())
        pooled = np.concatenate([c["clusters"][k] for k in keys])
        # Q-Q scale: the statistic's own scale (RMS for meansq, SD around the mean for var)
        loc = 0.0 if c["stat"] == "meansq" else pooled.mean()
        sc = math.sqrt(point)
        u = (pooled - loc) / sc
        cl_u = {k: (c["clusters"][k] - loc) / sc for k in keys}
    # Robustness for few clusters: t-bound on the mean of per-cluster ratios (Bonferroni t quantile, G-1 df)
    from scipy.stats import t as tdist
    if c["stat"] == "selmax":
        per = np.max(np.stack([ratio_from(M[i], "meansq") for i in range(3)]), axis=0)
    else:
        per = ratio_from(M, c["stat"])
    ub_t = float(per.mean() + tdist.ppf(q_bonf, G - 1) * per.std(ddof=1) / math.sqrt(G))
    p_t = float(tdist.sf((1.0 - per.mean()) / (per.std(ddof=1) / math.sqrt(G)), G - 1))  # H0: mean ratio >= 1
    ub_bonf = float(np.quantile(boot, q_bonf))
    ub_point95 = float(np.quantile(boot, 1 - ALPHA))
    p_boot = (np.sum(boot >= 1.0) + 1) / (B + 1)
    klo, khi = np.quantile(kboot, [0.025, 0.975])
    # tails: exceedances of |u| > 3 and > 3.5 against the normal expectation, cluster-bootstrap 95% interval
    ex = {}
    for t in (3.0, 3.5):
        cnt = np.array([np.sum(np.abs(cl_u[k]) > t) for k in keys]); nn = np.array([len(cl_u[k]) for k in keys])
        rate = cnt.sum() / nn.sum()
        br = cnt[idx].sum(1) / nn[idx].sum(1)
        ex[t] = (int(cnt.sum()), 2 * norm.sf(t) * nn.sum(), rate, *np.quantile(br, [0.025, 0.975]))
    qs = {}
    for p in (0.001, 0.01, 0.99, 0.999):
        if n_res * min(p, 1 - p) >= 5:
            qs[p] = float(np.quantile(u, p))
    results.append(dict(c=c, G=G, n_res=n_res, point=float(point), ub_bonf=ub_bonf, ub95=ub_point95, ub_t=ub_t, p_t=p_t,
                        p_boot=float(p_boot), kurt=float(kpoint), klo=float(klo), khi=float(khi),
                        ex=ex, qs=qs, umax=float(np.max(np.abs(u))), u=u))

# Holm over K p-values (H0: ratio >= 1). The bootstrap p-value has a resolution floor and few clusters
# (5 for Bernard W=128, 12 refreshes for selectors) give few distinct resamples, so each row uses the
# larger of the bootstrap p-value and the t-test p-value on cluster ratios.
for r in results:
    r["p_use"] = max(r["p_boot"], r["p_t"])
order = np.argsort([r["p_use"] for r in results])
holm = [None] * K
running = 0.0
for rank, j in enumerate(order):
    adj = min(1.0, (K - rank) * results[j]["p_use"])
    running = max(running, adj)
    holm[j] = running
for r, h in zip(results, holm):
    r["p_holm"] = h

# ---------------------------------------------------------------------------
# 1. Reproduction check against the artifact's expected Table 6 data
expected = {(r["row"], r["category"], int(r["width"])): float(r["ratio"])
            for r in csv.DictReader(open(ART / "paper-scripts" / "expected" / "noise-ratios.csv"))}
repro = []
for r in results:
    key = (r["c"]["kind"], r["c"]["category"], r["c"]["width"])
    repro.append((key, round(r["point"], 3), expected.get(key)))
bad = [x for x in repro if x[2] is None or abs(x[1] - x[2]) > 0.0005]

if bad or set(expected) != {x[0] for x in repro} or K != 29:
    raise ValueError(f"Table 6 comparison mismatch ({K} comparisons): {bad}")

# ---------------------------------------------------------------------------
# Output
with open(OUT / "statistics.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["row", "category", "width", "unit", "clusters", "multiplications", "residuals", "ratio",
                "ub95_simultaneous_bonferroni", "ub95_simultaneous_t_cluster", "ub95_pointwise", "p_boot_H0_ratio_ge_1", "p_t_cluster", "p_holm",
                "excess_kurtosis", "kurt_lo95", "kurt_hi95", "n_abs_gt3", "exp_abs_gt3", "n_abs_gt3_5",
                "exp_abs_gt3_5", "max_abs_u", "q0.001", "q0.01", "q0.99", "q0.999"])
    for r in results:
        c = r["c"]
        w.writerow([c["kind"], c["category"], c["width"], c["unit"], r["G"], c["n_mult"], r["n_res"],
                    f"{r['point']:.4f}", f"{r['ub_bonf']:.4f}", f"{r['ub_t']:.4f}", f"{r['ub95']:.4f}", f"{r['p_boot']:.2e}", f"{r['p_t']:.2e}",
                    f"{r['p_holm']:.2e}", f"{r['kurt']:.3f}", f"{r['klo']:.3f}", f"{r['khi']:.3f}",
                    r["ex"][3.0][0], f"{r['ex'][3.0][1]:.1f}", r["ex"][3.5][0], f"{r['ex'][3.5][1]:.1f}",
                    f"{r['umax']:.2f}"] + [f"{r['qs'][p]:.3f}" if p in r["qs"] else "" for p in (0.001, 0.01, 0.99, 0.999)])

lines = []
P = lines.append
P(f"# Section 6.2 statistics (B = {B} cluster-bootstrap replicates, K = {K} comparisons, seed 20261124)\n")
P("Reproduction of Table 6 ratios against paper-scripts/expected/noise-ratios.csv: "
  + ("all %d match to 3 decimals" % len(repro) if not bad else "MISMATCH %s" % bad) + "\n")
P(f"Simultaneous one-sided 95% upper bound = {100*q_bonf:.3f}th percentile of the cluster bootstrap (Bonferroni, alpha/K = {ALPHA/K:.5f}).\n")
P("| Row | Category | W | Units (clusters) | Mult. | Residuals | Ratio | Sim. 95% UB (bootstrap) | Sim. 95% UB (t on cluster ratios) | Holm p (H0: ratio>=1; max of bootstrap and cluster-t) | Excess kurtosis [95%] | abs(u)>3 obs/exp | abs(u)>3.5 obs/exp | max abs(u) |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in results:
    c = r["c"]
    P(f"| {c['kind']} | {c['category'].replace('||w||','norm(w)')} | {c['width']} | {r['G']} {c['unit']} | {c['n_mult']} | {r['n_res']} | "
      f"{r['point']:.3f} | {r['ub_bonf']:.3f} | {r['ub_t']:.3f} | {r['p_holm']:.1e} | {r['kurt']:+.2f} [{r['klo']:+.2f}, {r['khi']:+.2f}] | "
      f"{r['ex'][3.0][0]}/{r['ex'][3.0][1]:.1f} | {r['ex'][3.5][0]}/{r['ex'][3.5][1]:.1f} | {r['umax']:.2f} |")
P("")
P(f"Largest simultaneous upper bound: {max(r['ub_bonf'] for r in results):.3f} "
  f"({max(results, key=lambda r: r['ub_bonf'])['c']['kind']}, {max(results, key=lambda r: r['ub_bonf'])['c']['category']}, "
  f"W={max(results, key=lambda r: r['ub_bonf'])['c']['width']}). Bounds below 1: {sum(r['ub_bonf'] < 1 for r in results)} of {K}.")
red = [r for r in results if r["c"]["kind"] == "reduction"]
P(f"Reduction/final-addition kurtosis: point {min(r['kurt'] for r in red):+.2f} to {max(r['kurt'] for r in red):+.2f}, "
  f"95% intervals span {min(r['klo'] for r in red):+.2f} to {max(r['khi'] for r in red):+.2f}.")
allk = results
P(f"All rows kurtosis: point {min(r['kurt'] for r in allk):+.2f} to {max(r['kurt'] for r in allk):+.2f}.")
for r in red:
    ne, ngt, mx = r["c"]["events"]
    if ngt:
        P(f"Per-event (>=30 residuals) point ratios above 1: {r['c']['category']} W={r['c']['width']}: {ngt} of {ne}, max {mx:.2f}.")
P(f"Per-event check, reduction rows: {sum(r['c']['events'][0] for r in red)} events with >=30 residuals, "
  f"{sum(r['c']['events'][1] for r in red)} with point ratio > 1.")
tot3 = sum(r["ex"][3.0][0] for r in results); exp3 = sum(r["ex"][3.0][1] for r in results)
tot35 = sum(r["ex"][3.5][0] for r in results); exp35 = sum(r["ex"][3.5][1] for r in results)
P(f"Tail exceedances over all rows (scaled by each row's measured scale): |u|>3: {tot3} observed vs {exp3:.1f} Gaussian; "
  f"|u|>3.5: {tot35} vs {exp35:.1f}. Max |u| over all rows: {max(r['umax'] for r in results):.2f}.")
P(f"Largest t-based simultaneous bound: {max(r['ub_t'] for r in results):.3f}; below 1: {sum(r['ub_t'] < 1 for r in results)} of {K}.")
for (w, n, o3, e3, o35, e35, mx) in EVENT_TAILS:
    P(f"Reduction rows W={w}, each event scaled by its own RMS (removes ratio heterogeneity): n={n}, |u|>3 {o3}/{e3:.1f}, |u|>3.5 {o35}/{e35:.1f}, max {mx:.2f}.")
bk = collections.defaultdict(list)
for (w, kind, it, x) in BERNARD_KINDS:
    bk[(w, kind if kind in ("pmvb", "plsb") else "other")].append(x)
for k in sorted(bk):
    x = np.array(bk[k])
    P(f"Bernard class ||w||^2=17, W={k[0]}, kind {k[1]}: n={len(x)}, ratio {np.var(x):.3f}, |u|>3 (own scale) {int(np.sum(np.abs((x-x.mean())/x.std())>3))}/{2*norm.sf(3)*len(x):.1f}.")
(OUT / "statistics.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# Q-Q plot of both tails
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(4, 8, figsize=(24, 12))
for ax, r in zip(axes.flat, results):
    u = np.sort(r["u"]); n = len(u)
    th = norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    ax.plot(th, u, ".", ms=2)
    lim = max(abs(th[0]), abs(th[-1]), abs(u[0]), abs(u[-1])) * 1.05
    ax.plot([-lim, lim], [-lim, lim], "k-", lw=0.6)
    ax.set_title(f"{r['c']['kind']} {r['c']['category']} W={r['c']['width']}\nn={n}", fontsize=7)
    ax.tick_params(labelsize=6)
for ax in list(axes.flat)[K:]:
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "qq.png", dpi=110)
