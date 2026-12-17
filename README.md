# Extract Sums, Not Products

This artifact contains the code, measurements, and reproduction scripts for
the paper **"Extract Sums, Not Products: Faster TFHE Integer Multiplication
under a Whole-Multiplication Failure Target."** It includes our multiplication
methods, the compared methods of the evaluation, and the scripts for estimating
failure probabilities and regenerating the paper's tables and figure data.

To explore the reported results without running new benchmarks, you can start
with [Reproducing the paper](#reproducing-the-paper). To build the code and run
your own experiments, follow the instructions below.

## What's included

| Directory | Contents |
| --- | --- |
| [`code/`](code/) | Benchmark runner, method catalogue, and Rust implementations |
| [`results/`](results/) | Recorded timings, failure estimates, noise measurements, and security estimates |
| [`paper-scripts/`](paper-scripts/) | Scripts for regenerating tables and figure data from the recorded results |

## Building and testing

This artifact was tested on a Linux x86-64 server with an AMD Ryzen
Threadripper PRO 5975WX (32 cores, 64 hardware threads), which was used for
the performance evaluation in the paper.

To build and run the benchmarks, please have Python 3.9 or later, Rust 1.91.1
or later, and a C toolchain installed. Regenerating the tables and figure data
from the included results requires only Python and Make. Recomputing the
security estimates additionally requires SageMath and the lattice estimator.
See [`results/security/README.md`](results/security/README.md) for details.

**First, download the dependencies.** This lightweight package does not
include vendored Rust crates, so an internet connection is needed for this
step. The lockfiles pin the dependency versions used by each implementation.
Starting from the repository root, run:

```sh
cd code
for m in code/ring-variant-multiplier code/server-campaign/adapters/bfv-style \
         code/server-campaign/adapters/parmesan code/server-campaign/adapters/bitwise; do
  cargo fetch --locked --manifest-path $m/Cargo.toml
done
```

**Next, build and test.** From the same `code/` directory, the following
commands build our product-sum multiplier and the TFHE-rs multiplier, then run
the package's test suites:

```sh
sh run.sh build --methods hybrid-grouped-rev-ld tfhe-rs-ks28 --jobs 8
sh run.sh test
```

The build and test commands use the dependencies downloaded in the first
step and do not need an internet connection.

## Running benchmarks

The example below compares our product-sum multiplier with TFHE-rs at
128 bits, using one and 64 threads. Each case includes one warm-up followed
by ten measured runs. Run it from `code/`, and adjust the thread counts to
the CPUs available on your machine:

```sh
sh run.sh bench --research --methods hybrid-grouped-rev-ld tfhe-rs-ks28 \
    --widths 128 --threads 1 64 --repetitions 10 --warmup 1 --output ../results/my-run
```

Please choose a new output directory for each experiment. Before timing, the
runner evaluates the failure screen for each case and stops if a screened case
misses the `2^-128` target. After each run, it checks the parameters,
method-specific operation counts, and every decrypted product. On Linux, the
thread budget sets both the worker count and CPU affinity.

The `--research` flag acknowledges that the failure estimates depend on the
analysis assumptions described in the paper. You can add `--dry-run` to
inspect the schedules and estimates without running the benchmarks.
For comparisons with configurations that miss the failure screen,
`--allow-failing-screen` permits the run and labels these cases in the results.
The BFV adaptation at W=256 and TFHE-rs with KS (3,5) miss the screen (Table 5),
so measuring them as in the paper needs this flag. The paper's timings were all
measured with it.

### Choosing a method

Use the identifiers below with `--methods` in both the build and benchmark
commands. You can also run `sh run.sh list` to see the full catalogue.

| Method in the paper | `--methods` identifier |
| --- | --- |
| Ours, product-sum / chunk-product lookup | `hybrid-grouped-rev-ld` / `hybrid-cached-rev-ld` |
| Ours+MVB | `hybrid-grouped-rev-mvb`, `hybrid-cached-rev-mvb` |
| TFHE-rs, KS (2,8) / KS (3,5) | `tfhe-rs-ks28` / `tfhe-rs` |
| Shokri-Tsoutsos, retuned (N=1024, k=2, n=768) / paper, both with the sign read of the carry stage | `st-sign-retuned` / `st-reported-r2` |
| Bernard et al., KS (3,6) / paper | `bernard-mvb-ks36` / `bernard-mvb` |
| BFV adaptation | `clot-bfv` |
| Trifan et al. (on TFHE-rs 1.7.0) / PARMESAN | `trifan` / `parmesan` |
| Table 8 controls | `hybrid-8x8-rev-ld-sks` (without row cache), `hybrid-8x8-rev-ld` (without row cache and shared KS), `hybrid-4x4-rev-ld` (per product, 4-bit). `hybrid-grouped-rev-no-cache-ld` is recorded but not reported. |

## Included results

The recorded results are organized by experiment. The following table maps
each directory to the corresponding tables and figures in the paper.

| Directory under `results/` | Contents | Paper |
| --- | --- | --- |
| [`pooled/`](results/pooled/README.md) | Individual timings, exclusions, checks and pooled results | Tables 1, 7, 9, S1, S2 and Fig. 5 |
| `pooled/stages/` | Ten timed runs per variant with operation counts and stage times | Table 8 |
| `main/`, `mvb/`, `bernard/`, `trifan/`, `parmesan/`, `bfv/`, `st-sign/`, `controls/`, `planner/` | Original run records, schedules and operation counts | Reference data |
| `estimates/` | Failure estimates of our configurations, on the measured schedules | Tables 5, 9, S3 |
| `limit-sweep/` | Sweep of the limit L on linear digits | Fig. 4 |
| `noise/` | Intermediate errors for Table 6 and measured second moments for the Shokri–Tsoutsos reconstruction | Table 6, Sections S2 and S3 |
| `security/` | Lattice-estimator inputs and outputs | Table 3 |

The main comparison uses 4,363 runs across 434 configurations. Every configuration
has at least ten retained runs. [Timing measurements and exclusions](results/pooled/README.md)
lists the exclusion decisions, the effect on the results and the files used in Table 8.

`bfv/w256-wrong-product/` holds an earlier BFV run at W=256 whose seven multiplications include one wrong product (`clot-bfv-w256-t2/raw/w256-random-r2.json`). It is not used for the timings.

In the original records, each case directory, named `<method>-w<W>-t<T>/`, contains its raw timings
and schedule, together with a `run.json` record of the command, environment,
and failure estimate. The `summary.csv` files report the mean and standard
deviation for each case, excluding the warm-up.

To keep the package small, repeated files are stored once and referenced by
`{"same_as": "<relative path>"}`. Paths within the run records and
`source-manifests/` preserve the original experiment directory names.

## Reproducing the paper

You can regenerate the paper's tables and figure data directly from the
included results, without compiling the Rust code or rerunning the encrypted
multiplications. From the repository root, run:

```sh
cd paper-scripts && make check
```

This command checks the individual timings against the pooled means and sample standard
deviations. It regenerates the figure data and Tables 5, 6, 7, 8, 9, S1, S2, S3, and S4
(the last two with `supp_tables.py`). It then compares the generated files byte for byte with
the reference files in [`paper-scripts/expected/`](paper-scripts/expected/).

To reproduce the statistical tests in Section S2, run `make noise-stats` in
`paper-scripts/` with NumPy, SciPy and Matplotlib installed. We tested this
command with versions 2.3.5, 1.16.3 and 3.10.6, respectively. It checks all
29 variance ratios and writes the statistics and normal Q–Q plots to
`out/noise-stats/`. For Table 6, both scripts recompute the variances before
key switching on the recorded product-sum schedules. The intermediate errors
come from multiplications with separately prepared operands.

For Section S3, run `python3 results/noise/st/analyze.py` from the repository
root. The script recomputes the model and calibrated estimates for all five
widths. The last block gives the results for the sign read in the paper. The calibration
uses the second moments recorded by stage and column in `analysis.json`.
The individual samples for this reconstruction are not included. If all five
`w*/probe.csv.gz` files are present, the script instead computes the moments
from them and writes `analysis-from-probes.json`, preserving `analysis.json`.

From `paper-scripts/`, you can also run `make sweep` to recompute the sweep in
Figure 4 (this takes several minutes), or `python3 scaled_estimate.py` to
recompute the estimate with the pre-key-switch variances scaled by 0.61
(Section 6.2), or `make extra` to recompute the model values quoted in the text
(the selector-error share, groups of 36, and Trifan et al. with the TUniform set).
Every failure estimate comes from `code/scripts/cases.py`. It uses the model of
Section 5 for every method except Trifan et al. and PARMESAN, whose
per-bootstrapping estimates are combined over one multiplication (PARMESAN's are
recorded constants). The calibrated BFV interval at W=256 (Section 6.3) is also a
recorded constant. `failure_table.py` writes Table 5, with our estimates recomputed on the measured schedules
(`estimates/`). The retuned Shokri-Tsoutsos set was found with
`code/analysis/st-retune-search/localsearch1024.py` (and `localsearch.py` for
N=2048). For `bernard-*` cases in the original campaign records, the `whole_product_log2_estimate` column
of `summary.csv` holds the identical-operand value. Table 5 lists the
separate-operand value, the worst over the seven thread counts. For our methods,
this column holds the runner's estimate, which predates the exact second moments
of the key-switching digits and is 1.2 to 1.5 bits higher than the
identical-operand entry of Table 5.

## Licenses

The PARMESAN sources in [`code/code/server-campaign/sources/parmesan`](code/code/server-campaign/sources/parmesan/)
are licensed under AGPL-3.0 and retain their upstream comments. The CBS
components derived from RevHomTrace and Refined TFHE retain their MIT notices
in [`code/licenses/`](code/licenses/). Downloaded Rust dependencies remain
subject to their respective licenses.
