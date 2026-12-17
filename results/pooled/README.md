# Timing measurements and exclusions

Run `python3 verify.py` with Python 3.9 or newer. The script uses only the standard library. It recomputes the number of runs, arithmetic mean and sample standard deviation for all 434 configurations in the main latency comparison. It also checks the six failed reference tests and reports how the exclusions affect variability and rankings.

## Scope

The data cover the main timing comparison for integer widths 16, 32, 64, 128 and 256 bits. A configuration specifies a method and parameter set, a width and a thread count. Each process began with one warm-up run. The main timing files omit warm-ups. The counts below cover the main comparison. Table 8 uses the stage measurements in `stages/`.

The 739 processes produced 4,615 timed runs. All returned the correct product. We retained 4,363 runs, with 10 to 20 per configuration. Each run carries equal weight in a configuration's mean. The sample standard deviation uses the number of retained runs minus one as its denominator. The run count measures repetitions of the timing experiment. A process can repeat another process's input sequence.

| File | Contents |
|---|---|
| `retained_runs.csv` | Individual times used for the reported estimates, in seconds |
| `excluded_runs.csv` | Times of the 252 excluded runs and the reason for each exclusion |
| `reference_checks.csv` | Three timed repetitions of each of two reference benchmarks after each excluded batch, the stored reference time and the relative tolerance |
| `summary.csv` | Mean latency and sample standard deviation in seconds for each configuration, plus runner metadata |
| `stages/trials.csv` | Timings in milliseconds and operation counts for Table 8, including one marked warm-up per variant |
| `stages/summary.csv` | Mean and sample standard deviation of total time in seconds for each of the six variants |
| `verify.py` | Checks the supplied files and recomputes the results below |

For the main comparison, the timing columns aggregate the retained runs. The other fields record the benchmark configuration and runner diagnostics. For example, `peak_rss_bytes` comes from one process. See Table 5 for the failure estimates used in the paper.

For Table 8, `stage_table.py` takes the means of `cbs_ms`, `ext_ms`, `normalization_ms` and `total_ms` over ten timed runs. It checks the operation counts across runs and reports five variants. The sixth, `hybrid-grouped-rev-no-cache-ld`, is an additional control. The two lookup modes also appear in the main comparison, which uses the timings in `retained_runs.csv`.

Batch identifiers are anonymous. A batch may contain more than one method or width. The batch identifier and configuration together identify a process. The trial number is local to that process. Correctness flags refer to the output product. The recorded job overlap and the decision to exclude a process come from experiment logs. Timing values alone cannot establish the cause of a slowdown.

## Exclusion decisions

**Reference checks, 235 runs.** For the batches below, we measured two reference benchmarks immediately after the batch. A check failed if either mean differed from its stored reference by more than the specified tolerance, in either direction. We repeated five batches after a failed check (`reference_retry`, 135 runs). The second attempt at the 32-thread batch also failed. Another job ran concurrently. We excluded that attempt (`reference_flag`, 100 runs) and used a new measurement. The two 32-thread attempts together include 160 runs of our four variants and 40 of TFHE-rs. Only some stages of the campaign used these checks.

| Attempt | Threads | Widths | Methods in the excluded batch | Timed runs | Tolerance |
|---|---:|---|---|---:|---:|
| C1 | 1 | 256 | Bernard et al., KS (3,6) | 5 | 1.5% |
| C2 | 1 | 256 | BFV adaptation | 5 | 1.5% |
| C3 | 32 | 16, 32, 64, 128 | Four proposed variants and TFHE-rs, KS (2,8) | 100 | 10% |
| C4 | 32 | 16, 32, 64, 128 | Second attempt at C3 | 100 | 10% |
| C5 | 8 | 16, 32, 64, 128 | Trifan et al. | 20 | 1.5% |
| C6 | 8 | 256 | Shokri and Tsoutsos, retuned | 5 | 1.5% |

**One process, 10 runs.** At 128 bits on one thread, a process running Bernard et al.'s original parameter set averaged 97.565 s, compared with 64.442 s across two repeat processes. The reference checks passed. The slowdown remains unexplained. We excluded all ten timed runs of that process (`bernard_process`, B045) and retained all twenty runs of the repeat processes. This was a judgment made during the experiment.

**Individual TFHE-rs runs, 4 runs.** At 256 bits on eight threads, another job ran during two TFHE-rs processes. We excluded the two unusually slow runs in each process (`tfhe_overlap`, B173 trials 1 and 2 and B174 trials 2 and 3). The other three runs in each process and ten runs from other processes per configuration remain in the estimates. The reference checks passed. Concurrent activity is a possible explanation.

**Median criterion, 3 runs.** We applied this rule only to Trifan et al. and the retuned Shokri and Tsoutsos method at 256 bits on one thread. The rule was adopted during the campaign. For each method, we computed the median of 15 runs and excluded times differing from that median by more than 1.5% in either direction. Three Trifan runs exceeded the upper threshold (`trifan_median`, B132 trials 1 to 3). All 15 runs of the retuned method remained.

## Effect on the comparison

The first two percentages are the largest sample standard deviations divided by their respective configuration means. For each of the four widths from 32 to 256 bits and each of seven thread counts, we compare each proposed variant with the fastest competing method meeting the failure target in Table 5. The last column compares the fastest proposed variant with the same competitor. These are comparisons of mean times. They do not test statistical significance.

| Runs included | Runs | One thread | More than one thread | Faster variants | Fastest proposed variant wins |
|---|---:|---:|---:|---:|---:|
| Retained | 4,363 | 5.75% | 10.30% | 112/112 | 28/28 |
| Restore the 10, 4 and 3 runs above | 4,380 | 21.04% | 96.75% | 112/112 | 28/28 |
| Restore all excluded runs, including the failed checks | 4,615 | 21.04% | 151.19% | 109/112 | 28/28 |

The last row includes both failed attempts and their replacements. The three changes occur at 32 threads for chunk-product lookup at 64 and 128 bits and product-sum lookup with MVB at 128 bits.

## Method identifiers

The four proposed methods use `hybrid-grouped-rev` for product-sum lookup or `hybrid-cached-rev` for chunk-product lookup, followed by `-ld` or `-mvb` for the restoration variant. The eligible competing methods are `tfhe-rs-ks28`, `st-sign-retuned`, and `bernard-mvb-ks36` at all widths, `clot-bfv` through 128 bits, and `bernard-mvb` at 16 and 32 bits. The remaining identifiers are `tfhe-rs` for KS (3,5), `st-reported-r2` for the original Shokri and Tsoutsos set, `trifan` and `parmesan`.
