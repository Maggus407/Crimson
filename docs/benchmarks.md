# Benchmarks and tests

[Performance overview](../README.md#performance) · [Current profiles](#decode-speed-and-prompt-length) · [Windows 11](#windows-11) · [Long inputs](#xtx-prefill-and-long-context) · [Vision](#vision) · [Subagents](#subagents) · [Run the benchmark](#benchmark) · [Tests](#tests) · [Retrieval](#long-context-retrieval) · [Earlier measurements](#earlier-measurements)

## Decode speed and prompt length

The [XTX profile guide](c102.md) compares the original profiles, the
[64K to 256K daily profile](c102.md#daily-measurements) and the
[1M coding profile](c102.md#1m-coding-profile). It separates cold
prompts from [prefix reuse](c102.md#reusing-a-long-prefix).

The [README tables](../README.md#performance) show window capacity
and actual input length. Crimson defaults to 131,072 positions. With the expert weights on
the GPU, a user can get fast decode even when there is too little free VRAM
for the largest prefill batch. Putting expert weights in system RAM frees GPU
memory for prompt processing. During generation the GPU then has to fetch
some expert weights over PCIe for each step.

Window capacity counts the prompt and the answer together. Only the rendered
input has to be processed at the start of a cold request. A larger window alone
does not make a short prompt faster. Reasoning (407 tokens) and Copy (1,307)
fit in a single 2,048-token chunk. Code guide (19,505) can use several full
8,192-token expert batches when V7 is active.

### Same prompts across profiles

Each task column shows **prefill / decode in tokens per second**. Each number is
the median of five cold requests with seeds 1–5 on December 19. All rows used
one release binary, one RX 7900 XTX, Q8 KV, F16 prefill, speculation depth 2,
temperature 1, top-p 0.95 and top-k 20. The answers were 512 tokens each.
“Host layers” counts layers whose routed expert weights are in system RAM.
“KV on GPU” counts the attention cache positions held on the card.

| Window | Host layers | GPU clocks | KV on GPU | Chunk / batch | Reasoning | Copy | Code guide |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128K | 0 | high | 131,072 | 1,024 / 1,024 | 3,723 / 304.1 | 4,389 / 290.6 | 4,628 / 322.5 |
| 128K | 0 | high | 131,072 | 2,048 / 2,048 | 3,700 / 301.4 | 5,211 / 285.3 | 5,143 / 323.5 |
| 256K | 0 | high | 61,440 | 2,048 / 8,192 | 3,986 / 306.7 | 5,729 / 289.1 | 6,463 / 319.0 |
| 256K | 0 | auto | 61,440 | 2,048 / 8,192 | 4,049 / 309.6 | 5,846 / 300.2 | 6,637 / 332.1 |
| 256K | 8 | auto | 61,440 | 2,048 / 8,192 | 1,669 / 146.2 | 3,070 / 144.2 | 6,102 / 157.5 |
| 512K | 8 | auto | 61,440 | 2,048 / 8,192 | 1,683 / 143.9 | 3,027 / 141.3 | 5,997 / 156.2 |

The two 128K launches ran the prompts in opposite orders. The server selected
different chunk sizes after checking the available memory at load time. The
two launches used smaller batches than the current README. Neither could fit the full
8,192-token batch. Check the loaded server's `prefill_chunk_tokens`,
`prefill_batch_tokens` and `xtx_prefill` in the model metadata.

The 256K rows let you compare clock settings with the same placement, then
placement at the same clock setting. The final two rows change only the
window size among these settings. All six profiles produced the same output
text hashes, draft counts, accepted draft counts and round counts for each
prompt and seed. Each profile was measured in a separate process.

The December 19 measurements above used two drafts. To reproduce the
earlier 256K placement, use `--ctx 262144 --kv q8 --kv-hot 61440` with
no host expert layers. The old 249,978-token test measured prefill
and first output on the first cold request. Its decode median covered
all five replies, including four requests that reused 249,977 prompt
tokens. The [daily comparison](c102.md#daily-measurements) uses a
106,496-position ring at 256K. See the [warm tests](c102.md#reusing-a-long-prefix)
for a separate measurement of repeated prompts.

Server time to first token and client time to first visible text both
exclude model loading. They can differ when a request includes reasoning.

## Windows 11

On Windows 11, `crimson-server.exe` uses the AMD proprietary Vulkan driver with
cooperative-matrix prefill instead of Mesa RADV. On one RX 7900 XTX (eGPU,
PCIe 4.0 x4), driver 26.12.1, the README protocol (`copy,long,reason`, five
cold seeds, 512 output tokens) measured **prefill / decode** tok/s:

| OS | Window | Reasoning | Copy | Code guide |
| --- | ---: | ---: | ---: | ---: |
| Linux (README 128K table) | 128K | 3,700 / 301.4 | 5,211 / 285.3 | 5,143 / 323.5 |
| Windows 11 | 128K | 3,633 / 257.8 | 5,493 / 280.6 | 6,259 / 251.6 |
| Windows 11 | 256K | 3,579 / 252.4 | 5,284 / 265.2 | 5,887 / 282.0 |

The Windows 128K row used `--ctx 131072`; the 256K row used
`--ctx 262144 --kv q8 --kv-hot 61440` with adaptive MTP. Load took 9 to 19 s:
weights 19.2 GiB, about 750 MiB free in the device budget, and the n-gram table
locked into RAM 12 s after load.

GPU clocks are not pinned on Windows:

| Clock state | Copy | Reasoning |
| --- | ---: | ---: |
| Warmed or high-performance driver setting | 280.6 | 257.8 |
| Idle power state | 237 | 214 |

A short warm-up or the driver's high-performance clock setting restores the
10 to 18 % loss.

| Setting | Copy | Code guide | Reasoning |
| --- | ---: | ---: | ---: |
| Two-draft default | 284 | 252 | 253 |
| Solo XTX profile (12 columns, three drafts) | 278 | 252 | 246 |

The solo profile is disabled by default on Windows (see
[Windows](setup.md#windows)). `AMD_ENGINE_NO_WMMA=1` prefilled 1,307 tokens at
306 tok/s against 1,590 tok/s cooperative.

Decode follows draft acceptance. Over reasoning, code guide and copy, the 128K
row accepted 66 % / 69 % / 76 % and the 256K row 66 % / 82 % / 70 %. The
tiered ring changes attention numerics enough that temperature-1 answers can
differ from the 128K route.

| Q8 prefill path | KL mean | KL worst | Top-1 | Prefill tok/s |
| --- | ---: | ---: | ---: | ---: |
| Pair kernels disabled (Windows default) | 5.23e-3 | 9.53e-2 | 127/128 | 2,336 |
| `PF_ATTN_PAIR=1` | 1.56e-1 | 1.77 | 115/128 | 636 |

The parity rows compare a 2,624-token Q8 prefill against the step path. The
paired kernels are disabled by default on Windows (see
[Windows](setup.md#windows)).

## Long-context expert placement

On December 20 we tested the 472-expert policy on one 24 GB RX 7900 XTX
with automatic clocks, Qwen4-35B-A3B UD-IQ4_XS, Q8 KV, one sequence,
V7 F16 prefill (2,048 / 8,192), and MTP depth 2. The benchmark build
recorded confirmation times. Each process warmed up on a separate short
prompt. Each measured request then started with zero prefix hits. The
five Rust coding prompts per depth shared a source pool but used different
tickets and file orders. Temperature was zero and seed was 1.

| Input | Window | Host layers | GPU ring | KV slots | Fixed decode | New decode | Median paired change | 95% bootstrap interval | Total time change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500,000 | 524,288 | 8 | 61,440 | 4,096 | 143.7 tok/s | 186.3 tok/s | +29.3% | +16.3 to +39.3% | −0.75% |
| 1,000,000 | 1,048,576 | 9 | 65,536 | 2,048 | 120.7 tok/s | 164.5 tok/s | +27.7% | +16.1 to +46.9% | −0.17% |

Each pair used one build, identical placement and the same prompt. Fixed ran
first in three pairs at 500K and two at 1M. Each answer contained 512 tokens.
All ten pairs matched on output token IDs and speculative decoding decisions.
The tests measure speed and output parity. They did not grade the generated code.
Decode divides 511 intervals by the time between the first and last confirmed
token. First text measures client-visible latency. Reported rates and times
are separate medians. Changes use the median of per-prompt ratios. With
only five pairs, the bootstrap interval spans the observed range.

The single-request README rows used the following layouts. Numbers give
host layers, GPU ring positions and KV slots, respectively.

| Task | 512K | 1M |
| --- | --- | --- |
| Code review and prose | 7 / 57,344 / 2,048 | 8 / 62,464 / 2,048 |
| Retrieval | 8 / 61,440 / 4,096 | 9 / 65,536 / 2,048 |

The copy decision uses the requested output limit and recent response length.
Retrieval requested 512 tokens and stopped at 41. Fixed and optimized runs
both returned two obsolete values. The code review and prose prompts differ
from the five coding tickets. Small differences between workloads or layouts
need more samples. Long-duration validation of this policy is pending.

## Radeon AI PRO R9700 prefill

On one 32 GB Radeon AI PRO R9700 reported as
`AMD Radeon AI PRO R9700 (RADV GFX1201)`, the server can now use V7 with
2,048-token F16 chunks and an 8,192-token expert batch. The table compares
the default settings in Crimson 0.3.0 (1,024 tokens at a time) with the
new settings on the same card.
We selected the R9700 with `--device` and used Mesa 26.2.4,
Qwen4-35B-A3B UD-IQ4_XS and `RAYON_NUM_THREADS=8`. Automatic device
selection still targets RDNA3. The general warning for other cards remains.

| Workload | Prompt tokens | Prefill, previous → new (tok/s) | Change | First token, previous → new (ms) | Decode, previous → new (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| copy | 1,307 | 3,500 → 4,347 | +24.2% | 381.8 → 309.0 | 233.4 → 233.3 |
| long | 19,505 | 3,681 → 5,077 | +37.9% | 5,308.0 → 3,851.4 | 244.8 → 244.5 |
| reason | 407 | 2,961 → 3,115 | +5.2% | 146.9 → 140.1 | 223.9 → 223.3 |

These are medians of 20 uncached requests per workload and build. On
December 28, 2026 we ran five seeds twice in each order across eight fresh
server processes. We used automatic clocks, 131,072 positions, one sequence,
Q8 KV, MTP depth 2 and all experts on the GPU. Each answer had 512 tokens.
The client warmed up each server before timing. Output hashes, completion
lengths and draft counts matched. Peak VRAM use rose from 21,613 to
22,204 MiB. These measurements apply to the R9700. The RX 7900 XTX
already used V7 for this layout.

For the long workload, median server time for the complete 512-token answer
fell from 7.39 to 5.93 seconds. Most of the time saved came before
the first token. The small differences in decode rate changed direction
when we reversed the startup order.

A separate length sweep paired code and prose in both orders at eight
input sizes. The server produced the same token IDs and made the same
draft decisions in all 32 comparisons. Times are medians per build.
Percentages are medians of the changes in each pair.

| New positions | Output tokens | Prefill, previous → new (ms) | Prefill rate | Decode rate |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 64 | 83.0 → 80.6 | +2.71% | -0.14% |
| 512 | 64 | 156.9 → 148.7 | +5.50% | -0.09% |
| 2,048 | 64 | 519.3 → 435.3 | +19.29% | +0.05% |
| 4,096 | 64 | 1,063.0 → 793.5 | +34.08% | -0.13% |
| 8,192 | 64 | 2,155.0 → 1,576.7 | +36.77% | -0.12% |
| 8,479 | 64 | 2,273.2 → 1,693.4 | +34.24% | -0.11% |
| 32,768 | 32 | 8,774.1 → 6,428.9 | +36.45% | +0.08% |
| 65,536 | 32 | 17,812.4 → 13,067.4 | +36.31% | +0.05% |

At 65,536 new positions, median prefill time fell from 17.81 to 13.07 seconds.
Reported decode includes the wait from the end of prefill to the first
token. At that input length, the median change in this wait was +0.01 ms.
The time for the remaining 31 tokens changed by -0.07 ms.

In a separate cache test, we ran eight fresh servers in both orders.
For 16 warm long requests per build, the server reused 19,504 of 19,505
positions. Median time to the first token was 15.74 ms before and 15.94 ms
after. All four comparisons showed a small increase on cache hits for
this workload. Median time for the complete cached response went from
2.161 to 2.158 seconds.

### Long prompts with a tiered KV cache on the R9700

We also timed code and prose with 262,144 configured positions and
106,496 positions in the GPU ring. Each row represents two matched
pairs with fresh prompts. The previous build ran first for 64-token
answers. The new build ran first for the longer answers. Order and
answer length changed together. These tests do not establish results
at 500K or 1M.

| New positions | Output tokens | Prefill rate | Reported decode | Rate after first token | Time saved to first visible text |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 64 | +35.30% | -2.50% | +0.10% | 9.51 s |
| 196,608 | 64 | +34.29% | -2.36% | +0.04% | 14.38 s |
| 261,887 | 64 | +33.51% | -1.79% | +0.31% | 19.31 s |
| 131,072 | 512 | +35.89% | -0.13% | +0.23% | 9.65 s |
| 196,608 | 512 | +34.38% | -0.17% | +0.13% | 14.42 s |
| 261,887 | 192 | +33.56% | -0.75% | +0.00% | 19.34 s |

Changes are medians of paired differences or percentages. We timed
the first nonblank text at a streaming client on the same host.
All 12 pairs matched on output token IDs and draft decisions.
The first 64 output IDs also matched across answer lengths.

The server counts the first generation round in its decode rate.
This round took a median 7.26 ms longer across the 12 pairs.
The total for subsequent rounds changed by -0.84 ms.
In a separate check on the new build, the first round after 8,192
new positions took 7.16 ms longer with an 8,192-token batch than with
the old 1,024-token setting. After 8,479 positions the difference
fell to 0.07 ms. Both input lengths saved about 0.58 seconds overall.
This pattern is consistent with the final group of KV cells moving
to host memory at the start of generation when prefill ends on a
batch boundary.

### Output and reference checks on the R9700

Both servers returned the requested values on all 24 retrieval cases,
including prompts with contradicting distractors. Output tokens,
draft decisions and reused prefix lengths matched on every case.
The longest rendered input had 122,030 tokens. In 18 separate checks
of batching against individual chunks, the final residuals and
continuations matched, including restores at 48 checkpoints.

The [seven-set quality check](../tools/q91b/README.md) passed six sets
on **both** builds. With Q8 KV and F16 prefill, the previous 1,024-token
chunks and the new 2,048-token chunks produced byte-identical logits
for all seven sets. On `text-deep`, each build agreed with the frozen
llama.cpp Vulkan reference on 487 of 512 top choices. The CPU reference
agreed on 490. Both builds met the mean KL limit for this set and the
pooled loss criterion across 6,971 targets. The top-choice requirement
remains unmet. This logit test feeds individual chunks. The separate
batch comparisons above cover the joined expert work.

### Choosing an expert batch on the R9700

Larger batches can keep a server slot busy longer after a client disconnects.
The table shows two tests on the same card. The first kept 2,048-token
chunks, 131,072 positions and a full-size KV ring. At each batch size we
changed only `PF_XTX_PREFILL` between `0` and `1`. We used the same six
prompts in both orders. Each prompt had 2,049 to 16,385 tokens with
no cache hits. Prefill processed all but the last token. The server
generated 64 tokens per request. Rates show the median of the six
paired changes with V7 enabled in each order. All 36 pairs matched
on output tokens and draft decisions.

| Batch | Prefill, control first | Prefill, V7 first | Decode, control first | Decode, V7 first | Longest wait after disconnect |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | +8.7% | +8.9% | -0.05% | -0.14% | 1.47 s |
| 4,096 | +8.6% | +8.6% | +0.09% | -0.22% | 0.72 s |
| 2,048 | +7.7% | +7.8% | -0.10% | +0.12% | 0.40 s |

The last column comes from 16 disconnects per size at eight different
points during prefill of a 16,385-token input. The previous 1,024-token
default took up to 0.27 s in this sample. After each series, a fresh request
and a cached continuation matched their pre-test outputs. Actual waits
depend on the input and hardware. Set `PF_BATCH_TOK=4096` to cap the batch
or `PF_BATCH_TOK=0` to use a single chunk. Both keep V7 on the R9700.

With V7 on throughout, the 4,096 cap gave up 2.1% of the prefill rate
compared with 8,192 and reduced peak VRAM use by 266 MiB. A single chunk
gave up 12.3% and saved 396 MiB. These are median paired rate changes
for the same six prompts in two runs with reversed batch order. Peak
memory is the maximum observed at each size.

### Optional read-ahead for a cold host table

On Linux x86-64, `PF_PLE_READAHEAD=1` asks the kernel for missing pages
of the bundled n-gram table before reading rows. This setting is off by
default. A validation build disabled startup prefetch and locking to test
a cold table. Production builds retain both.

With less than 0.01% of the table resident initially and V7 enabled in both
runs, median prefill fell from 4.30 to 3.38 s with hints. Total request time
fell from 6.58 to 5.65 s. Each of four prompts (two code and two prose)
processed 16,384 new positions and generated 512 tokens. We averaged
both orders per prompt before taking the median.

The second pass processed the full prompt again with its rows cached.
Prefill took 3.162 s without hints and 3.163 s with hints.

We also ran four paired sequences starting from a cold table. Each
sequence used six different prompts, followed by a repeat of the first.
Every request processed 16,384 new positions and generated 256 tokens.
After the first prompt, the five distinct follow-ups together took
4.8% longer with hints (median paired change). All four pairs showed
a slowdown. Across the entire seven-request sequence, three pairs
were slower and one was faster. Median time rose 0.7%. Measure your own
follow-up requests before enabling this option.
The cold-table and default-server gains cannot be added.

Check [the effective settings](server.md#prefill-chunk-size) after loading
the model. The [comparison protocol](../bench/PROTOCOL.md#expert-batches)
describes the memory, parity and override checks.

## RX 7900 XTX comparison with 0.3.0

In a separate RX 7900 XTX check at 131,072 positions, output
hashes matched on all 60 pairs. With ten uncached requests per workload
and build, prefill rates changed by -0.08% for copy, -0.23% for long and
-0.10% for reason. The direction for long reversed with startup order.
For reason, nine of ten paired rates were lower. Median paired first-token
latency rose by 0.09 ms. These observations come from two server pairs.

We repeated the comparison on the same XTX with eight more server starts.
Both versions used the existing V7 layout with 2,048-token chunks and
8,192-token batches. The repeat added four uncached server pairs,
two in each order, and two pairs with caching enabled. All 90
additional request pairs matched on output hashes, completion lengths,
cache reuse and draft counts.

The XTX ran with high GPU clocks. In both tests, every server reported
that it could not lock the n-gram table in host memory. The requests
used the normal file cache. A fresh request here means that the server
reused no prompt tokens.

The table reports changes from the previous build. Each repeat column
compares medians over 20 fresh requests per workload and build. The last
two columns include the original ten requests as well.

| Workload | Repeat prefill | Repeat decode | Repeat time to first token | All runs prefill | All runs decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| copy | +0.066% | -0.121% | -0.013% | +0.065% | -0.068% |
| long | +0.013% | +0.092% | -0.004% | +0.069% | +0.102% |
| reason | -0.254% | +0.027% | +0.161% | -0.207% | -0.004% |

For the 407-token reasoning prompt, prefill was slower in all six
server pairs and in 25 of 30 comparisons with the same seed. Median
prefill time rose from 98.25 to 98.45 ms. The median paired increase
in time to the first token was 0.145 ms. Median total time for
the 512-token answer went from 1,746.04 to 1,746.44 ms.

Copy decode also had a lower median in all six server pairs.
The rate fell in 15 of 30 individual comparisons with the same seed.
On cache hits, the changes in median decode rate ranged from
-0.026% to +0.055% across the three workloads, with 16 hits per
workload and build. The XTX already used this layout on 0.3.0.
These measurements do not establish a speedup on the XTX.

## XTX prefill and long context

The following December 19 measurements predate expert replication.

| Workload | Window | Input tokens | Output tokens | Prefill | First output | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 512K | 407 | 512 | 1,683 tok/s | 256 ms | 143.9 tok/s |
| Copy | 512K | 1,307 | 512 | 3,027 tok/s | 447 ms | 141.3 tok/s |
| Code guide | 512K | 19,505 | 512 | 5,997 tok/s | 3.27 s | 156.2 tok/s |
| Code | 512K | 16,385 | 30–34 | **6,442 tok/s** | 2.73 s | 181.6 tok/s |
| Prose | 512K | 16,385 | 26 | **6,451 tok/s** | 2.66 s | 162.6 tok/s |
| Code | 512K | 500,000 | 68 | 5,101 tok/s | 98.18 s | 115.3 tok/s |
| Retrieval | 512K | 500,000 | 41 | 5,148 tok/s | 97.43 s | 159.2 tok/s |
| Retrieval | 1M | 1,000,000 | 41 | 3,557 tok/s | 281.53 s | 135.4 tok/s |

The 16K, 500K and 1M inputs were measured on December 19 on one 24 GB RX 7900 XTX
with automatic clocks. The text-only server ran Qwen4-35B-A3B
UD-IQ4_XS with Q8 KV, one sequence, eight host expert layers and speculation depth 2.
V7 used 2,048-token F16 chunks and 8,192-token expert batches. The
[guarded launcher](xtx-context-checks.md) checks memory before loading the model.

| Rendered input | Window capacity | GPU KV ring | Output | Requests per row with V7 |
| ---: | ---: | ---: | ---: | ---: |
| 16,385 | 524,288 | 61,440 | 26–34 or 256 | 7 prompts × 2 orders |
| 500,000 | 524,288 | 90,112 | 41 or 68 | 1 |
| 1,000,000 | 1,048,576 | 65,536 | 41 | 1 |

Input counts include template tokens. For the 16K rows, prefill processes 16,384
positions and the first decode step consumes the final input token. Each rate and
time is a separate median. The short and 256-token answers come from different
prompt sets. The long inputs are individual cold requests from the same test suite.
Their timings show capacity and latency on this setup. Both 500K answers contained
errors, and the 1M answer used obsolete values for two records.
[Capacity and retrieval tests](context-compression-report.md) cover the limitations.

These are the medians for the separate 256-token tests with V7 enabled.

| Workload | Window | Input tokens | Output tokens | Prefill | First text | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Code | 512K | 16,385 | 256 | 6,042 tok/s | 2.82 s | 153.9 tok/s |
| Prose | 512K | 16,385 | 256 | 6,367 tok/s | 2.71 s | 119.1 tok/s |

For the 256-token replies, we ran the same binary with V7 off, on, on and off.
We reversed the prompt order for the second comparison. Within each pair, the
input, output tokens and speculative decoding rounds matched. Each percentage
below is the median of seven per-prompt changes relative to V7 off.

| Workload | Run first | Prefill | Decode |
| --- | --- | ---: | ---: |
| Code | V7 off | +17.99% | −0.30% |
| Code | V7 on | +18.44% | −0.11% |
| Prose | V7 off | +17.59% | +0.06% |
| Prose | V7 on | +17.97% | +0.42% |

Cache reuse changes the workload. On the first follow-up to the 500K code prompt,
500,067 of 500,084 input tokens came from cache. Decode for the 39-token reply
fell by 6.73% with V7 off first and 4.49% with V7 on first. Across 15 repetitions
of that same follow-up with V7 off first, the median paired change was −0.41%.

## How to read the results

The following table preserves the December 12 results for comparison. The
19,505-token prompt asks for a developer guide to a C++ source file. The
249,978-token prompt includes several source files. See the [workloads](../bench/workloads/README.md).

| Prompt | Input tokens | Cold prefill | First token | Default decode | Sparse decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Copy | 1,307 | 5,244 tok/s | 257 ms | 298.6 tok/s | 306.4 tok/s |
| Long | 19,505 | 5,155 tok/s | 3.79 s | 331.9 tok/s | 338.5 tok/s |
| Reasoning | 407 | 3,574 tok/s | 121 ms | 311.5 tok/s | 319.7 tok/s |
| 250K | 249,978 | 4,651 tok/s | 53.76 s | 267.6 tok/s | 271.3 tok/s |

The December 12 text-only XTX runs used high clocks, Q8 K/V, F16 prefill, speculation
depth 2, one sequence and no image projector. The server selected **2,048 tokens**
automatically for every row in the text table. Times exclude model loading. Check the
[server's selection](server.md#prefill-chunk-size) when reproducing these results.

- Copy, long and reasoning used a 131,072-token context. We pooled two launches
  per build in opposite orders, with five seeds per prompt in each cold pass.
  For decode, the same server then ran five seeds with prompt caching enabled.
  The first request for each prompt was cold. The other four reused all but
  the last input token. Each answer was 512 tokens.
- The 249,978-token prompt used a 262,144-token context. Each server processed
  the full prompt once and reused 249,977 tokens for the next four seeds.
  The cold prefill rate and first-token time each come from one request.
  The decode rate is the median across all five seeds.
- The default and sparse builds generated identical text for all paired requests.
  The [vision tests](../research/2026-12-12-warm-decode-xtx.md#vision-enabled-prefill-follow-up)
  found a small cold-prefill slowdown on short prompts with the projector loaded.
  Sparse Q8 decode remains optional on the RX 7900 XTX and RX 7900 XT.
  The measurements above cover the XTX. To try either card, build with
  `cargo build --release --locked -p server --features engine/xtx-sparse`.

## Vision

Start the server with `--mmproj models/Qwen4-35B-A3B-mmproj-BF16.gguf` to
accept base64 images in `image_url` parts. Check the [projector hash](setup.md#get-the-model)
before loading it. This XTX test used the default build, one sequence,
131,072 context, Q8 K/V, 2,048-token F16 chunks and high clocks. The GPU
held 706 of 850 MiB of projector weights. The rest streamed from host memory,
so available VRAM can affect encoding time.

| Same image and question | Image encoding | Prompt tokens reused | First token including encoding | Decode |
| --- | ---: | ---: | ---: | ---: |
| Cold | 152 ms | 0 of 1,065 | 377 ms | 305.8 tok/s |
| Cached repeat | Skipped | 1,064 of 1,065 | 10 ms | 309.3 tok/s |

These are medians over seeds 1–5 on the [768 × 768 test image](../tools/vision/images.py)
(`sq768.png`) with the [image description prompt](../tools/vision/ask.py).
The image contributed 1,024 tokens. Each request used temperature 1, top-p
0.95, top-k 20 and a 512-token limit. After warm-up, five requests bypassed
the cache. A separate request primed it before the five repeats. All five
replies matched their cold counterparts and ranged from 181 to 245 tokens.

For each request, we added `timings.image_ms` and `timings.ttft_ms` before
taking the median. The server starts the latter timer after image encoding.
These times exclude model loading, HTTP, queueing and image preprocessing.
The [image cache check](../tools/check-image-cache.py) also verified that
changing the pixels triggered a new encode.

## Subagents

Experimental [`--seqs 2`](server.md#sizing-the-multi-agent-cache) keeps two
conversations resident and lets two text requests with prompt caching
enabled share decode work. Requests with images or `"cache_prompt": false`
run alone. The client manages the parent and subagent conversations.

In the [XTX cache test](../research/2026-12-12-multi-agent-cache-audit.md#long-conversations-and-a-third-caller),
a third request arrived after a 249,978-token parent and a 180,000-token
child. On their return, the two-slot server reused 249,977 and 179,999
tokens respectively. The test used `--ctx 262144 --kv q8 --seqs 2 --host-cache-budget 16`.
At the default 131,072 context, two slots get 65,536 tokens each.

The [paired decode experiment](../research/2026-12-12-ma4-xtx.md) measures
how long two cached requests take to finish together. The server keeps one
draft per request during shared rounds.

## Comparing chunk sizes

On the same standard build, forcing `PF_MAX_TOK=1024` gave 4,394 tok/s on copy,
4,714 on long and 3,553 on reasoning. Automatic selection used 2,048 and
reached 5,244, 5,155 and 3,574 tok/s respectively. All 15 output hashes and
draft counts matched across chunk sizes. The 1,307-token copy prompt fits
in one larger chunk. The 407-token reasoning prompt fits in either size.

The two settings used 232.3 and 419.4 MiB of prefill scratch. The larger
setting also used 8 MiB more host-visible VRAM for input rows. The [earlier
XTX study](../research/2026-12-12-warm-decode-xtx.md) used 1,024 tokens for
the three shorter prompts and 2,048 for 250K.

## Benchmark

Follow the [first-run precautions](setup.md#before-the-first-run) and the
[benchmark protocol](../bench/PROTOCOL.md). With the default server running
on port 8090, run both commands against the same process in order.

```sh
cargo run --release --locked -p benchrun --bin bench-endpoint -- --prompts copy,long,reason --seeds 5 --n 512
target/release/bench-endpoint --prompts copy,long,reason --seeds 5 --n 512 --warm
```

For 250K, stop the first server. Start a fresh one with
`target/release/crimson-server --ctx 262144 --preload`.
Run the following command in another terminal.

```sh
target/release/bench-endpoint --prompts long250k --expect-prompt-tokens 249978 --seeds 5 --n 512 --warm
```

The client sends one warm-up request unless you pass `--no-warmup`. It then runs
every prompt with seeds 1 to 5 and 512 generated tokens each. It prints decode and prefill tokens per second per prompt and writes every request to
`bench/results/endpoint-STAMP.jsonl`, with the commit, the model files' hashes, driver versions and
the card's state in the first line. `--help` lists the options; `bench/workloads/README.md` describes
the prompts (`long80k`, `long128k`, `long250k` and replayed Qwen Code requests for deeper contexts).

`tools/bench-b7.sh` and the other scripts in `tools/` are the development machine's own runs: they
assume its `card1`, its services and a text console. Read them before running one.

## N-gram table identity

The server reports the table's source, format, row size, payload size, offset
and mapping size in `--print-config` and `/v1/models` under `meta.engine.ngram`.
The latter omits filesystem paths. Add `--hash-weights` on the **server** to
record SHA-256 digests of the primary file, selected table file and table payload.
The disk cache does not use these digests and always reads the mapped weights
for its own identity. For the reported digests, the server shares
`~/.cache/amd-engine/sha256.json` with `benchrun`. A digest is
reused only while the path and file identity (size, mtime, and on Unix device,
inode and ctime) are unchanged. Run `bench-env` once to fill the cache for all
three values; a later fresh server then reports them without re-reading the
weights. The first read still warms the OS cache, so keep it out of cold-load
measurements.

For a replacement table, start the server with `--ngram FILE --hash-weights`.
Pass `--ngram FILE` to `bench-endpoint` too, using the client's copy. Both
commands accept `AMD_ENGINE_NGRAM`. The client checks the selected metadata and
file digests before writing results. `model.shards[1]` identifies the effective
file. A native BF16 second shard also requires server hashes. Clients without
local model files can record the server's reported hashes without independently
verifying them.

Stock IQ4_NL benchmarks still work without server hashing. In that case the
client can check the reported geometry and source, and records local digests.
Older endpoints lack the descriptor and cannot attest to a replacement.
Keep timing comparisons within a fixed table, GPU and inference configuration.

## Tests

`./check.sh` runs the format check, clippy and `cargo test --workspace --release`. The tests that
run by default need no GPU; those that read the model skip without it.

### GPU tests and llama.cpp parity

Everything that needs the card is `#[ignore]`d and run on purpose, one test at a time, on a free
card, e.g.

```sh
cargo test --release -p engine --test load -- --ignored --nocapture
```

Some parity tests compare against llama.cpp and skip unless a CPU build of it is found
(`AMD_ENGINE_LLAMA_REF`, see `crates/gguf/src/locate.rs`).

## Long-context retrieval

One line is hidden in a long prompt (a config constant, a function asked for by name, a number in a
table, a cross-reference) and the model is asked for it: at 4K to 250K tokens, at 5 % to 95 % depth and
at the end, with similar and contradicting distractors, and placed before, across and after a prefill
chunk border. Each case runs greedy and with 3 seeds. The engine as served (`--ctx 262144`, the default
`--prefill f16`, 2,048-token chunks, Q8_0 K/V) beside llama.cpp on the same requests:

| Suite | This engine | llama.cpp (131072) |
| --- | --- | --- |
| 54 cases up to 125K × 4 runs | 216 of 216 found | 216 of 216 found |
| 13 cases at 250K × 4 runs | 52 of 52 found | not run (context too small) |
| 15 cases with the old "secret passphrase" wording × 4 runs | 58 found, 2 declined | 57 found, 3 declined |

No needle was lost by either engine. "Declined" is the model reading the line and refusing to repeat
it, because a passphrase in a comment looks like an injected instruction to it; the other wordings drew
no refusal.

A second check forces the right answer token by token and looks inside (21 cases up to 125K, 18 of them
also on llama.cpp's CPU build): the needle's blocks are among the 512 that sparse attention selects in
897 of 900 (answer token, layer) pairs on both engines, short in the same two cases, and the answer's
log-probability is level (engine minus llama.cpp: +0.15 nats on the mean).

```sh
# against a running server, 24 cases at 16K / 64K / 125K (full now has 77, see bench/PROTOCOL.md for NR2)
python3 -I tools/needle.py --url http://127.0.0.1:8090 --out gate.jsonl --suite gate
python3 -I tools/needle-report.py gate.jsonl
```

This is an occasional check, not part of `./check.sh`. Details: `TODO.md` section NR and
`bench/PROTOCOL.md`.

## Earlier measurements

These tables preserve older runs with different kernels, cache histories and
precision settings. Use the [current table](../README.md#performance) for the
December 12 text-only results. The historical llama.cpp numbers used Vulkan on
the same machine.

| | llama.cpp (Vulkan, same machine) | This engine |
| --- | --- | --- |
| Decode | 136–147 tok/s | about 300 tok/s |
| Prefill | about 2,200 tok/s | about 5,000–5,250 tok/s |
| Model load, warm / cold page cache | — | 1.5 s / 4.4 s |

- Decode: 305 / 297 / 300 tok/s on three prompts, warm.
- Prefill, cold, with 2,048-token chunks (`PF_MAX_TOK=2048`, as the Qwen Code route runs it): 5,240 tok/s
  on a 1.3K prompt and 5,242 on 20K (medians of 20 seeds), 5,024–5,031 on 128K. The RX 7900 XTX
  uses 2,048 by default when F16 prefill fits, falling back to 1,024 otherwise. With
  `--prefill split`, the more exact form, it was 2,500–2,750 (measured
  before the latest prefill kernels).

### Full context

Each run processed one prompt and generated 512 tokens. Each length used two seeds.

| Prompt length | Server context | Decode | Prefill | Time to first token | llama.cpp decode |
| --- | --- | --- | --- | --- | --- |
| 64K (65,291 tokens) | 131072 | 322 tok/s | 2,654 tok/s | 25 s | 131 tok/s |
| 128K (127,998 tokens) | 131072 | 300 tok/s | 2,460 tok/s | 52 s | not measured |
| 128K (127,998 tokens) | 262144 | 279 tok/s | 2,483 tok/s | 52 s | not measured |
| 250K (249,978 tokens) | 262144 | 260 tok/s | 1,926 tok/s | 130 s | not measured |

The prefill and time-to-first-token columns were measured with `--prefill split`. These earlier
cold runs used `--prefill f16` and 2,048-token chunks.

| Prompt | Server context | Prefill | Time to first token |
| --- | --- | --- | --- |
| 20K (19,505 tokens) | 131072 | 5,199–5,244 tok/s | about 3.7 s |
| 128K (127,998 tokens) | 131072 | 5,024–5,031 tok/s | about 25 s |
| 250K (249,978 tokens) | 262144 | 4,710–4,712 tok/s | 53 s |

### Time to first token in a running conversation

Settings (`--ctx 262144`, prompt cache on, which is the default)

Only a cold prompt is read in full. A conversation that goes on reads its new tokens:

| Request | Time to first token |
| --- | --- |
| A new turn of 15–62 tokens behind 65K tokens of conversation | 44–55 ms |
| The same behind 250K tokens | 48–59 ms |
| The last turn sent again, at 250K | about 10 ms |
| Back to a conversation that another one had displaced, 128K–247K | 81–169 ms |
| A new conversation on a system prompt already seen (8.2K of 9.8K tokens shared) | 343 ms (about 2 s cold) |
| First request of the process, 466-token prompt, model already loaded | 139 ms |

The model load (about 1.5 s warm) falls on the first request, or on the server's start with `--preload`.

Decode speed depends on the text, because it sets how many speculated tokens are accepted: that is
why the 64K prompt decodes faster than the short ones. A 262144 server is as fast as a 131072 one
while the conversation is short, and slower past about 120K tokens, where it starts reading old K/V
history from host memory.

## CPU diagnostics

The [CPU efficiency study](../research/2026-12-17-cpu-efficiency.md) covers
polling versus blocking, tokenizer experiments and the remaining validation work.
The Linux helpers in `tools/cpu` use the Python standard library. They read
existing counters without starting a server, changing affinity or issuing requests.

```sh
python3 tools/cpu/discovery.py
python3 tools/cpu/masks.py
python3 tools/cpu/probe.py "$SERVER_PID" --seconds 10
python3 -m unittest discover -s tools/cpu
```

Set `SERVER_PID` to the process to sample. Discovery reports the caller's
allowed CPUs and visible cgroup v2 limits. CPU quota is in core equivalents
and memory limits are in bytes. Hidden ancestors may impose further limits.
The masks list uses allowed siblings and groups cores by L3 when available.

The probe reports process CPU seconds across all threads. Divide by elapsed
wall time for average cores used. The engine thread accounts for part of that
total. Memory counters are in KiB. Missing counters appear as `null`.
For a known token count, `probe.delta(before, after, tokens)` computes CPU
seconds per thousand tokens across the whole window. Count concurrent clients
together. The standalone sampler has no token count.

For a streaming client, pass the response's byte lines and the request start
from `time.monotonic_ns()` to `probe.parse_sse`. It reports first event,
reasoning, visible content and tool latency separately in milliseconds.
The reply hash covers text and tool arguments. Check generated IDs separately
for token parity. Keep local measurements in `bench/results/cpu/`.

## Repository layout

| Path | What |
| --- | --- |
| `crates/gpu` | Vulkan layer: memory, pipelines, pre-recorded command buffers |
| `kernels/` | the GLSL compute kernels |
| `crates/engine` | decode, prefill, attention, MoE, speculation, K/V cache |
| `crates/server` | the OpenAI-compatible server |
| `crates/gguf`, `model`, `tokenizer`, `template`, `quant` | file format, configuration, tokenizer, chat template, block formats |
| `crates/reference` | CPU reference the kernels are checked against |
| `bench/` | the benchmark protocol and its prompt files |
| `TODO.md`, `TODO-history.md` | the plan, every measurement, and what was tried and dropped |
| `research/` | specifications, prior art and audits |
