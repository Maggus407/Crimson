<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/crimson-dark.svg">
    <img src="docs/brand/crimson-light.svg" alt="Crimson" width="420">
  </picture>
</h1>

<p align="center">
  <strong>Run Qwen4-35B-A3B on a single Radeon. Work with your code from the terminal.</strong><br>
  Up to 1 million tokens of context on the RX 7900 XTX (experimental) · Linux · Windows 11 (HTTP server only) · Rust · Vulkan<br>
  Experimental support for <a href="docs/setup.md#smaller-rdna3-cards">other RDNA3 cards</a>, including the RX 7900 XT and RX 7800 XT
</p>

<p align="center">
  <a href="#performance">Performance</a> · <a href="docs/harness/README.md">Harness</a> ·
  <a href="#download">Download</a> · <a href="#quick-start">Quick start</a> ·
  <a href="docs/server.md">API</a> · <a href="docs/benchmarks.md">Benchmarks</a>
</p>

Crimson is a local inference engine. Run it with the built-in terminal, connect your preferred
coding harness, or call the API directly.

## Performance

<details open>
<summary><strong>Qwen4-35B-A3B</strong> · UD-IQ4_XS · Radeon RX 7900 XTX (24 GB)</summary>

### Everyday use · 128K default and 256K

Crimson starts with a **128K window**. A window is the maximum space for
the prompt and answer together. The input column shows how much of that
space the prompt actually used. At **249,978 input tokens**, the new
256K daily profile generated **292.8 tok/s** on the source code
task. It took **41.44 s** to read the prompt and return the first token.
These are Linux (Mesa RADV) results; Windows 11 numbers are in the
[benchmarks](docs/benchmarks.md#windows-11).

| Workload | Window and profile | Input tokens | Output tokens | Prefill | First output | Decode |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 128K · two drafts | 407 | 512 | 4,135 tok/s | 106 ms | 310.6 tok/s |
| Copy | 128K · two drafts | 1,307 | 512 | 4,938 tok/s | 272 ms | 298.8 tok/s |
| Code guide | 128K · two drafts | 19,505 | 512 | 6,737 tok/s | 2.90 s | 332.9 tok/s |
| Source code | 256K · `--daily` | 249,978 | 512 | 6,033 tok/s | 41.44 s | 292.8 tok/s |

**Prefill** is how fast Crimson reads a prompt. **Decode** is how fast
it writes the answer. These are cold requests with the model loaded,
temperature 1 and thinking on. The 128K rows show medians over five
seeds. The 256K row uses seed 1 on two fresh starts. The median for
eight [warm repeats](docs/c102.md#reusing-a-long-prefix) was
**310.9 tok/s** with one input token to process.

### Python, prose and chat · 64K to 256K

Each cell shows decode in **tok/s**, from v0.4.0 with automatic drafts
to the [`--daily` profile](docs/c102.md#daily-profile) in v0.5.0.
Both sides use one sequence, the same GPU ring and the same automatic
draft policy. The 1M [coding profile](docs/c102.md#1m-coding-profile)
has a separate near-capacity table below.

| Window | Input tokens | Python | English prose | German chat |
| --- | ---: | ---: | ---: | ---: |
| 256K | 2,048 | 331.1 → **363.0** | 277.5 → **303.9** | 230.6 → **253.7** |
| 256K | 8,192 | 324.9 → **351.3** | 282.5 → **307.5** | 239.2 → **261.9** |
| 64K | 65,024 | 315.8 → **353.9** | 260.0 → **292.7** | 235.0 → **265.5** |
| 128K | 128,000 | 301.8 → **344.3** | 262.3 → **298.8** | 239.5 → **274.4** |
| 256K | 250,000 | 288.8 → **322.0** | 247.6 → **277.6** | 213.3 → **240.4** |

These are separate tasks at temperature 0 with thinking off, no prompt
reuse and 256 output tokens. Rates divide total output tokens by total
decode time across three distinct prompts and two passes. The generated
token IDs matched for every pair. Both tables above use high GPU clocks.
[Inputs, settings and results by prompt length](docs/c102.md#daily-measurements)
include the slower tasks and the variation between runs.

### Original two-draft XTX profiles · 64K to 1M

With **1,000,000 input tokens** in a 1,048,576-token window, Crimson took
**182.22 s to the first token** and generated **219.0 tok/s** on the prose
prompt. Across three coding prompts, decode averaged **201.9 tok/s**.
These cold requests started with the model loaded and no prompt cache hits.

| Workload | Window capacity | Input tokens | Output tokens | Prefill | First token | Decode | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Source code | 65,536 | 64,000 | 512 | 7,129 tok/s | 8.99 s | **319.1 tok/s** | 10.58 s |
| Source code | 131,072 | 128,000 | 512 | 7,004 tok/s | 18.28 s | **308.8 tok/s** | 19.93 s |
| Coding | 524,288 | 500,000 | 512 | 6,209 tok/s | 80.59 s | **244.4 tok/s** | 82.62 s |
| Prose | 524,288 | 500,000 | 512 | 6,210 tok/s | 80.62 s | **233.7 tok/s** | 82.71 s |
| Coding | 1,048,576 | 1,000,000 | 512 | 5,485 tok/s | 182.34 s | **201.9 tok/s** | 184.87 s |
| Prose | 1,048,576 | 1,000,000 | 512 | 5,488 tok/s | 182.22 s | **219.0 tok/s** | 184.55 s |

These December 29 measurements used automatic GPU clocks, Q8 KV, F16 prefill
and two MTP drafts. Rates use total tokens divided by total phase time.
Times are server means, including decode in the total. Source code used
temperature 1.0 and two seeds. Coding and prose used temperature 0 with
thinking off. The two longest windows were **95.4% full before generation**.

[Enable the profiles and see paired results](docs/c102.md) ·
[Earlier long-context measurements](docs/benchmarks.md#long-context-expert-placement)

The original 512K and 1M profiles store the full history in host RAM. The GPU uses
a 16,384-position ring during decode. A [separate compact prefill option](docs/xtx-context-checks.md#compact-prefill)
is available for the original 512K profile.

For two independent 512K slots, see the [host memory plan](docs/server.md#planning-for-512k-and-1m-on-smaller-hosts).
Crimson v0.5.0 adds an optional [two-slot disk cache on Linux](docs/server.md#conversations-on-disk)
for reuse after a clean restart. The performance tables measure a single slot.

### Near the context limit · 1,048,064 input tokens

On the [public Qwen4 v2 prompts](https://github.com/nicejunjie/Strata-rdna3/tree/v2.0.0/benchmarks/prompts/Qwen4-v2),
a development build of the [1M coding profile](docs/c102.md#1m-coding-profile)
reached **261.2 tok/s for Python** and **220.9 tok/s for English prose**.
The first two rows are medians over three prompts each. The last run filled all
1,048,576 positions. Each run used temperature 0, seed 42, thinking off and
a cold prompt cache. Prefill and first-token times are for the new profile.

| Workload | Output tokens | v0.4.0 decode | `--code` decode | Prefill | Server TTFT | First visible text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 256 | 222.6 tok/s | **261.2 tok/s** | 5,486 tok/s | 191.05 s | 191.26 s |
| English prose | 256 | 198.6 tok/s | **220.9 tok/s** | 5,486 tok/s | 191.05 s | 191.21 s |
| Python · full window | 512 | 229.3 tok/s | **264.2 tok/s** | 5,496 tok/s | 190.71 s | 190.93 s |

These are development measurements, with the model already loaded.
All 2,048 output token IDs matched the v0.4.0 poll bundle, and each
response included the three requested audit numbers.
[Commands, per-prompt results and timing method](docs/c102.md#near-capacity-checks)

**Retrieval remains experimental.** On a separate test, the model returned
3 of 5 current records at both depths. Two answers used outdated values.

</details>

[Radeon AI PRO R9700 prefill](docs/benchmarks.md#radeon-ai-pro-r9700-prefill) ·
[Windows 11](docs/benchmarks.md#windows-11) ·
[Benchmark settings](docs/benchmarks.md) ·
[Vision results](docs/benchmarks.md#vision) ·
[Other Radeon cards (experimental)](docs/setup.md#smaller-rdna3-cards)

## Download

Both v0.5.0 XTX bundles include `xtx_profiles.py`. Use
[`--daily` for 64K to 256K](docs/c102.md#daily-profile) or
[`--code` for 1M](docs/c102.md#1m-coding-profile). The original
two-draft profiles are still available.

1. Get the [Linux x86-64 release](https://github.com/Maggus407/Crimson/releases).
   Choose the **poll** archive, verify its checksum and extract it. Keep the binaries together.
2. Download both model files into `~/Downloads/` with their original names.
   [Part 1 · 20.5 GB][part1] · [Part 2 · 11.5 GB][part2] · [Checksums and setup](docs/setup.md#get-the-model)

The release archive and the `crimson` terminal are Linux x86-64. On Windows 11 only the HTTP
server is supported; build `crimson-server.exe` from source as described under
[Windows](docs/setup.md#windows).

<details>
<summary>Build from source</summary>

Install the [build requirements](docs/setup.md#requirements), then run

```sh
git clone https://github.com/Maggus407/Crimson.git
cd Crimson
cargo build --release --locked -p server -p cli --features engine/kv-overlap
cd target/release
```

</details>

### Experimental multi-GPU inference

Build the server from source to split Qwen4 across multiple Radeon cards.

```sh
cargo build --release --locked -p server --features multi-gpu
```

Use distinct Vulkan device UUIDs with `--devices`. Start with
`--parallel-mode pipeline --layer-cut auto`, `--seqs 1 --spec 0 --park 0`,
`--no-suffix --kv q8 --prefill f16` and `--print-plan`. Layer splits,
handoff and replicas have different memory requirements.
[Setup, modes and test coverage](research/multi-gpu/README.md)
describe the current limits. This path is experimental and text only.
All performance figures above use a single GPU.

## Quick start

From the extracted release or build directory, run `./crimson` to try the terminal there.
To use the command in any project, keep the bundle in a permanent location and link the
launcher once. Skip this step if `crimson` is already on your `PATH`.
The `crimson` terminal and CLI are Linux only; on Windows 11 run `crimson-server.exe` and use
the HTTP API, see [Windows](docs/setup.md#windows).

```sh
mkdir -p "$HOME/.local/bin"
ln -s "$PWD/crimson" "$HOME/.local/bin/crimson"
```

If your shell does not include that directory, add `export PATH="$HOME/.local/bin:$PATH"`
to your shell profile and open a new terminal.

> [!WARNING]
> Save your work and free about 21.7 GiB of VRAM before the first request. A GPU reset can close your desktop session.
> Keep the server on localhost. It has no authentication and shares caches across clients.

Open your project and start the coding terminal.

```sh
cd /path/to/project
crimson
```

Crimson uses the current directory and starts a local engine on `127.0.0.1:8090` if needed.
The first chat request loads the weights into VRAM. Exit with Ctrl+D on an empty input line.
A server started by this terminal stops when you exit.

For the API alone, run `crimson server`. Leave it running to share the engine across
terminals. Each `crimson` session will reuse it and leave it running on exit.
Use `crimson server --print-config` to check model discovery and settings.

Use `/permissions` to check whether the agent can edit files. To keep even an empty directory
read-only, start a standalone server and run `crimson agent chat --tui --mode read-only`.

Try asking *“Where does this project validate user input, and which tests cover it?”*

[Try the terminal without a model](docs/cli-tui.md#try-it-without-a-model) ·
[Setup and troubleshooting](docs/setup.md) · [What's new](CHANGELOG.md) ·
[Contributing](CONTRIBUTING.md) · [MIT license](LICENSE) · [Credits](THIRD-PARTY-NOTICES.md)

[part1]: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf?download=true
[part2]: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf?download=true
