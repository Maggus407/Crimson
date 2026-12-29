<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/crimson-dark.svg">
    <img src="docs/brand/crimson-light.svg" alt="Crimson" width="420">
  </picture>
</h1>

<p align="center">
  <strong>Run Qwen4-35B-A3B on a single Radeon. Work with your code from the terminal.</strong><br>
  Up to 1 million tokens of context on the RX 7900 XTX (experimental) · Linux · Rust · Vulkan<br>
  Experimental support for <a href="docs/setup.md#smaller-rdna3-cards">other RDNA3 cards</a>, including the RX 7900 XT and RX 7800 XT
</p>

<p align="center">
  <a href="#performance">Performance</a> · <a href="#harness">Harness</a> ·
  <a href="#download">Download</a> · <a href="#quick-start">Quick start</a> ·
  <a href="docs/server.md">API</a> · <a href="docs/benchmarks.md">Benchmarks</a>
</p>

Crimson is a local inference engine. Run it with the built-in terminal, connect your preferred
coding harness, or call the API directly.

## Performance

<details open>
<summary><strong>Qwen4-35B-A3B</strong> · UD-IQ4_XS · Radeon RX 7900 XTX (24 GB)</summary>

### Everyday use · 128K default and 256K

Crimson starts with a **128K window**. On these tasks the XTX generated **about 300 tokens/s**
with all expert weights in VRAM. Both setups below used high GPU clocks.
The optional 256K setup kept 61,440 positions of the attention cache on the GPU.

| Workload | Window | Input tokens | Output tokens | Prefill | First output | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reasoning | 128K | 407 | 512 | 3,700 tok/s | 118 ms | 301.4 tok/s |
| Copy | 128K | 1,307 | 512 | 5,211 tok/s | 259 ms | 285.3 tok/s |
| Code guide | 128K | 19,505 | 512 | 5,143 tok/s | 3.80 s | **323.5 tok/s** |
| Reasoning | 256K | 407 | 512 | 3,986 tok/s | 110 ms | 306.7 tok/s |
| Copy | 256K | 1,307 | 512 | 5,729 tok/s | 236 ms | 289.1 tok/s |
| Code guide | 256K | 19,505 | 512 | 6,463 tok/s | 3.03 s | **319.0 tok/s** |
| Source code | 256K | 249,978 | 512 | 5,354 tok/s | 46.70 s | 258.0 tok/s |

**Prefill** is how fast Crimson reads your prompt. **Decode** is how fast it writes
the answer. The window includes both. These results use 2,048-token chunks.
When less VRAM was available, the 128K server selected smaller chunks. Code guide
prefill fell to 4,628 tok/s while decode stayed at 322.5 tok/s.

### Opt-in XTX profiles · 64K to 1M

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

The 512K and 1M profiles store the full history in host RAM. The GPU uses
a 16,384-position ring during decode. A [separate compact prefill option](docs/xtx-context-checks.md#compact-prefill)
is available for the original 512K profile.

### Near the context limit · 1,048,064 input tokens

These are separate runs with the [public Qwen4 v2 prompts](https://github.com/nicejunjie/Strata-rdna3/tree/v2.0.0/benchmarks/prompts/Qwen4-v2).
All three input token hashes matched for each task. The first two rows are
medians over three trials with 256 output tokens, temperature 0 and seed 42.
The last run used the 512 remaining positions for the answer.

| Workload | Input tokens | Output tokens | Prefill | First visible text | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python | 1,048,064 | 256 | 5,488 tok/s | 191.26 s | **222.6 tok/s** |
| English | 1,048,064 | 256 | 5,486 tok/s | 191.27 s | **198.6 tok/s** |
| Python · full window | 1,048,064 | 512 | 5,491 tok/s | 191.16 s | **229.3 tok/s** |

Crimson returned all three requested audit numbers in each trial.
[Method and per-trial results](docs/c102.md#near-capacity-checks)

**Retrieval remains experimental.** On a separate test, the model returned
3 of 5 current records at both depths. Two answers used outdated values.

</details>

[Radeon AI PRO R9700 prefill](docs/benchmarks.md#radeon-ai-pro-r9700-prefill) ·
[Benchmark settings](docs/benchmarks.md) ·
[Vision results](docs/benchmarks.md#vision) ·
[Other Radeon cards (experimental)](docs/setup.md#smaller-rdna3-cards)

## Download

1. Get the [Linux x86-64 release](https://github.com/Maggus407/Crimson/releases).
   Choose the **poll** archive, verify its checksum and extract it. Keep the binaries together.
2. Download both model files into `~/Downloads/` with their original names.
   [Part 1 · 20.5 GB][part1] · [Part 2 · 11.5 GB][part2] · [Checksums and setup](docs/setup.md#get-the-model)

<details>
<summary>Build from source</summary>

Install the [build requirements](docs/setup.md#requirements), then run

```sh
git clone https://github.com/Maggus407/Crimson.git
cd Crimson
cargo build --release --locked -p server -p cli
cd target/release
```

</details>

## Quick start

From the extracted release or build directory, run `./crimson` to try the terminal there.
To use the command in any project, keep the bundle in a permanent location and link the
launcher once. Skip this step if `crimson` is already on your `PATH`.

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
