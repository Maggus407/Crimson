# Server guide

[Quick start](../README.md#quick-start) · [Options](#server-options) · [Cache sizing](#sizing-the-multi-agent-cache) · [Qwen Code](#qwen-code)

**Keep the service on `127.0.0.1` for trusted local clients.** It has no authentication and
shares prompt and image caches within the process. `"cache_prompt": false` bypasses reuse for
that request. It does not erase earlier conversations. Use separate processes for separate
trust domains.

## API

See [Chat Completions and Messages](api-compatibility.md) for supported
content, tool errors, stop reasons, request IDs, `crimson_options` and
[captured responses](api-compatibility.md#captured-examples).
The [compatibility suite](../tools/api_compat/README.md) lists pinned clients
and the checks to run before release.

The model reasons before it answers: the reasoning comes in `reasoning_content` and counts against
`max_tokens`, so a small limit can end the reply before any `content` (`finish_reason: "length"`).
`"chat_template_kwargs": {"enable_thinking": false}` in the request skips the reasoning, and
`"reasoning_effort"` sets the level. The server accepts `low`, `medium`, `high` and
`xhigh`. It maps `medium` to the template's `high` level for top-level requests,
`chat_template_kwargs.reasoning_effort` and `reasoning.effort`.

Chat completions report `usage.completion_tokens_details.reasoning_tokens` as part of
`usage.completion_tokens`. For streams, set `stream_options.include_usage` to `true`.
The count includes newly generated reasoning up to the closing tag, an enabled tool call,
or the generation limit. It excludes delimiters, the forced budget close and any reasoning
already in the prompt. With thinking off or no known closing token, the count is zero.

### Native Qwen4 tokenization

The Harness engine adapter enables this mode when `GET /v1/models` reports
`meta.engine.capabilities.native_qwen4: true`. Other clients keep the existing
GGUF template by default. To opt in, send the same option when counting and generating.

```json
{
  "chat_template_kwargs": {"native_qwen4": true},
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "hel"},
    {"type": "text", "text": "lo <think>"}
  ]}]
}
```

In this mode each text part starts a new BPE segment. Literal markers in message
text, reasoning, tool schemas, call arguments and results remain ordinary text.
Complete function schemas keep the supplied key order. Fully resolved runs of
tool results follow call order, including their images.

* Send the chat body to `POST /tokenize` to get `tokens`, including expanded image
  cells. This does not start generation or replace the accepted prompt cache.
* The Messages API accepts the same option on `/v1/messages` and
  `/v1/messages/count_tokens`. Its converter preserves separate text blocks
  in this mode, including those inside tool results.
* `POST /apply-template` returns the display string `prompt` and ordered `segments`.
  Each pair `[end_byte, allow_special]` marks the exclusive UTF-8 byte end of a
  segment and its permission to recognize controls. For text-only input, send
  the string as `content` together with `segments` to `POST /tokenize` for the
  same IDs. Ends must increase on character boundaries and cover all bytes.
  Sending just `content` retains whole-string tokenization with `parse_special`.

### Chat options and endpoints

With `tool_choice: "required"` or a named function, the server starts the call immediately,
even when the request enables thinking. Use `"auto"` for reasoning before a possible call.
An unknown function, a forced call without tools or a forced call combined with
`continue_final_message` returns HTTP 400. Once a tool call starts, its arguments are
outside the thinking budget.

Chat `response_format` with `json_object` or non-strict `json_schema` is best-effort
extraction. It strips an opening Markdown fence and can remove text after an
initial object or array. A stream uses bracket tracking. Either transport can
return invalid JSON, a truncated value, an array, leading prose or a value with
the wrong types. Parse and validate the result before using it. Strict response
schemas, Messages structured output formats and strict tool definitions return
HTTP 400 before inference. The sampler does not enforce a grammar.

Endpoints: `/v1/chat/completions` (streaming and tool calls), `/v1/models`, `/tokenize`,
`/apply-template`, `/metrics`, `/slots`, and Anthropic's `/v1/messages` (with `count_tokens`), which
Claude Code speaks. `thinking_budget_tokens` caps the reasoning, as in llama-server. `--reasoning-budget N` gives a
request without one a budget of N tokens, at most three quarters of its `max_tokens`, and `--no-tools-note`
tells a request that has neither tools nor a system message that it has none.

### Prompt progress

Send `"stream": true` and `"return_progress": true` to `POST /v1/chat/completions`
to receive progress before the first generated token. Each update is a normal
chat chunk with an empty delta and a top-level `prompt_progress` object.

```json
{"choices":[{"index":0,"delta":{},"finish_reason":null}],"prompt_progress":{"total":42000,"cache":30000,"processed":34000,"time_ms":8500}}
```

`total` counts the entire rendered prompt. `processed` includes the `cache` tokens
reused from the prefix, so the percentage is `100 * processed / total`.
`time_ms` measures elapsed prompt processing time, excluding queue and model
load time. The final update reaches `total` before any generated text.

### Execution slots

`GET /slots` returns one object per configured execution slot, in order from
`id` 0 through `capacity - 1`. The array keeps its length when the model is
loading or unloaded. Check `GET /health` for readiness. Read these server-wide
counts **once** from any entry in a response.

| Field | Meaning |
| --- | --- |
| `capacity` | Configured number of resident sequences (`--seqs`). |
| `active` | Slots assigned to requests, including prefill and decode. |
| `queued` | Accepted generations waiting for a slot. All requests can be waiting during load. |
| `pending` | `active + queued`, also reported by `/health`. |
| `decode_width` | Number of slots selected for the current decode step, from zero to two. Read once per response. |

For example, with five accepted requests and two occupied slots, **both**
entries report `capacity=2`, `active=2`, `queued=3` and `pending=5`.
With five occupied slots and two waiting jobs, all five entries report
`capacity=5`, `active=5`, `queued=2` and `pending=7`. A slot stays active
between turns. Its `is_decoding` flag is true only during a selected decode
step. Polling can miss a step. Use `timings.pair_rounds` to count shared
rounds after the request finishes.

Finished requests, parked conversations, status queries and rejected requests
do not count. A disconnect releases its place when the worker handles it.

Each slot reports its own `is_processing`, context size `n_ctx`, request
`id_task`, prompt counts (`n_prompt_tokens`, `n_prompt_tokens_processed`
and `n_prompt_tokens_cache`) and committed output count
`next_token[0].n_decoded`. Processed tokens include the reused prefix.
These values need no streaming flags. Free slots have zero request IDs and
token counts. Track `id_task` when polling because a later request can reuse
the same slot. A slot identifies an execution place, independent of client identity.

### Streaming Messages usage

In a streamed `POST /v1/messages` response, `message_start.message.usage`
gives a provisional count of the full rendered prompt. The worker reports
actual prefix reuse in the final `message_delta.usage` before `message_stop`.

| Event for a 10,000-token prompt | `input_tokens` | `cache_read_input_tokens` |
| --- | ---: | ---: |
| `message_start` | 10,000 | 0 |
| Final `message_delta` after reusing 8,000 tokens | 2,000 | 8,000 |

Replace the initial counts with the final values for that stream. Never add
the two events. The final fields count newly processed input, reused input
and generated output (`output_tokens`), respectively matching `prompt_n`,
`cache_n` and `predicted_n` in the worker timings. Treat usage as incomplete
if a stream ends with an error, disconnects or lacks final counts.

### Server lifecycle

`POST /unload` waits for earlier jobs to finish and releases the model from GPU
memory. It returns `{"ok":true}` once the worker has unloaded the model or confirmed
it was already unloaded. The server stays up. The next chat reloads the model,
so a successful response does not reserve the card for another application.
Driver memory counters can lag behind the worker. Check available VRAM before
starting another workload. If the worker is unavailable, the request returns HTTP 503.

After a session, cancellation or retryable load failure the worker checks all tracked heaps and drops the
Vulkan device. With a Linux VRAM counter it waits up to two seconds for
usage to return within 256 MiB of the pre-load value. Another workload can
delay or prevent confirmation. Failure to confirm returns 503. On Linux
the worker also discards resident GGUF pages when it has unique access.
The server retains read-only mappings for reload. OS page cache is separate.

POST /sleep closes inference admission and queues release behind previously
admitted jobs. Both chat APIs return 503 with engine_asleep and instructions
to POST /resume. GET /health reports asleep while this gate is closed.
Health and metadata remain available. Resume reopens admission without
loading. An overlapping resume can reopen the gate before release finishes.
Sleep shares the unload slot. Its default wait is 60 seconds. A positive
--unload-timeout sets both waits. HTTP 504 or client disconnect during sleep
keeps the release queued and the gate closed until resume. Set a finite
timeout for ordinary unload when jobs may run long.

On SIGINT or SIGTERM the Linux server drops connections, cancels requests
and joins its engine worker. A stopped process releases mappings and the
listener. SIGHUP and a hard kill have no graceful teardown, the driver frees the card. Checkpoint publication and
restart are covered separately in the [resource report](resource-integrity-report.md).

`GET /health` includes `loaded` and `pending`. The latter counts queued and
running generation requests. A server that is preloading can report both
`loaded: false` and `pending: 0` until the model is ready.
Lazy loading, idle unload and a temporary shortage of VRAM leave health at HTTP 200.
After a refused load for insufficient memory, the response includes `load_refused: true`
until a successful load. This reports the last attempt. Memory may already be available
again. `crimson agent doctor` reports the last probe under `engine.availability`.
Even `loaded` leaves inference untested. Only a completed request establishes that
the worker could serve that request.

On a device memory refusal the local agent lists up to five large AMD allocations
(at least 256 MiB each) visible under the same Linux user. Each line gives the
executable, PID, MiB and PCI device. Shared allocations may overlap. The agent
suggests `POST /unload` for an idle standalone server or `/sleep` inside a private
native chat. Verify the process and endpoint before acting. No process is stopped
automatically. These local details stay out of HTTP responses and session records.

After a fatal engine error or worker exit, both `/health` and `/` return HTTP 503
with `"status":"stopped"`. Check the logs before restarting. The server checks
the Vulkan loader and device selection before listening. `--print-config` skips this check.

The default is one generation at a time. Experimental `--seqs 2` lets two cached text
requests run together. Image requests and requests with `"cache_prompt": false` run
alone. See [sizing the multi-agent cache](#sizing-the-multi-agent-cache) before
enabling the second slot. For more text clients, see
[rotating resident sequences](#rotating-resident-sequences).

The server admits eight concurrent POST requests including queued jobs
and open chat streams. Unload has one separate slot. A full queue returns HTTP 503
with `Retry-After: 1`. If the unload client disconnects or times out while queued,
the worker skips the abandoned command. Teardown already in progress finishes. Each turn allows up to
16,384 image embeddings. Messages between assistant replies share that limit.
Images from earlier turns still count toward the context and the request body limit of 64 MiB.

### Conversations on disk

Linux servers can save eligible conversations when releasing the GPU. This is
**off by default**. Give a single trusted server its own local directory.
Use one or two slots with speculative decoding. This example starts a single slot.

```sh
crimson server --offline --seqs 1 --spec 2 \
  --disk-cache "$HOME/.local/state/crimson/conversations" --disk-cache-gib 40
```

With `--seqs 2`, each resident history has its own file. The server saves
both eligible histories and any eligible parked ones on an orderly shutdown.
After restart, either slot can accept either history. The server checks
both resident prefixes and the parked ones before reading a file. It
prefers an empty slot and never evicts a running request. Replacing an
idle history with a disk entry requires enough room to park it. Without
room, the normal request path can still compute the prompt.

The host cache and disk quota have separate limits. Both slots share
each limit. With Q8 and 523,775 saved tokens per slot, the two files
use about 12.49 GiB with one checkpoint each and 13.11 GiB with six.
A 13 GiB **disk** quota can evict the older history. Allow 16 GiB for
the pair and extra free space for temporary files. These estimates use
the [file format and index test](../crates/server/src/engine_worker/disk/tests.rs)
with sparse payloads. Inspect the [two-slot memory plan](#planning-for-512k-and-1m-on-smaller-hosts)
first. Switch off parking with `--park 0` if the two slots are sufficient.
On a constrained heap, the fixed mirror can stream one saved prompt
checkpoint per slot through a shared 4 MiB buffer.

For two 512K slots, add `--disk-cache "$cache" --disk-cache-gib 16` to
the [memory planning command](#planning-for-512k-and-1m-on-smaller-hosts)
with a private directory as shown in the [restart check](#reproduce-a-two-slot-restart).
Verify `disk_cache.mode` is `stream` and check disk space before removing
`--print-plan`.

Keep sending the full conversation after a restart. On a matching request the
server compares the available RAM prefix with compatible disk checkpoints. It
can restore a point before the end of the shared prefix and compute the rest.
A short match or a slow read may cost more than prefill. The cache considers
histories with at least 4,096 fed tokens and requires at least 1,024 tokens of
additional reuse. An identical prompt still needs a final input token.

* The server saves live and eligible parked histories during orderly teardown,
  including `POST /unload`, idle unload and normal SIGTERM. Give a service manager
  enough time for export and synchronization. A crash can lose changes since
  the last successful save. Incomplete writes cannot become a restore point.
* **Treat the directory like a transcript.** Files contain recoverable prompt
  and response token IDs and decoder state. They are unencrypted. Keep the
  directory out of version control, backups and synchronized folders if these
  are shared. Stop the server before deleting its files. Send
  `"cache_prompt": false` on a private request to bypass lookup, reuse and
  persistence for that turn. This does not erase older public histories.
* The directory must belong to the server user with mode 0700. Files must be
  private regular files with mode 0600 and one link. Use a path without
  symlinks. A directory lock prevents concurrent workers from sharing it.
  On setup failure the server logs the reason and disables disk persistence.
* The quota is **1–4,096 GiB**, default 40, shared across recognized v3
  profiles. Recent use wins. A complete replacement may need temporary free
  space beyond that quota. A long Q8 conversation costs about 12.7 kB per
  token plus up to six checkpoints of about 66 MB each. F16 needs more.
  Plan free space for both old and new files and the rest of the system.
* Each start hashes all mapped model and table bytes in parallel. This changes
  the cache key, so conversations saved with the previous serial hash are skipped.
  With `--hash-weights`, a reporting cache miss can cause a second read.
  The executable, physical Vulkan adapter and driver,
  projector, actual kernel selection, placement and cache layout determine
  compatibility. A different profile can coexist until quota eviction. Old
  versions are skipped. A SHA-256 checksum covers each 4 MiB block and its
  position. Use a trusted directory even with these integrity checks.
* This mode requires MTP, one or two sequences and the Linux file backend.
  Three or more slots, `--spec 0`, a native checkpoint owner and H20 side mode
  disable it. Strict prefill, private native checkpoint and side requests have
  separate policies. Text requests with active tools at temperature zero use
  strict prefill to match an empty session. They bypass disk restore and
  export. Their timings can report `other_policy` even with caching enabled.
  Images require the same projector and matching content.

#### Check an actual restore

Use `--print-plan` with the intended launch options to check admission. It
opens Vulkan unless a raw `--heap-snapshot FILE` is supplied. Inspect
`disk_cache.mode`, `available`, `points`, `staging` and `peak`. The optional
transfer budget can be refused even if inference fits. Inspect
`GET /v1/models` after loading for the actual placement, resource counts and
`disk_cache` settings.

For a non-streaming response, check `timings.disk_cache.source` and `reason`.
A measured hit has `source=disk`, `reason=hit`, a positive `point` equal to
`timings.cache_n`, and transferred bytes. Add `timings.prompt_n` to
`timings.cache_n` to recover the full prompt count. A RAM hit, a readable
file and a successful admission plan each measure something different.
Cold prefill may round differently from a continued conversation. Compare
restored output against the same uninterrupted continuation.

#### Reproduce a two-slot restart

Use a source build, the same local weights and an empty private directory
on each new test. Select an unused loopback port. Start this server from
the repository root and keep the same directory for all three launches.

```sh
cache=$(mktemp -d "$HOME/.crimson-pair.XXXXXXXX")
target/release/crimson-server --offline --host 127.0.0.1 --port 8090 --preload \
  --ctx 65536 --seqs 2 --kv q8 --spec 2 --margins 0.5,1 --park 0 \
  --host-cache-budget 1 --disk-cache "$cache" --disk-cache-gib 1
```

In a second terminal, wait for the model to load before each step. Use
a fresh path for `reference` outside the cache directory. Between steps,
send SIGTERM to the test server, wait for it to exit, then rerun the
server command above with the original `"$cache"`. Keep the executable
unchanged.

```sh
reference="$(mktemp -d "$HOME/.crimson-reference.XXXXXXXX")/pair.json"
python3 -IB tools/check_disk_pair.py prime "$reference"
# Restart the server, then request the two histories in reverse order.
python3 -IB tools/check_disk_pair.py restore "$reference"
# Restart it again, then request both together.
python3 -IB tools/check_disk_pair.py pair "$reference"
```

On an RX 7900 XTX with UD-IQ4_XS, each restart reused 9,152 of 9,153
tokens in one conversation and 9,439 of 9,440 in the other. The check compares
response digests, confirms distinct slots and verifies that the next identical
requests use RAM. The concurrent step also requires paired decode rounds.
We repeated the check with `--ctx 262144 --kv-hot 4096 --host-cache-budget 7`
in place of the corresponding options above. The small GPU ring forces both
prompts to use host KV. Both restarts returned the same output token IDs.

A separate test build let these two 256K slots use the fixed mirror and
capped the reported host heap at 9,472 MiB. Both slots used the same
4 MiB transfer buffer. Across the regular and constrained 256K checks,
all 3,072 output IDs from 24 responses matched the reference for their
prompt. Production builds restrict the fixed mirror to two 512K slots
or one 1M slot.

The [engine test](../crates/engine/src/spec/session/disk/tests/pair.rs)
uses two 32K slots with 4K Q8 rings and checks the first logits and
generated IDs after a failed transfer in one slot. These short tests
exercise the restore path. They do not measure two full 512K histories.

### Optional components

Omit `--mmproj` to keep vision off. With `--spec 0` the server skips
the MTP revision digest, upload of block 40, draft tensor addresses,
MTP prefill and drafting. Shared tensor metadata, kernels and the common
  cache layout remain. An explicit `--hash-weights` identifies the entire file;
  its digest is reused while the file identity is unchanged.
The server itself starts no agent and saves no native prompt checkpoint.

Leave `AMD_DECISION` unset or disabled for the ordinary path. With
`auto` a decision build attempts local advice only when the bundle and
weight hashes validate. Otherwise deterministic defaults apply and
`decision_fallback` indicates why. Enforce mode refuses an unavailable
controller. Shadow and advise retain advisory semantics.

Diagnostic records have a generated request ID, API route, reason, prompt,
reused and generated token counts, reasoning budget, queue time, compaction,
agent count, outcome and fallback. Unknown fields are null. The server
cannot infer agent count or client compaction from arbitrary HTTP requests.
The records omit prompts and model output. Ordinary startup logs still show
local paths. Keep stderr private. Round logs use a separate regular file. `--round-log`
adds about 250 bytes per decoding round, holds no text and is never shortened or deleted by the server.
A log that cannot be written, as on a full disk, loses lines and does not stop the server.
GGUF targets, including renamed weights, are rejected.

## Automatic defaults

After [selecting a model](setup.md#model-selection), the server applies the measured
profile for its verified GGUF layout. Both Qwen4-35B-A3B `UD-IQ4_XS` revisions use
131,072 tokens, Q8 K/V, F16 prefill and a 40,960-token shortlist.
An eligible RX 7900 XTX solo text load automatically uses twelve-column verification,
up to three MTP drafts, a draft bridge and longer source matches. The fallback uses
four columns and two drafts. Explicit speculation flags or environment settings retain
manual control. See [solo decoding and file edits](solo-edits.md) for the selection rules,
the pre-load report and the effective settings after load.
With `--mmproj`, text requests still qualify after loading the projector. Image requests use four columns.

Each flag overrides one setting. For example, `--ctx 65536` selects F16 K/V and F16
prefill automatically. Adding `--kv q8` keeps F16 prefill.
An explicit `--prefill` takes priority over both the environment and automatic selection.

```sh
target/release/crimson server --print-config
target/release/crimson server --ctx 65536 --kv q8 --temp 0 --print-config
```

`--print-config` emits JSON and exits before opening a GPU or a listening socket.
The `sources` object records how context, KV, draft policy, prefill, sampling,
cache limits and idle timeout were selected. For instance, `--prefill` overrides
`PF_F16`, and `PF_MAX_TOK` can set the chunk. Window prefill takes precedence
over both. Supply exactly two finite margins for `--spec 2` or three for `--spec 3`.
Explicit `--call-margins` needs three finite values, active drafting and automatic suffixes.
Conflicting on/off switches and duplicate flags are errors.
The automatic prefill chunk size stays null until the server can check available VRAM.
A running server reports its profile and settings under `meta.engine` in `GET /v1/models`.
After load, `prefill_batch_tokens` gives the effective upper limit for routed experts.
The `xtx_prefill` field identifies the V7 kernel family in the placement plan and on the loaded server.
The same field applies on the Radeon AI PRO R9700. See `resources.hardware` for the device name.
A batch width equal to `prefill_chunk_tokens` means one chunk per call. See the [batch checks](../bench/PROTOCOL.md#expert-batches).

For thinking mode, valid GGUF `general.sampling.temp`, `top_p` and `top_k` hints override
the model card defaults. Plain answers and forced tool calls keep their own presets.
Sampling flags apply to all modes. A request can still override individual sampling fields.

## Server options

`crimson server --help` lists every option; an option it does not know is refused. The ones
most often needed:

| Flag | Meaning |
| --- | --- |
| `--offline` | Require a numeric loopback listener. Inference works as usual. See [offline scope](setup.md#offline-operation-and-storage). |
| `--diagnostics` | Write a schema 1 JSON record to stderr on generation completion, including failure or disconnect. |
| `--model FILE\|DIR` | select the first shard directly or search a particular directory |
| `--ngram FILE` | Override the [host n-gram table](setup.md#choosing-the-host-n-gram-table). Takes priority over `AMD_ENGINE_NGRAM`. |
| `--hash-weights` | Report SHA-256 values of the effective weights at startup for benchmarks. Off by default. Benchmark digests are cached by path and file identity in `~/.cache/amd-engine/sha256.json`, shared with `benchrun`. A changed file is hashed again. With conversation persistence enabled, the server always hashes the current mappings directly. |
| `--print-config` | preview the selected model and settings without loading the GPU |
| `--ctx 65536 \| 98304 \| 131072 \| 262144` | context size (default 131072). `16384` and `32768` also leave more VRAM to the desktop. |
| `--experimental-context` | Allow 393,216, 524,288, 786,432 or 1,048,576 positions with Q8 and a successful memory check. Only 524,288 also accepts two sequences. See [capacity and retrieval](context-compression-report.md) and the [guarded XTX launcher](xtx-context-checks.md). |
| `--confirm-context N` | Required to serve 786,432 or 1,048,576 positions in this experimental build. Supply the exact `--ctx` value without separators. Planning with `--print-plan` needs no confirmation. |
| `--kv q8 \| f16` | Defaults to F16 through 65,536 tokens and Q8 above that, before dividing the context between sequences. Pin the same format for comparisons. |
| `--kv-hot N` | With a tiered context of 262,144 or more or with `--experimental-seqs`, set the GPU ring positions **per sequence**. Accepts multiples of 1,024 from 4,096 to context minus 1,024. Omit for automatic placement. |
| `--seqs N` | Number of resident conversations (default 1). With 2, both keep the full 262144 context. Smaller contexts are split in half. Values 3 through 5 require `--experimental-seqs`. |
| `--experimental-seqs` | Rotate three to five cached text requests on the RX 7900 XTX. Requires `--kv q8` and `--ctx 32768` or `--ctx 65536` **per sequence**. |
| `--host ADDR`, `--port N` | where to listen (127.0.0.1, 8090) |
| `--device INDEX\|NAME`, `--list-devices` | which card to open, if the default (the RDNA3 card with the most VRAM) is not the right one |
| `--host-expert-layers N` | experimental host placement for routed expert weights, 0 to 40 (default 0) |
| `--auto-host-experts` | [Experimental placement](rdna3-placement.md) keeps the first successful layer count across reloads. Uncapped RX 7900 XTX stays at zero. Conflicts with an explicit count. |
| `--spill-order IDS` | Optional comma-separated permutation of 0 through 39. The selected layers are the first N entries. |
| `--vram-cap-mib MIB` | Test ceiling per local physical heap. Overrides `AMD_ENGINE_VRAM_CAP_MIB` (1–262144 MiB). Does not limit other applications. |
| `--print-plan` | Print admission JSON and exit before upload. Uses Vulkan unless a heap snapshot is provided. |
| `--heap-snapshot FILE` | Inject raw heap data offline with `--print-plan` only. |
| `--spec 0…3` | Pin MTP depth. Omit for automatic selection. Use 2 for the previous default or 0 to disable speculation. |
| `--shortlist N` | Static draft tokens, including control tokens (default 40,960). Use 0 for the full vocabulary or at least 4,096. The server rounds available unique IDs down to whole groups of 4,096 and reports the effective count in `/v1/models` under `meta.engine.shortlist`. The 8,192 recent-token slots are separate. With `--spec 0` the count is zero. |
| `--preload` | load the model into VRAM at start instead of with the first chat request |
| `--park N` | keep up to N conversations in host memory alongside the resident conversations (0–64, default 3). Set to 0 to disable parking. |
| `--park-budget GIB` | shared budget for parked token IDs, checkpoints and packed caches (1–1024 GiB, default 4). Tiered host planes are separate. |
| `--host-cache-budget GIB` | optional limit on host KV and checkpoint buffers (1–1024 GiB), including resident and parked planes, packed caches, spares and temporary overlap. The Vulkan heap reserve still applies. |
| `--disk-cache DIR` | Linux only. Save eligible conversations in a private local directory during teardown. Off by default. [Details](#conversations-on-disk) |
| `--disk-cache-gib N` | quota for recognized conversations across profiles (1–4096 GiB, default 40). Requires `--disk-cache`. Allow extra room for temporary files |
| `--idle-unload SECONDS` | free the card after this long without a request. Zero disables idle unload. |
| `--unload-timeout SECONDS` | Return HTTP 504 after this wait. Zero or omitted waits indefinitely. |
| `--reasoning-budget N` | Default thinking limit. Zero ends thinking immediately and -1 disables the default. |
| `--alias NAME` | the model name in responses (default `amd-engine`), for clients that expect a particular one |
| `--temp`, `--top-p`, `--top-k`, `--presence-penalty` | override the profile for requests that leave the field out |
| `--prefill f16\|dense\|split` | If unset, use `PF_F16` when provided, otherwise `f16` with either cache format. |
| `PF_MAX_TOK` (environment) | override the automatic prefill chunk size with a multiple of 64 from 64 to 2,048 in the standard build |
| `PF_PLE_READAHEAD` (environment) | Off by default. On Linux x86-64, set `1` to check the bundled IQ4_NL table for missing pages and request them ahead of CPU reads. Measure both the first request and later requests before enabling it. |
| `PF_XTX_PREFILL` (environment) | V7 uses 2,048-token F16 chunks. It defaults to on for 8,192-token batches on the RX 7900 XTX and for 2,048, 4,096 and 8,192 on the Radeon AI PRO R9700 (RADV GFX1201). `0` disables the kernels and restores the one-chunk default. An explicit batch setting takes precedence over that default. `1` still respects device, format, ring, tuning and memory checks. |
| `PF_BATCH_TOK` (environment) | Compatible RX 7900 XTX and Radeon AI PRO R9700 (RADV GFX1201) loads default to `auto` with 2,048-token F16 chunks. The planner tries 8,192, then 4,096 and finally one chunk. `0` keeps one chunk. `4096` and `8192` set explicit limits. Cancellation takes effect at the next batch boundary. |
| `--mmproj FILE` | Enables `image_url` parts with base64 data URIs. The server keeps as many projector weights as fit on the card while leaving `--vision-reserve` MiB (default 256) free. It streams the rest from host memory. |
| `--image-min-tokens N`, `--image-max-tokens N` | Per-image resize targets from 8 to 4,096. Both default to 1,024. The default llama.cpp rounding can cross either target. |
| `--image-strict-max` | Enforce the upper target on each image. Off by default. See [image token counts](#image-token-counts). |

### Image token counts

The projector uses one token per 32 × 32 pixels of the resized image. With the
default targets, a 1360 × 768 image rounds up to 43 × 25 cells (1,075 tokens).
A 1361 × 768 image rounds down to 42 × 24 cells (1,008 tokens).

Use `--image-strict-max` for a hard limit. Both examples then use 1,008 tokens.
Only images above the upper target are resized differently. The server fits
the original aspect ratio to the token budget and rounds each side down to
whole cells. This can go below the lower target and change the model's answer.
If the shorter side would have zero cells, the server returns HTTP 400.

To check a request before generation, send its messages to `POST /apply-template`.
For requests with images, `image_tokens` gives the total number of image cells.
Chat completions report the same count in `usage.prompt_tokens_details.image_tokens`.
For streams, set `stream_options.include_usage` to `true`. This count includes
cached images and already contributes to `usage.prompt_tokens`. It excludes the
surrounding vision tags and any `<|image_pad|>` written as text.

In `GET /v1/models`, `meta.engine.image_tokens` lists the minimum target,
maximum target and tower capacity. `meta.engine.image_strict_max` shows whether
the upper target is enforced. The tower capacity and the per-turn limit of
16,384 image cells apply in both modes.

### Comparing context sizes

The startup log shows the configured context, the effective KV format, and the
context and GPU capacity of each sequence. `/v1/models` reports the same under
`meta.engine.ctx` (the `--ctx` value) and `meta.engine.seq_ctx` (one sequence's
context). For example, use `--kv q8 --seqs 1` with both `--ctx 98304` and
`--ctx 131072` for the same prompt. Keep the prefill chunk size and cache reuse
fixed as well.

At `--ctx 262144 --kv q8` one sequence gets a 106,496-token GPU ring by
default. Two sequences get 41,984 each. With spare VRAM, adding
`--seqs 2 --kv-hot 65536` increases each ring to 65,536 positions at a
combined cost of about 538 MiB extra VRAM. Host history still covers the
full context. Larger rings also move the length at which parking hands
over the host planes. The server can fail to load if the extra buffers
exceed the GPU budget. Do not combine `--kv-hot` with the test variable
`KV_HOT`.

#### Planning for 512K and 1M on smaller hosts

Two 524,288-token slots and one 1,048,576-token slot each require a
total of **11,968 MiB** of host KV in Q8. Reducing `--kv-hot` saves VRAM.
The host copy still covers the full window.
Start with `--kv-hot 65536` per slot. The 261,120-position ring
reported for a different 1M setup exceeded the simulated device
budget here with the BF16 projector. Plan larger rings on your own GPU.

Run `--print-plan` with the same model, projector, device, slots and
cache options as the server. Compare `need.host` with `snapshot.host.free`
(the Vulkan host heap) and `need.ram` with `snapshot.ram` (available
physical memory subject to cgroup limits). A machine can have room in
one budget and fail the other. The plan includes reserves and peak
scratch space. Driver usage varies, so the worker checks again at load.

For example, to check a two-slot text configuration, use the following
command with your local weights.

```sh
crimson server --offline --experimental-context --ctx 524288 --seqs 2 \
  --kv q8 --kv-hot 65536 --spec 3 --shortlist 24576 --margins 0.5,1,2 \
  --park 0 --host-cache-budget 13 --print-plan
```

For one 1M slot, replace `--ctx 524288 --seqs 2` with
`--ctx 1048576 --seqs 1`. Include `--confirm-context 1048576` when
serving. To check a projector, add `--mmproj /path/to/mmproj-BF16.gguf`
and the same `--vision-reserve` you plan to use. To replay a budget
without opening Vulkan, pass a [heap snapshot](rdna3-placement.md)
to `--print-plan`.

With manual placement, all experts in VRAM and `--park 0`, the planner
can select `buffers.fixed_mirror` on a tight host heap.
This path keeps at least **2 GiB** free on the separate Vulkan host heap
and still allows **4 GiB** of physical RAM beyond the n-gram mapping,
projector, KV and scratch requirements. Check `buffers.host_heap_keep`
and `buffers.system_keep`. The worker checks both limits before allocating
the mirror and before pinning the n-gram table. A 32 GB machine can still
have insufficient free RAM.

When both budgets allow, the fixed mirror reserves **one prompt checkpoint
per slot** at load time. Check `buffers.prompt_checkpoints`. If the full
set does not fit, the worker can still serve without checkpoints. Expect
repeated or edited prompts to require more prefill in that case.

We replayed the [small-host report in #33](https://github.com/Maggus407/Crimson/issues/33#issuecomment-8163767478)
with an offline snapshot of 15,950 MiB free on the host heap and 30 GiB
of available RAM. These figures use UD-IQ4_XS with its bundled n-gram table,
a 65,536-position GPU ring per slot, the settings above and a 2,048-token
prefill chunk with an 8,192-token expert batch. Vision uses the BF16
projector and a 1,024 MiB device reserve. Values are rounded up to MiB.
The last two columns include a prompt checkpoint for each slot. This
table assumes disk persistence is off.

| Window × slots | Projector | Original heap | Minimum heap | Heap with checkpoints | System RAM with checkpoints |
| --- | --- | ---: | ---: | ---: | ---: |
| 524,288 × 2 | Off | 16,064 | 14,016 | 14,143 | 27,433 |
| 524,288 × 2 | On | 17,144 | 15,096 | 15,222 | 28,896 |
| 1,048,576 × 1 | Off | 16,064 | 14,016 | 14,080 | 27,242 |
| 1,048,576 × 1 | On | 17,144 | 15,096 | 15,159 | 28,705 |

With [disk persistence](#conversations-on-disk), the fixed mirror needs
an additional **4 MiB** of both heap and system RAM in the last two
columns. The buffer is shared between slots. With the BF16 projector
and two 512K slots, the offline plan needs **15,226 MiB** of host heap
and **28,900 MiB** of system RAM. Include the disk flags in the plan.
Check for `disk_cache.mode=stream`, one point and 4,194,304 bytes of
staging. If the full checkpoint set and the transfer block cannot fit,
`miss_budget` means inference can still run without disk reuse.

On an XTX with a larger host, a test build limited the reported heap
to exercise the fixed mirror. Both full-size text layouts without
checkpoints matched all 640 output tokens per layout against v0.4.0
on short requests. We also exercised the checkpoint path at reduced
capacity with text and BF16 images. Both the single- and dual-slot
checks matched all 648 output IDs per layout, including repeated
prompts. These tests cover allocation and reuse. Stability on a
physical 32 GB machine still needs verification.

A larger n-gram table increases RAM use. Check `buffers.host_warning`
and `buffers.park_target` when requesting parking. Parked KV, checkpoints
and active KV share `--host-cache-budget`. The n-gram table and projector
use additional memory. A 20 GiB budget cannot provide a full 16 GiB
shelf alongside an 11,968 MiB mirror. Start with `--park 0` if the
resident slots are sufficient.

For two slots or a projector, start with plain tiered prefill in a clean
environment. The explicit KV sweep profiles in [the XTX guide](c102.md)
require one text slot. In builds with KV sweep support, incompatible
explicit page counts or slot settings now fail during startup, including
lazy loading. A pinned sweep with no explicit page count or overlay can
still fall back.

### Prefill chunk size

For a Radeon AI PRO R9700, run `crimson server --list-devices` and select
the card with `--device INDEX`. Automatic device selection still looks for
RDNA3. A warning about an unverified card is expected on the R9700.
The automatic choice below concerns the prefill layout after device selection.

On the RX 7900 XTX and the Radeon AI PRO R9700 reported as
`AMD Radeon AI PRO R9700 (RADV GFX1201)`, the server selects **2,048 tokens**
for F16 prefill when the remaining memory budget allows it. After loading
the decoder and draft shortlist, it checks the device and BAR heaps and
keeps the configured device reserve. The default is **1,024 tokens** when
space is tight, on other cards or with split or dense prefill. An explicit
`PF_MAX_TOK` takes precedence. The allocation checks still apply.

`AMD_ENGINE_DEVICE_KEEP_MIB` sets the allocator headroom in MiB for this server
(default 256, range 64–262144). A smaller margin increases the risk of eviction
or a GPU hang when other applications allocate memory. Keep the default on a
shared desktop. The separate `--vision-reserve` can require more headroom.
`--print-config` reports `device_keep_bytes` and any `vram_cap_bytes`.

Use `PF_BATCH_TOK=4096` for shorter waits after a client disconnects or
`PF_BATCH_TOK=0` to stop at the next single chunk. On the R9700, both settings
keep V7 enabled when the other requirements are met. On the RX 7900 XTX,
the smaller widths continue to use the original kernels. The compact
16,384-token configuration remains XTX-only. To keep larger chunks while
disabling V7 and automatic batching, set `PF_XTX_PREFILL=0`. On the R9700,
`PF_MAX_TOK=1024 PF_BATCH_TOK=0` restores the previous chunk and batch sizes.

On Linux x86-64, `PF_PLE_READAHEAD=1` enables optional page checks for the
bundled IQ4_NL per-layer embedding table. This can reduce the first request's
latency when the table is missing from RAM. It can also slow down subsequent
requests while the table is partly cached. The default skips checks and hints.

For a full 8,192-token prompt gather, the reader samples 64 pages.
When at least eight samples miss, it asks the OS to read the required page
ranges ahead of the parallel gather. The following verification windows can need different
pages. The reader probes one head per group of the first token and requests
the window's pages if either probe misses. After four warm windows it checks
every 32nd window. A miss restores checks on every window for the rest
of the generation. Each new generation starts with its own counter.

Both paths reuse the gather buffer to sort page numbers. They still read
and decode every required row as usual, including if the OS declines a hint.
Replacement tables bypass these checks. Startup prefetch, locking and
memory budgets are unchanged. Any value other than `1` disables both paths.

The server reassesses the budget on each load, including after an idle unload.
While unloaded, `/v1/models` reports
`prefill_chunk_tokens` and `prefill_scratch_bytes` as `null` for automatic selection.
After loading, check both fields and `prefill_batch_tokens` under
`data[0].meta.engine`. For a comparison with the previous R9700 settings,
use these overrides with the same model and options. Set `--device` to the
R9700 index shown by `--list-devices`. This example uses index 0.

```sh
PF_MAX_TOK=1024 PF_BATCH_TOK=0 PF_XTX_PREFILL=0 PF_PLE_READAHEAD=0 \
  target/release/crimson server --device 0
```

Remove the four overrides and restart to restore automatic selection.
See [R9700 timings](benchmarks.md#radeon-ai-pro-r9700-prefill) for the
trade-off between throughput and the time to free a slot after a disconnect.

### Rotating resident sequences

On a Radeon RX 7900 XTX, first check whether three independent text
conversations fit. Use the same model and device for both commands.

```sh
target/release/crimson server --device '7900 XTX' --experimental-seqs --seqs 3 \
    --ctx 32768 --kv q8 --kv-hot 16384 --print-plan
```

Read `fits`, `short_bytes`, `need` and the available budgets in `snapshot`.
Only start a fitting plan. Remove `--print-plan` to serve it on loopback.
The worker checks the available memory again at load and after unload.
Changes in desktop VRAM use can affect the decision.

Each request keeps its sequence until completion or cancellation. A single
ready request decodes alone. The worker takes up to two ready requests in
FIFO order for one verify window and returns unfinished requests to the
back of the queue. With five continuously ready requests the order can be
AB, CD, EA, BC, DE. A pending prefill gets one bounded step after at most
four decode selections, or sooner if no request can decode. A turn change
keeps the active histories in their own slots. A later request can reuse a
free slot's prefix. Parking applies when replacing inactive histories.

| `--seqs` | Example `--kv-hot` | Total positions at 32K per slot | Total positions at 64K per slot |
| --- | --- | --- | --- |
| 3 | 16384 | 98,304 | 196,608 |
| 4 | 12288 | 131,072 | 262,144 |
| 5 | 10240 | 163,840 | 327,680 |

The examples are starting points for planning. Omit `--kv-hot` to request
full device KV, which may exceed the available VRAM. A ring keeps recent
positions on the GPU and allocates full Q8 planes in host memory. At five
slots these planes alone take 1,870 MiB for 32K or 3,740 MiB for 64K.
Also allow for checkpoints, parking, weights and scratch space. Use the
flag for rotation and leave the `KV_HOT` environment override unset.

Check `seqs`, `seq_ctx`, `total_ctx`, `kv_hot`, `max_decode_width` and
`experimental_seqs` in `--print-config` or `/v1/models` under
`data[0].meta.engine`. A request must fit its prompt and requested output
in `seq_ctx`. An excessive output limit returns HTTP 400. The server still
admits up to eight HTTP requests, including waiting jobs and open streams.

Keep prompt caching enabled. Image inputs, private uncached requests,
host expert offload, swarm routing, side jobs and explicit native checkpoint
controls are unsupported here. Use the existing one- or two-slot modes for
their respective workloads. For synthetic isolation and admission checks,
see [the rotation tests](../tools/multiagent/README.md#resident-rotation).

### Sizing the multi-agent cache

Each request has its own token allowance. A child can fill its context even if the
parent is near its limit. The parent still needs room for the child's result when
you send that result back. At the limit the server returns HTTP 400. With one
position left it allows one output token.

When space runs out, the server weighs the tokens a replay would cost against
how recently it used each conversation. A long main conversation can outlast short
branches. On a full shelf the server skips parking an old prompt when it detects
a history edit that retained recent text. This is a heuristic because the API has
no conversation identifier. A complete replacement may look like a new conversation.
Short histories on the tiered cache reserve space in groups of 1,024 tokens so
the next turn can reuse the previous allocation. Both budgets include this padding.

If `cache_events` shows evictions with `reason: "shelf_budget"` and you have
RAM to spare, try `--park-budget 16`. Raise `--park` for `"shelf_count"` evictions.
[Matthew Lenz (@matthewlenz)](https://github.com/matthewlenz) contributed both
options in [PR #9](https://github.com/Maggus407/AMD-Engine/pull/9).
In his single-card test with three sub-agents, raising the budget from 4 to
16 GiB reduced full rereads of the main 95K-token prompt from three to zero.

With one resident slot, two conversations longer than the on-card KV ring can
trade places directly. Only one such conversation fits on the shelf at once.
An unrelated third request can evict the parked parent even with unused shelf
space. Its next turn then has to read the prompt again. Look for an `evict`
event with `reason: "handover"`. Increasing `--park` alone cannot prevent it.
For two long conversations and occasional side requests, see the
[one-slot and two-slot tests](../tools/multiagent/README.md).

At `--ctx 262144 --kv q8 --seqs 2` the resident KV planes alone require 5,984 MiB
of RAM. A parked long conversation or a spare set of planes adds another 2,992 MiB.
Allow room for checkpoints and copies on top of that. The server rejects a host cache
limit below the resident minimum before loading the model. During a request it can
release unused buffers, skip a checkpoint or decline to park a conversation. A
refused park leaves the other parked conversations intact. Later requests may
have to read more prompt tokens again.

The two budgets overlap. `--park-budget` counts the contents of the shelf, including
the parked token IDs. `--host-cache-budget` counts the requested sizes of Vulkan host
cache buffers. Leave additional RAM for model pages, the n-gram table, token IDs,
allocation overhead and other processes.

Check `/v1/models` under `data[0].meta.engine` for `park`, `park_budget_bytes`,
`resident_host_kv_bytes` and `host_cache_budget_bytes` (null when omitted).
Chat responses include the following fields under `timings`, also in the last
streamed chunk.

- `cache_events` lists parking attempts, evictions and restores in order. A park
  reports its reason, sequence length, unthinned charge, previous shelf bytes,
  handover mode and whether it changed older entries. An eviction identifies the
  victim length. A restore with `branch: true` and `retained: false` consumed the
  original entry even if `evicted_n` is zero.
- `cache_memory` is a snapshot for the whole decoder. `total_bytes` includes the
  resident, spare and parked planes, active and free checkpoints and packed
  payloads with parked checkpoints. `shelf_bytes` counts the parked payloads and
  token IDs. `peak_bytes`, `reclaimed_bytes` and host cache cap `refusals` cover
  the time since the model loaded. `park_refused` applies to this request.
- `pair_rounds` counts actual shared decode rounds for this request. A shared
  round appears on both requests. `prefill_wait_ms` measures time spent
  waiting in decode while the other request runs a prefill turn.

The opt-in coding harness sends `swarm_pair` only for concurrent A and B
requests. The tag contains a matching 64-digit hexadecimal `group` and
distinct `role` values A and B. When at most 2,048 prompt tokens remain,
the worker can schedule the sibling prefill before the usual 256-token
decode threshold. An explicit `DUO_LONG` overrides this policy. The
`sibling_rounds` timing counts shared windows with that matching peer.
The tag grants no cache access and requires no `AMD_SWARM` setting.

The [SWARM experiment](../tools/multiagent/README.md#swarm-experiment) adds
optional scheduling hints for cacheable text on a dedicated loopback server.
Leave `AMD_SWARM` unset for normal service. The cache is process-wide. Only
run the experiment with one trusted local user.

When a client disconnects, the worker releases its share of the admission
permit when it handles the cancellation.
`/metrics` reports queued or running jobs in `amd_engine_requests_pending`.
`amd_engine_requests_disconnected_total` counts jobs whose client was gone when
the worker finished successfully. Engine failures are counted separately.

## Qwen Code

[Example provider configuration](../tools/qwen-code/settings.json) for the `qwen` CLI.
The example uses a router on port 8080. For a direct connection change the base URL
to `http://127.0.0.1:8090/v1`.
