# Qwen 35B for Mac

Run **Qwen4-35B-A3B** locally on Apple silicon. Use the model from [Terminal, Python or HTTP](#use-c6-without-the-app), a [Mac app](#mac-app) or [browser chat](#chat). This independent text preview includes the decoder, conversion tools and optional benchmarks. The decoder loads expert weights from storage as needed. It computes all eight selected experts at every layer.

**[Download the Mac runtime](https://github.com/RishTheFish21/qwen35-mac/releases/tag/v0.1.0-preview.2) · [Prebuilt C6 model](https://huggingface.co/RishTheFish/Qwen4-35B-A3B-C6-Mac) · [Installation](#install)**

Allow **36 GiB free** (about 39 GB in Finder) for the recommended installation. The `prebuilt` command downloads the finished model from Hugging Face. You can skip local conversion.

[RAM requirements](#ram-requirements) · [Context](#why-chat-uses-16k-context) · [Local API](#use-c6-without-the-app) · [Mac app](#mac-app) · [Browser chat](#chat) · [Original Qwen vs C6](RESULTS.md) · [Contribute a test](CONTRIBUTING.md) · [Model sources](NOTICE)

## RAM requirements

**Tested on a 24 GB M5 MacBook Air.** A 16 GB Apple silicon Mac is an experimental target. We still need [results from a physical 16 GB Mac](CONTRIBUTING.md). The model can run with less unified memory than its **29.77 GiB** of text weights because it reads selected weights from SSD as it goes.

| Mac | Where to start | Recommended available RAM |
| --- | --- | ---: |
| 16 GB · awaiting hardware tests | Small workspace, `--workspace small` | 7.375 GiB |
| 24 GB · one Mac tested | Automatic selection, standard workspace when possible | 8.125 GiB standard or 7.375 GiB small |

**Below 7.375 GiB, chat warns and still tries to start.** Automatic mode selects the small workspace below 8.125 GiB. Both workspaces keep the same model and **16,384-token chat window**. Small processes shorter sections of the prompt at once.

Available RAM means free plus file-backed memory reported by macOS. In one short check, C6 started with 6.73 GiB available on the 24 GB Mac, answered two messages correctly and exited without increased swap. That observation does not establish a minimum.

The Mac app, browser chat and local API show a warning without waiting for confirmation. Replies may slow down. The guard can still stop the model if pressure, process memory or swap growth becomes unsafe. The optional benchmark keeps its stricter launch requirements.

**Measured C6 chat RAM.** Over four completed sessions on 116 development questions, the inference process peaked at **3.25 GiB of memory footprint** and **2.94 GiB resident** with the small workspace. Two other attempts stopped under memory pressure. These peaks exclude some costs, such as the OS file cache, the chat window and other applications. The 16K setting is a capacity limit. The test prompts were shorter.

## C6 compared with original Qwen4

On one 24 GB M5 MacBook Air, C6 used **71.2% less space for text weights** than [Qwen's original BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8). The measurements below cover the same text components, including the large lookup tables.

| Measurement | Original Qwen4 BF16 | C6 |
| --- | ---: | ---: |
| Text weights on disk | 103.41 GiB | 29.77 GiB |
| Correct on 280 MMLU-Pro development questions | 141 | 140 |
| Time for one 64-input, 16-output response | 152.06 s | 19.25 s |
| Decode rate, 64 in and 16 out | 0.158 tokens/s | 2.159 tokens/s |
| Peak RAM · footprint, short test | 4.04 GiB | 2.33 GiB |
| Peak RAM · resident, short test | 4.10 GiB | 2.26 GiB |
| Time for a 512-input, 128-output response | 778.49 s | 68.62 s |
| Decode rate, 512 in and 128 out | 0.182 tokens/s | 2.637 tokens/s |
| Peak RAM · footprint, longer test sessions | 4.12 GiB | 2.61 GiB |

**C6’s peak process footprint fell 42.4% on the short test and 36.7% on the longer sessions.** Peak resident RAM fell 44.8% on the short test. These memory measures overlap. The 71.2% reduction refers to model storage.

The models chose different letters 98 times. The multiple-choice result cannot establish equal reasoning ability. For each length we timed the first response to the same prompt on the same external SSD with no retained experts. The longer memory measurement covers one BF16 turn and three C6 turns. Timings exclude startup. The original implementation streamed its output projection and did extra checks. Kernels and responses differed. [See the methods and tradeoffs](RESULTS.md). Download the charts for [weight size and accuracy](https://github.com/RishTheFish21/qwen35-mac/releases/download/v0.1.0-preview.2/qwen4-original-vs-c6.png) or [RAM and latency](https://github.com/RishTheFish21/qwen35-mac/releases/download/v0.1.0-preview.2/qwen4-ram-and-latency.png).

Separately, the staged C6 preset reached a median **13.38 tokens/s** and **2.79 s to first text** on three direct 512-input, 128-output replies after loading. This is a different configuration from the comparison above.

**Longer desktop test.** While the Mac was also transferring model files, C6 answered 66 mixed requests in 30 minutes 18 seconds. On the 22 requests with 512 input and 128 output tokens, the medians were **5.65 tokens/s** and **4.09 s to first text**. Memory pressure stayed normal. System-wide swap grew by 5.625 MiB, so the run failed the zero-growth check. [See the test conditions and what counts as a pass](RESULTS.md#6-longer-desktop-test).

### Why chat uses 16K context

C6 keeps Qwen’s original **1,048,576-position configuration**. The [Mac decoder](kit/nanoquant-mlx/nanoquant_mlx/qwen4_chat.py) limits each chat to **16,384 tokens total**, including history, reasoning and replies. At the model’s full length, the current attention cache would need **20 GiB** for keys and values alone. [See the cache calculation](RESULTS.md#memory-and-context).

**Automatic context compaction is a future option.** It would summarize older turns locally to make room for more conversation. For now, start a new chat and carry over the details you need when the window fills.

## Before downloading

- Use a native Apple silicon terminal, macOS, **Python 3.12 arm64** with pip and AC power. Check with `python3.12 -c "import platform; print(platform.machine())"`. Expect `arm64`. The install uses pinned binary wheels. If pip reports no compatible distribution, check the Python version, chip and macOS version.
- The default build, **C6**, uses public four-bit expert banks and a four-bit lookup. It rebuilds eight other projection families with six-bit weights from original BF16 values. All inference is local. The archive contains **no model weights**.
- The [prebuilt package](https://huggingface.co/RishTheFish/Qwen4-35B-A3B-C6-Mac) includes **29.8 GiB** of model files. Keep the model on a fast SSD. The installer checks for enough room to finish plus a 4 GiB reserve. You can disconnect from the internet after setup and download. Keep the model drive connected during use.
- The faster staged mode can temporarily copy 16.875 GiB from an external model drive to the Mac. It requires another 64 GiB to remain free internally. If staging is unavailable, use in-place reads with no such copy. They can be considerably slower.

## Install

Download and extract [qwen35-mac-preview.zip](https://github.com/RishTheFish21/qwen35-mac/releases/download/v0.1.0-preview.2/qwen35-mac-preview.zip), then open Terminal in the extracted `qwen35-mac` folder. You can also use the root of a Git clone. Keep the folder in place after creating its environment. Setup verifies the source and installs dependencies separately from the model download.

```sh
shasum -a 256 -c SHA256SUMS
./qwen-mac plan
./qwen-mac setup
```

Choose a data folder **outside** this source tree. On an external SSD, create the folder in Finder on the mounted drive and drag it into Terminal to get its absolute path. For storage in your home directory you can use

```sh
BASE="$HOME/QwenMacModels"
mkdir -p "$BASE"
```

Read the [model and dependency notices](NOTICE). Download **only the finished C6 files** and check whether the model fits. This works without a Hugging Face account. The download is pinned to [this exact model revision](https://huggingface.co/RishTheFish/Qwen4-35B-A3B-C6-Mac/tree/3204b8bbfb63561e8125527c732f1809c01e592e/c6) and checks every file against a SHA-256 digest from the source kit.

```sh
./qwen-mac prebuilt "$BASE"
./qwen-mac chat "$BASE" --plan
```

The installer fetches one file at a time. If the transfer stops, repeat `./qwen-mac prebuilt "$BASE"` with the same data folder. The installer rechecks finished files and only fetches what is missing or damaged in the download area. The complete model appears under `$BASE/c6` after all 63 files pass. If you already have the full Hugging Face package, set `BASE` to the folder that directly contains `c6`. The same command verifies those files offline.

Now choose [a terminal or your own program](#use-c6-without-the-app), [the Mac app](#mac-app) or [browser chat](#chat). To reproduce the conversion from source weights, see [build C6 locally](#build-c6-locally).

## Use C6 without the app

The installer puts a **standalone C6 model folder** at `$BASE/c6`. It contains the text weights, tokenizer, configuration and the manifest that identifies this exact conversion. The model uses this project's packed format and SSD-aware MLX decoder. It needs the included runtime. It isn't a GGUF or a standard Transformers or MLX checkpoint.

### Terminal

After [installing](#install), start the server in a terminal in the release folder. Use the same `BASE` as during installation. The plan checks the machine without loading weights.

```sh
./qwen-mac serve "$BASE" --plan
./qwen-mac serve "$BASE" --port 8941
```

Wait for the local URL. In a **second terminal** in the release folder, try either of these commands.

```sh
./qwen-mac ask --port 8941 "What is 17 + 25? Reply with the number only."
printf '%s\n' "Explain virtual memory in one sentence." | ./qwen-mac ask --port 8941 --json
```

`ask` streams visible text by default. Add `--json` for the full response including usage and finish reason. It defaults to direct answers. Add `--thinking-tokens 512` to allow reasoning. The port defaults to 8765 if omitted on both sides. Stop the server with Control-C. It exits after 20 idle minutes by default.

### Python

From the release directory, import [qwen_client.py](qwen_client.py). It uses the Python standard library. Pass the conversation to each call, including earlier answers you want the model to consider.

```python
from qwen_client import chat, stream_text

messages = [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}]
reply = chat(messages, port=8941, max_tokens=32)
answer = reply["choices"][0]["message"]
print(answer["content"])
messages.extend([answer, {"role": "user", "content": "Double that number."}])
for text in stream_text(messages, port=8941, max_tokens=64):
    print(text, end="", flush=True)
print()
```

### HTTP and other clients

Use `http://127.0.0.1:8941/v1` as the base URL. The tested C6 server returns `qwen4-35b-a3b-mixed` as its model ID. If your client requires an ID, copy the value from the first command below. A direct request can omit the ID.

```sh
curl --noproxy '*' -fsS http://127.0.0.1:8941/v1/models
curl --noproxy '*' -fsS http://127.0.0.1:8941/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17 + 25? Reply with the number only."}],"max_tokens":32,"thinking_tokens":0,"temperature":0}'
```

The service implements a **text-only subset of Chat Completions**. Use an optional system message, then alternate user and assistant text, ending with a user message. It accepts `stream: true` for server-sent events, `max_tokens` or `max_completion_tokens`, and temperature zero. Set `thinking_tokens` to zero for a direct answer. Omitting that field on the HTTP API uses the server's reasoning setting. Read the current token limits from `/v1/models`. When a session starts below its memory recommendation, the model entry includes a `memory_warning` string.

Tools, image inputs, sampling, embeddings and the Responses API are outside this interface. Clients that automatically send extra options can receive a 400 error. Only one request runs at a time. Keep JSON requests under 256 KiB and the full conversation and output within 16,384 tokens.

Use the literal address `127.0.0.1`. The service accepts local requests without an API key. Avoid forwarding its port or sending credentials. The native app and browser chat use this same backend. Quit them before starting a separate server.

## Mac app

Once C6 is installed, you can build a double-clickable **Qwen 35B.app** with macOS 14 or later and Apple’s Command Line Tools or Xcode. This step is optional. You can use [browser chat](#chat) without the Swift compiler.

```sh
python3.12 -IB make_app.py "$BASE"
open "Qwen 35B.app"
```

The app starts C6 with the small 16K workspace in a private WebKit window. It runs the same guarded local service as browser chat. Keep the model drive and power connected. Quit with Command-Q to release the model. The service also shuts down after 20 idle minutes. Copy anything you want to keep before quitting or leaving it idle.

You can move the app to Applications. Keep the source folder, Python environment and model folder in their original locations. If you extracted the runtime inside the model folder, choose an app output path outside that folder with `--out "$HOME/Qwen 35B.app"`. The app is signed locally and contains your installation paths. Share the source ZIP instead of your personal app. To rebuild without replacing an existing app, use `--out "Qwen 35B New.app"`.

## Chat

Set `BASE` again after opening a new terminal. The first command checks resources without launching inference. The second starts a loopback server and opens the local browser chat. The web UI retains the earlier NanoQuant project name. C6 uses affine quantization.

```sh
./qwen-mac chat "$BASE" --plan
./qwen-mac chat "$BASE"
```

To choose a finished bundle in Finder use `./qwen-mac open`. To change the settings, for example when disk or memory is tight, run

```sh
./qwen-mac chat "$BASE" --workspace small --storage in-place
```

Quit the Mac app before opening a browser session. Use `--no-open` for a terminal-controlled local server. Use Control-C in the terminal to stop it. The default idle shutdown is 20 minutes. Keep the drive connected until the process exits. Normal chat does not run the contribution script. The benchmark does not read your conversations or send reports.

## Build C6 locally

The optional conversion path produces the same C6 files. It needs about **85 GiB free** for the inputs, conversion reserve, scratch and output. Pick a fresh data folder. The command below downloads about 34.34 GiB of model inputs, including seven four-bit shards, four supporting files and 299 verified ranges of Qwen's original BF16 weights. It then builds C6 locally.

```sh
./qwen-mac get "$BASE"
```

## Offline setup

If you already have the prebuilt model, you can use it offline after setup. The two conversion steps in `get` can also run independently. `./qwen-mac download "$BASE"` fetches the inputs. `./qwen-mac build "$BASE"` uses local files only. For existing snapshots, place the original blocks in a fresh directory as shown below. Replace both example input paths with actual absolute directories.

```sh
./kit/qwen35-build extract --original "/path/to/original/Qwen4" --out "$BASE/blocks"
./qwen-mac build "$BASE" --control "/path/to/Community"
```

The [conversion guide](kit/CONVERSION.md) lists the exact source revisions and expected files. The `--control` path points to the four-bit conversion used as a build input. The [other model recipes](kit/START_HERE.md#choose-a-build) cover Dense6, Balanced, WideGDN, Fitted6 and Mixed6. Optional fitting needs additional weights and dependencies. Commands in the kit guides run from the `kit` directory.

## If something stops

| What you see | What to do |
| --- | --- |
| Missing Python or incompatible wheels | Use the arm64 build of Python 3.12, reopen Terminal and run setup again. Keep hash verification enabled. |
| Prebuilt download stopped | Repeat `./qwen-mac prebuilt "$BASE"` on the same drive. If an existing `c6` folder has different content, use a fresh data folder to preserve your files. |
| Download for local conversion stopped | Repeat the same `get` command. If a proxy blocks precise range requests, use local snapshots instead. |
| Interrupted conversion | Keep the source files and the unfinished folder. Repeat the original command, including `--pair` if used. The helper requests a verified resume for matching pending conversions. |
| Low available memory | Chat continues. Use the small workspace or close unused apps if replies slow down. |
| No eligible launch | Run `./qwen-mac chat "$BASE" --plan`. Check power, system memory pressure, physical RAM, free disk space and the drive connection. Retry once the blocking condition clears. |
| Staging unavailable | Add `--storage in-place`. A model already on the internal drive runs in place. |
| Need to share a result | Use [CONTRIBUTING.md](CONTRIBUTING.md). Share only a reviewed benchmark JSON file. Failure reports are useful too. |

## License

Original project code is available under [Apache License 2.0](LICENSE). The separately downloaded models, dependencies and upstream materials retain their own terms. See [NOTICE](NOTICE). This is an independent project with no endorsement from the upstream teams.
