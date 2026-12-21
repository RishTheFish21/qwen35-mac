# Build Qwen4-35B-A3B locally

This kit contains the v2g Mac runtime, a converter and file checksums. You supply the model inputs. The two supported profiles share all 40 public four-bit routed banks and the four-bit lookup. C6 rebuilds eight other projection families at six bits using original BF16 rows. The profile name describes those projections. No NanoQuant factors are used in either profile.

## Prepare the Mac

Use the Python 3.12 environment and hashed install commands in [README.md](README.md). Connect power. Use a drive with hard links such as APFS. Use absolute paths if switching between directories. Run one converter or model worker at a time.

```sh
./qwen35-build plan
```

The command prints the exact inputs, filenames, sizes and output hashes. It does not open a model. The three commands below read local inputs. A fourth optional command, `fetch`, makes public HTTPS requests. None submits reports.

## Get the public control

Use the [pinned MLX Community text snapshot](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/tree/a273992c21ffb7ce7fdfd67c360a6497d5bb364f). Place the seven named safetensors files, `config.json`, `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` in the same folder. An existing local snapshot with these files works. The converter includes a tensor index and verifies every input shard. It does not execute model repository code.

Set the two example paths to your folders. Choose a model output name that does not exist yet. Use a separate directory for each build, outside all input directories.

```sh
CONTROL="/absolute/path/to/Community"
BASE="/absolute/path/to/Qwen"
mkdir -p "$BASE"
./qwen35-build model --profile community --control "$CONTROL" --out "$BASE/public-v2"
```

Skip the last command if you only want C6. The control input files are still needed for C6.

## Build C6

The [original Qwen release](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) supplies 526 matrices from ten of its 33 shards. `plan` lists those ten names. Extract from a local snapshot into a new directory. The resulting 299 blocks contain 5,605,326,848 bytes. Every block must match the original input digest before it is used.

```sh
./qwen35-build extract --original "/absolute/path/to/Qwen-original" --out "$BASE/blocks"
```

Alternatively, to request only those byte ranges from Hugging Face, use the optional network command. A server or proxy that ignores the requested range stops the transfer. In that case use the local extraction method. Check the source models' terms before obtaining or sharing weights.

```sh
./qwen35-build fetch --out "$BASE/blocks"
```

After either step, convert offline. The 29.77 GiB model is separate from the Community input and the BF16 blocks. Retain 12 GiB free on the destination after conversion plus a small allowance for metadata. The guard also checks the runtime volume.

```sh
./qwen35-build model --profile c6 --control "$CONTROL" --blocks "$BASE/blocks" --out "$BASE/c6-v2"
MODEL="$BASE/c6-v2"
./qwen35 --folder "$MODEL" --check --verify
./qwen35 --folder "$MODEL" --stream-embedding --slots 8 --context 4096 --plan
```

If a job stops, keep the matching source files, restore enough free memory and repeat the **same command** with `--resume`. The converter accepts only an output directory with the expected pending marker. It rechecks completed components and refuses to overwrite files with a different hash. Keep the drive connected. A completed build prints its deployment hash and resource summary. A plan or a partly written directory is not a successful build.

## Chat and measure

The example below uses a 16,384-token context, Low reasoning, 2,048 thinking tokens, 2,048 visible tokens and eight cached experts per layer on the verified external model. Sorted FP16 can change replies. Temporary copies require another 16.875 GiB of internal space, with 64 GiB still free. Omit `--temporary-local` to leave all files on the external drive, which can increase waiting time.

```sh
./qwen35 --folder "$MODEL" --stream-embedding --temporary-local \
  --slots 8 --context 16384 --prefill-order sorted-fp16 --prefetch-prompt \
  --prompt-span 8192 --think-tokens 2048 --max-tokens 2048 --effort low \
  --serve --open --idle-minutes 20 --stats
```

Use the device benchmark described in [README.md](README.md) for direct-chat measurements. These are experimental builds. A successful conversion checks the files. It does not establish speed, quality or memory capacity on a particular Mac.

## Run a matched pair on another Mac

Keep both complete models on the same volume with power connected. Review the report fields first. The smoke pair below runs fixed prompts, stops on a failed visit and writes two reports for local review. For C6 versus Community select different folders as shown below. Use `--mode standard` for three 512-token prompts per model or `--mode sustained` for at least 30 minutes per model. Use a new output directory each time.

```sh
./qwen35-compare --preview
./qwen35-compare --baseline "$BASE/public-v2" --candidate "$BASE/c6-v2" \
  --out "$BASE/first-pair"
./qwen35-bench --inspect "$BASE/first-pair/baseline.json" "$BASE/first-pair/candidate.json"
```

The default pair uses a 4,096-token context, sorted FP16 input processing, streamed embeddings and eight slots per layer with no internal expert copy. For a longer staged comparison, add `--temporary-local` with two externally stored models. The pair runs serially. Each visit makes its own temporary copy. Add `--reverse` on the repeat to put the candidate first. Differences are always candidate minus baseline. Use `--load dedicated` only for an idle Mac, otherwise keep the desktop setting. Retain any incomplete outcomes along with the successful ones. No report leaves the machine.
