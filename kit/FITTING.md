# Reproduce the fitted Qwen4 experts on a Mac

This is an offline research build for Mixed6 and Fitted6. Both start with C6's six-bit static projections and the same four-bit lexical lookup. Mixed6 replaces 13 routed layers, eleven at 3/3/4 and two at 4/4/4. Fitted6 replaces all 40 at 4/4/4. Each triple gives gate, up and down precision. Both retain the router's eight selected experts. No training data, activation files or model weights are included.

## 1. Set up

Use the native Apple silicon Python 3.12 environment from [README.md](README.md) and install the additional pinned PyArrow wheel. The fitting stage also uses Apple's C compiler from the Command Line Tools. Keep the machine connected to power and the drive mounted. Use a local APFS volume with sufficient space.

```sh
shasum -a 256 -c SHA256SUMS
.venv/bin/python -m pip install --only-binary=:all: --require-hashes -r refit/arrow.txt
cc --version
./qwen35-fit plan
```

The plan lists every revision, input size, file digest and selected layer. The fitting commands open only local files. They never fetch or upload anything. Use the [ordinary builder](CONVERSION.md) first to prepare the exact Community and C6 bundles. The simpler C6 builder is sufficient to run the six-bit baseline without calibration.

## 2. Prepare the sources

Save the three public training files under the example names below. The pinned [calibration catalog](refit/data/catalog.json) records source rows and token hashes. Every input file is verified against its SHA-256 digest. The WikiText path uses the upstream main branch and requires the recorded bytes.

| Local name | Training shard |
| --- | --- |
| `smol-train.parquet` | [Smol-SmolTalk shard 0](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk/resolve/f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc/data/train-00000-of-00004.parquet) |
| `aya-train.parquet` | [Aya training split](https://huggingface.co/datasets/CohereLabs/aya_dataset/resolve/f9ea04583f02a8f86404ff6c58bf75fe637df8a2/data/train-00000-of-00001.parquet) |
| `wikitext2-train.parquet` | [WikiText-2 raw training split](https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet) |

For expert weights use the original [Qwen4 BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8). Select the files from `required_shards` for your build. Preserve the original filenames. Do not substitute a quantized copy. Fitted6 uses 21 shards totaling 64.71 GiB and Mixed6 uses 10 totaling 30.79 GiB. Shards used to prepare C6 can be reused if they match. The cropped BF16 blocks for C6 alone do not contain all the expert rows.

Allow another 1.90 GiB for calibration, 29.77 GiB for Fitted6 or 29.08 GiB for Mixed6, plus 12 GiB of free space on the destination volume. Those figures exclude both base bundles, the training set, installed packages and temporary space for chat. See [NOTICES.md](NOTICES.md). Review the upstream terms before using or distributing any outputs.

## 3. Trace the reference model

Set `BASE` to the directory with the two verified bundles, training files and original shard directory. Use fresh output names. The trace runs the 96 calibration documents on the Community bundle and retains 128 routed positions from each document per layer. The trace contains training activations. Keep it local.

```sh
BASE="$HOME/Qwen"
./qwen35-fit trace --community "$BASE/public-v2" \
  --smol "$BASE/smol-train.parquet" --aya "$BASE/aya-train.parquet" \
  --wiki "$BASE/wikitext2-train.parquet" --out "$BASE/trace-v1"
```

## 4. Fit a single bank or a full model

An optional first check builds just the layer 5 mixed bank. The resulting folder contains one fitted bank and cannot be used as a model. A subsequent full build recomputes it.

```sh
./qwen35-fit model --profile mixed6 --layer 5 --workers 2 \
  --original "$BASE/original" --trace "$BASE/trace-v1" --out "$BASE/bank-check"
```

For a full model specify `--c6` in place of the layer. Change `PROFILE` to `mixed6` to build that model.

```sh
PROFILE=fitted6
./qwen35-fit model --profile "$PROFILE" --workers 2 \
  --c6 "$BASE/c6-v2" --original "$BASE/original" \
  --trace "$BASE/trace-v1" --out "$BASE/$PROFILE-v2"
./qwen35 --folder "$BASE/$PROFILE-v2" --check
```

For an ordinary staged chat session, follow [CONVERSION.md](CONVERSION.md) with the new output folder. On a slow drive the first fit and model verification can take hours. The builder checks the complete source shards used by each new bank. The CPU uses 1–3 row workers. Two is the default. Every completed bank must match the packed reference, including its scales and offsets. The runtime accepts the same bundle format as C6.

## Reproducibility and interruption

The fit starts from original BF16 expert weights. On each layer, 20 positions per calibration document supply a general sample. When sufficient data exists, up to half the sample is replaced by positions routed to that expert. A signed 64-wide Hadamard transform, activation-weighted affine grid, coordinate feedback, intermediate gains and a joint refit of group scales and offsets produce the expert bank. The local C loop compiles on every fitting invocation.

A 4 GiB guard covers tracing. A 3 GiB guard covers fitting. The launcher checks at least 7 or 6 GiB of available and reclaimable memory respectively. A run must have normal pressure and zero additional system swap to clear its pending marker. If interrupted, keep the output, correct the cause and repeat the same command with `--resume`. A trace replays the reference forward pass and verifies earlier layers. Fitting rechecks existing complete banks and rebuilds unfinished ones. A pending output is never evidence of success.

The reference was produced on one M5 MacBook Air. CPU and MLX arithmetic can vary across systems. A hash mismatch stops the process. Preserve the failure and report the layer, package versions and Mac model if comparing devices. Never change an expected digest to force acceptance. Matching a hash checks reproduction of the local experiment. It makes no claim about a different model's quality or a particular Mac's speed.
