# Fit one set of experts for three Qwen4 profiles

Dense6, Balanced and WideGDN share forty expert banks. Each uses 3-bit gate and up projections and 4-bit down projections with rotation and calibration. The same eight experts are active at each layer. These models have different static projections. Both memory during a session and answer quality can vary between them.

Use an APFS destination on the same volume as the existing Community model and any reused bundle. The builder clones identical files with independent file identities. It checks the full SHA-256 of each output component. The new files can survive removal of the source after the new model is complete. Edits to either copy can allocate additional disk space.

## Preparation

1. Complete the native Apple silicon setup in [README.md](README.md), build Community and obtain the 299 BF16 blocks with the [conversion tool](CONVERSION.md).
2. Follow [FITTING.md](FITTING.md) to install the additional dependencies and prepare the 40 calibration files using the three public training sources. Keep the original BF16 model locally for fitting missing banks.
3. Use `./qwen35-variants plan` to display the profile hashes, precision by family, reused layers, new layers and expected payload sizes. The commands below use the directory names from those instructions. Change `BASE` to the directory on your APFS volume. Keep power and the SSD connected.

## Build the first profile

```sh
BASE="/absolute/path/to/Qwen"
./qwen35-variants dense6 --community "$BASE/public-v2" --blocks "$BASE/blocks" \
  --original "$BASE/original" --trace "$BASE/trace-v1" \
  --workers 2 --out "$BASE/dense6-v2"
./qwen35 --folder "$BASE/dense6-v2" --check --verify
```

Add `--preview` to the build command to check the input directories, manifests and space before computing weights. If you already have Mixed6, supply `--reuse "$BASE/mixed6-v2"` alongside the other arguments to clone 11 identical banks. The remaining 29 banks still require the calibration and source weights. Any of the three profiles can be built first.

## Change the static projections

Once one profile is complete, supply that model to `--reuse`. This reuses all 40 banks and removes the need for calibration files and full original shards for this step. Keep the original BF16 blocks. The builder uses them to quantize the static projections afresh.

```sh
./qwen35-variants balanced --community "$BASE/public-v2" --blocks "$BASE/blocks" \
  --reuse "$BASE/dense6-v2" --out "$BASE/balanced-v2"
./qwen35 --folder "$BASE/balanced-v2" --check --verify
```

Replace `balanced` with `widegdn` and choose another output folder for the recurrent-projection experiment. Every final output has a different checksum. The following table gives predicted additional weight storage in GiB, excluding filesystem metadata, input files, the 12 GiB reserve and temporary work.

| New profile | Community present | Community and Mixed6 | Community and another complete 3/3/4 model |
| --- | ---: | ---: | ---: |
| Dense6 | 16.402 | 12.449 | 2.027 |
| Balanced | 17.191 | 13.237 | 2.816 |
| WideGDN | 16.534 | 12.581 | 2.159 |

## Recover an interrupted build

Run one builder at a time. For a fresh build choose a new output folder separate from every input. After an interruption wait for the previous worker to stop. If an output folder with a pending marker exists, repeat the same command with `--resume`. Keep the source inputs available until the output passes verification. Completed components are rechecked. The current bank may need to restart. A directory with a pending marker is unfinished even if the packed index exists. The builder refuses to overwrite mismatched contents or fall back to a full copy.

## Try the smaller workspace

Use this local 16K Low profile with the model on an external SSD. The internal volume needs 14.375 GiB for temporary expert files and at least 64 GiB free afterward. The runtime guard can refuse a launch when available memory is low.

```sh
./qwen35 --folder "$BASE/dense6-v2" --stream-embedding --temporary-local \
  --prefill-order sorted-fp16 --prompt-span 2048 --slots 8 --context 16384 \
  --think-tokens 2048 --max-tokens 2048 --effort low --plan
```

Replace `--plan` with `--serve --open --idle-minutes 20` to chat. Use `--prompt-span 8192 --prefetch-prompt` in place of `--prompt-span 2048` for standard v2g processing. Longer prompts can produce different answers and have different latency. All model files stay local.
