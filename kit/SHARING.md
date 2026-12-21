# Keep multiple Qwen4-35B builds on an APFS drive

Use the [standard Mac setup](README.md), then [build the Community bundle](CONVERSION.md). Place the original bundle and any new output on the same APFS volume. The new command reuses unchanged files with independent, copy-on-write clones. It checks the full SHA-256 of every shared payload file at its destination. Editing one file later allocates new storage for its changed blocks. Removing one of the two completed bundles leaves the other bundle intact.

```sh
./qwen35-share plan
```

| Existing bundle | Additional build | Files eligible for cloning | Eligible GiB | New weight payload, GiB |
| --- | --- | ---: | ---: | ---: |
| Community | C6 | 56 | 27.604 | 2.163 |
| C6 | Mixed6 | 44 | 24.283 | 4.797 |
| C6 | Fitted6 | 17 | 12.892 | 16.875 |

These are logical byte counts before filesystem metadata and working files. A file manager may show the full logical size of each model. The actual change in free space depends on the filesystem, snapshots and other activity. Clones reduce disk use when models coexist. They leave model arithmetic and the working memory of a single launch unchanged.

## Derive C6 from Community

Use the same `BASE` folder as in [the converter instructions](CONVERSION.md). Prepare the 299 original BF16 blocks there with `qwen35-build extract` or `qwen35-build fetch`. The input blocks take about 5.22 GiB. An already converted Community bundle supplies the unchanged static fields, all 40 four-bit banks and all 16 lookup files. This route needs no original Community safetensors after the Community bundle is built.

```sh
./qwen35-share c6 --community "$BASE/public-v2" --blocks "$BASE/blocks" \
  --out "$BASE/c6-shared"
./qwen35 --folder "$BASE/c6-shared" --check --verify
./qwen35-compare --baseline "$BASE/public-v2" --candidate "$BASE/c6-shared" \
  --out "$BASE/smoke-sharing"
```

The converter rebuilds the fixed stack using the original BF16 blocks and the same six-bit MLX quantizer. It requires the same C6 digest as the independent conversion. If C6 is the only model you want and you have the Community input shards, the [ordinary converter](CONVERSION.md) can skip the Community bundle.

## Fit additional builds from C6

Complete the [fitting setup](FITTING.md) first, including the exact training inputs, traces, original BF16 shards and compiler. Point `ORIGINAL` at the original model directory and `TRACE` at the finished calibration directory. This example assumes the new C6 output path above.

```sh
./qwen35-share mixed6 --c6 "$BASE/c6-shared" --trace "$TRACE" \
  --original "$ORIGINAL" --workers 2 --out "$BASE/mixed6-shared"
```

Use `fitted6` and a different output folder for the larger fit. The command first prepares verified shared files, then starts the ordinary guarded fit with a pending marker. A fit can take hours. Existing files must match for the fit to finish.

## Rechecking interrupted work

Choose a fresh output folder outside all inputs. Remain on power with at least 12 GiB free beyond the new weights and space for metadata. Run one build at a time. If a command stops after creating a pending output, repeat the exact command with `--resume`. The tool checks every previous component before accepting it. A finished output has no pending marker. Treat any interrupted output as unusable until the command succeeds. Keep source files and their licenses.

Cross-volume cloning and unsupported filesystems stop with an error. The tool never silently falls back to a full-size copy. For separate volumes, use the standard conversion or fitting procedure and budget the full payload. No model data or reports are uploaded.
