# Qwen4 35B local chat on a Mac

This preview runs the original Qwen4-35B-A3B text architecture with eight selected experts per layer. It can keep most weights on disk. You need an Apple silicon Mac, a power connection, model inputs and a local Python environment. All development measurements so far come from a 24 GB M5 MacBook Air. A real 16 GB Mac still needs to pass the same tests.

## First launch

1. Extract the ZIP, open Terminal in the extracted folder and follow **Install** in [README.md](README.md) using native Python 3.12. Check the archive with `shasum -a 256 -c SHA256SUMS`.
2. Choose a model below. Each finished bundle contains `packed.json`. Raw Hugging Face files, GGUF and unfinished conversion directories cannot be opened directly. The archive contains no model weights.
3. Connect the drive and power. Verify the completed weight files once with `./qwen35 --folder "$MODEL" --check --verify` after setting `MODEL` to your absolute bundle path. This reads the full model.
4. Open **Qwen-35B-Chat.command** in Finder and choose the bundle folder. The default opens a local chat window in your browser. The server exits after 20 idle minutes. Control-C in Terminal stops it sooner. Leave the drive attached until exit.

For Terminal use the following commands. The first displays available memory, storage choices and the selected plan. The second starts chat.

```sh
MODEL="/absolute/path/to/c6-v2"
./qwen35-chat --folder "$MODEL" --plan
./qwen35-chat --folder "$MODEL"
```

## Choose a build

| Goal | Guide |
| --- | --- |
| Prepare the public four-bit control, Community, or the higher-precision C6 build | [Conversion](CONVERSION.md) |
| Derive C6 from a finished Community bundle on the same APFS drive | [Shared files](SHARING.md) |
| Fit Mixed6 or Fitted6 from original BF16 expert weights and public calibration inputs | [Fitting](FITTING.md) |
| Fit Dense6, Balanced or WideGDN, or reuse the common fitted banks from another build | [Smaller expert files](VARIANTS.md) |

C6 led the four-model, 116-question development comparison at a common 8,192-token research limit. It uses 29.77 GiB of weight files. Dense6 uses 27.13 GiB. Actual chat has different settings. Scores from a single development machine do not guarantee quality or speed on another machine.

## What the launcher decides

For a single folder, the launcher preserves your weights and a 16,384-token context. It uses Low reasoning, up to 2,048 thinking tokens, 2,048 visible tokens, eight retained experts per layer and sorted FP16 prompt processing where eligible. The planner checks free and reclaimable memory, system pressure, power, the drive and free space.

* **Storage.** It prefers a verified temporary internal copy of the expert banks for an external model. This uses 14.375–16.875 GiB of temporary files and requires a further 64 GiB free. If staging is unavailable, it can read the model in place. Choose `--storage in-place` to avoid staging or `--storage staged` to require it.
* **Prompt workspace.** At each storage setting it prefers standard prefetch with an 8,192-token span. The smaller setting uses a 2,048-token span without prefetch and can start with less available memory. For example, the staged C6 threshold drops from 8.125 to 7.375 GiB. This is headroom before launch. Actual memory and system pressure vary throughout a session. Prompts of at least 1,920 tokens may run slower and give different answers. Use `--workspace standard` or `--workspace small` to fix a setting.
* **Timing.** Add `--think-tokens 512` for a shorter reasoning allowance. Difficult questions can suffer. With a single model and no ranking request, the default preserves the longer allowance. Running under memory pressure can stop a session. The launcher never reduces your selected model's expert count or silently switches to another model.

A chat opens on loopback. Use `--no-open` for a local API without a browser, `--port 8941` to choose a port, or `--idle-minutes 5` to change the idle period. Use `--plan --json` for a machine-readable plan with no model paths or prompt text.

## Measured selection

Only an archive with a verified scorecard supports `--rank`. Without one, supply one folder and omit ranking options. A scorecard uses measurements on the development Mac for a particular workspace. Ranking considers only the folders you supply and only staged configurations that pass the current checks. Repeat `--folder` for each measured profile you want to compare. Add `--within 60` to rank by answers completed correctly within a minute of a warm request. The other available targets are 15, 30, 180 and 300 seconds. This option does not cut off a live reply. Timing excludes model startup. Results can differ on your Mac.

## Help test another machine

[The benchmark guide](README.md) explains the fixed smoke, standard and sustained runs. The [paired test](CONVERSION.md) can compare a control with a candidate using the same decoder. Run one model at a time and preserve failed reports. Review JSON files before sharing them. These commands do not transmit reports or user conversations.
