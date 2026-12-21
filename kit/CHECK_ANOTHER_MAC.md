# Check local Qwen chat on a second Mac

This check exercises the installed 16K chat service. It asks the same two arithmetic questions with Low reasoning and then with direct replies. The second request of each pair streams the answer. It checks the locally served interface files, how many tokens the second request reused, resets between the two conversations and idle shutdown. It runs one model at a time. Keep the laptop plugged into power and add no confidential material. No prompt from your own files or chat history is needed.

## Run on a 16 GB or 24 GB Mac

Complete [the setup](START_HERE.md), verify the model folders, and close any other copy of this model server. Open Terminal in the extracted folder and use paths to finished bundles. Keep both models on the same drive for a comparison. Do not close the laptop lid or unplug the drive until the command exits.

```sh
BASE="/absolute/path/to/Qwen"
./qwen35-check-chat --preview
./qwen35-check-chat --folder "$BASE/public-v2" --folder "$BASE/c6-v2" \
  --load desktop --workspace small --storage staged --out "$BASE/chat-pair-1"
```

The first visit uses Community as the reference. You can replace C6 with a different candidate, or omit the second folder for a single-model test. Each launch includes one minute of idle time to test shutdown. Use a fresh report directory. For a second comparison, reverse the two folders and use a new output path. A second run is another measurement of the same Mac.

* Use `--load desktop` for an ordinary session, or `--load dedicated` when the machine is set aside for benchmarking.
* Use `--workspace small` first. Try `--workspace standard` separately if available memory permits. Both provide 16,384 context tokens and eight retained expert slots per layer.
* Use `--storage staged` for an external model with room to copy the expert files to the Mac. Use `--storage in-place` to avoid any temporary copy, including when your model is already on the internal drive.
* Keep any failure reports. A stopped session ends the pair without starting the next model. A valid visit may still contain incorrect answers. The report lists the number of checks passed separately from process health.

## Review the result

```sh
./qwen35-check-chat --inspect "$BASE/chat-pair-1/visit-1.json"
./qwen35-check-chat --inspect "$BASE/chat-pair-1/visit-1.json" "$BASE/chat-pair-1/visit-2.json"
```

Use the same kit to inspect its reports. The pair summary subtracts the first measurement from the second. It rejects different machine descriptions, workspaces and storage settings. Two computers may have identical descriptions. Keep each comparison on the same physical Mac. A four-turn arithmetic check gives evidence about startup, state isolation and memory. It cannot measure broad model accuracy or sustained performance. Use the [longer fixed benchmarks](README.md) separately.

**Sharing is optional.** No reports are uploaded. The new visit JSON files contain hardware class, memory size, system and software versions, connection category, power and test settings, kit fingerprint, timings, token counts, correctness flags and memory readings. They omit user names, paths, hardware serial numbers, volume identifiers, question text, answer text and raw error messages. Review the files before sharing. Keep the installation directory, local guard logs and model files private.
