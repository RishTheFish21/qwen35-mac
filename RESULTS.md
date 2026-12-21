# Original Qwen4-35B-A3B versus C6

We compared C6 to the [original Qwen4-35B-A3B weights released by Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8). BF16 is the original 16-bit weight format. One 24 GB M5 MacBook Air ran both versions, including a local MLX implementation that streams the original weights from an external SSD.

**C6 reduced the text weights by 71.2%.** It scored one fewer correct answer on a 280-question development set. Whether it preserves open-ended reasoning and coding ability remains unknown.

The [machine-readable measurements](RESULTS.json) give exact bytes, scores by subject, timings, the two model identifiers and hashes of the research records. The archive includes aggregate evidence only. The original BF16 model, development questions and research scorer are separate from this chat package.

To check the published arithmetic, run `python3.12 -IB check_results.py` in the release folder. It verifies the C6 size against the conversion recipe and sums the paired outcomes within each subject. It also checks the sustained workload counts and the recorded swap outcome. It calculates the entire empirical bootstrap distribution using integer counts. This independently checks the reported percentile endpoints. The script needs no downloads or model weights. It cannot reproduce or authenticate the original inference runs.

## 1. Weight storage

| Text model | Weight bytes | Size |
| --- | ---: | ---: |
| Original Qwen4 BF16 | 111,036,004,096 | 103.41 GiB |
| C6 | 31,962,157,296 | 29.77 GiB |

These figures include matching text components and the large lexical lookup tables. They exclude auxiliary modalities, tokenizer files and setup workspace. Dividing the two byte counts gives a **3.47× compression ratio**. These are storage figures. Running memory depends on what the process keeps resident, the prompt length, the OS file cache and other applications.

The release uses four-bit expert and lookup weights from the [MLX input conversion](NOTICE). Eight other projection families use six-bit weights rebuilt from Qwen's original BF16 values. Both versions use all eight experts selected per token at each of the 40 layers.

## 2. Matching the original answers

We scored 20 previously inspected MMLU-Pro questions in each of 14 subjects. Both models received the same 69,541 input tokens in the same batches. We chose the most likely valid letter at the first answer position. This tests restricted answer selection. The models did not generate a full chain of reasoning for this evaluation.

| Measure | Original BF16 | C6 |
| --- | ---: | ---: |
| Correct answers | 141/280 | 140/280 |
| Accuracy | 50.36% | 50.00% |

The difference for C6 minus original Qwen was **−0.36 percentage points**. A paired bootstrap with 20,000 resamples within subject gave a 95% interval of **−5.00 to +4.29 points**. That interval allows a meaningful loss as well as an improvement.

| How the letters compared | Questions |
| --- | ---: |
| Same letter, both correct | 118 |
| Same letter, both wrong | 64 |
| Only original Qwen correct | 23 |
| Only C6 correct | 22 |
| Different letters, both wrong | 53 |

The versions chose different letters on **98 of 280** questions. The totals alone hide how often compression changed a decision. These results do not establish parity with original Qwen.

## 3. One matched response from the external SSD

The same Mac read both models directly from a Samsung external USB SSD. Both used the same 64 input tokens, 16 greedy output steps, a 4,096-token context, no separate thinking phase and zero retained expert slots. Neither recorded elevated pressure or additional swap.

| Measure | Original BF16 | C6 |
| --- | ---: | ---: |
| Time to first visible text | 57.09 s | 12.31 s |
| Decode rate | 0.158 tokens/s | 2.159 tokens/s |
| Total turn time | 152.06 s | 19.25 s |
| Peak worker footprint | 4.04 GiB | 2.33 GiB |
| Peak worker resident memory | 4.10 GiB | 2.26 GiB |
| Logical weight reads | 69.26 GiB | 15.27 GiB |

C6 finished this one turn in **87.3% less time** with a **42.4% lower peak worker footprint**. The outputs differed. Timing starts after initialization. Peak memory covers the whole worker, including verification. The operating system and its file cache add memory costs outside this number.

The original-weight implementation checked the embedding and all 40 layer outputs against a separate single-prompt calculation. It streamed its large output projection in chunks of 8,192 rows and checked selected expert values. C6 held its smaller output projection in memory and used sorted FP16 prompt processing. The differences in arithmetic, kernels, verification and I/O all affect timing. This compares two local implementations on one short turn and cannot predict performance for other BF16 runtimes.

## 4. Longer prompt and response on the same external SSD

The second test increased the prompt to **512 tokens** and the response to **128 tokens**. We timed the first scheduled prompt in each implementation. Both turns used the same sequence of input tokens, context of 4,096, greedy direct decoding and no retained experts. The original worker matched the embedding and all 40 layer boundaries on the calibration prompt before generation. Both runs stayed at normal pressure with no additional swap.

| Measure | Original BF16 | C6 |
| --- | ---: | ---: |
| Time to first visible text | 82.03 s | 20.46 s |
| Decode rate | 0.182 tokens/s | 2.637 tokens/s |
| Total turn time | 778.49 s | 68.62 s |
| 95th percentile gap between visible chunks | 5.723 s | 0.514 s |
| Logical weight reads for that turn | 400.42 GiB | 78.40 GiB |
| Peak process footprint for the session | 4.12 GiB | 2.61 GiB |
| Peak resident RAM for the session | 4.12 GiB | 1.33 GiB |

C6 took **91.2% less time on this request**. As in the shorter test, the outputs differed. The timing excludes startup. The two processes ran at different times on the same Mac. File caching and other desktop activity could affect the result. The original worker streamed the output projection and performed additional checks.

**Memory comparison.** The C6 footprint peaked **36.7% lower**. These peaks span the entire process lifetime, including validation and one BF16 response or all three C6 responses. We can compare the first turn's latency directly. The reports do not isolate the peak RAM of the first C6 turn by itself. The storage reduction and memory reduction measure different things.

## 5. C6 with the faster settings in the preview

This separate run used temporary internal copies of the expert banks and eight retained experts per layer. We verified the public package with three direct requests of 512 input and 128 output tokens. Original BF16 was not run with this setup.

| C6 metric | Measured value |
| --- | ---: |
| Load time, including staging | 28.67 s |
| Median first text after loading | 2.79 s |
| Median decode rate | 13.38 tokens/s |
| Peak worker footprint | 3.14 GiB |
| Peak worker resident memory | 2.85 GiB |

Compare staged numbers with runs using the same caching and storage paths. The two external BF16 timings use different settings from this preset. A single run also cannot establish sustained performance. The [opt-in tester guide](CONTRIBUTING.md) explains how to check C6 on another machine.

## 6. Longer desktop test

**C6 ran for 30 minutes 18 seconds and missed the zero-swap-growth requirement.** We used the same 24 GB Mac, temporary internal expert copies and eight retained experts per layer. The direct benchmark used a 4,096-token context. The Mac was also transferring model files. Both this test and the short staged test took place during ordinary desktop use.

| What the test measured | Observation |
| --- | ---: |
| Mixed requests completed | 66 |
| Requests with 512 input and 128 output tokens | 22 |
| Median time to first text on those 22 requests | 4.09 s |
| Median decode rate on those 22 requests | 5.65 tokens/s |
| Median total time on those 22 requests | 26.66 s |
| Peak process footprint across the direct session | 3.13 GiB |
| Peak resident memory across the direct session | 2.81 GiB |
| Peak growth in system-wide swap | 5.625 MiB |

We excluded loading and staging (30.51 seconds) from response times. The other 44 requests covered 64, 128, 1,024 and 2,048 input tokens. The four short chat checks before the speed test passed. The direct session stayed at normal memory pressure. The zero-growth rule rejects any increase in system swap, even if it comes from another process. The counter cannot tell us which application caused the increase.

The times above describe this visit. We exclude it from summaries of successful visits. The short run's 13.38 tokens/s is a three-reply result. Performance on a quieter Mac, after longer prompts and on other drives can differ. To repeat this test, follow [the benchmark instructions](CONTRIBUTING.md) with `--mode sustained --load desktop --storage staged` and a model on an external SSD.

## Memory and context

The [interactive launcher](session.py) treats free plus file-backed memory as a recommendation. The [benchmark](CONTRIBUTING.md) requires that much memory to start. Each recommendation includes 2.5 GiB above the model process limit. The small workspace reduces prompt processing memory by 768 MiB. Both options allow 16,384 total tokens. The chat process, UI, macOS and filesystem cache all draw on the same physical RAM.

| C6 chat workspace | Recommended free plus file-backed memory | Process limit |
| --- | ---: | ---: |
| Small | 7.375 GiB | 4.875 GiB |
| Standard | 8.125 GiB | 5.625 GiB |

**What happens below the recommendation?** With automatic settings the launcher picks the smaller workspace. If that also falls short, it warns and continues. A real launch on the development Mac reported **6.73 GiB available**. C6 started in 31 seconds, returned 42 for 17 + 25, streamed 84 when asked to double it, then shut down after a minute idle. Pressure stayed normal and swap did not grow. This one short session is a functionality check. It cannot identify the lowest usable RAM or predict how a long conversation will run.

The live guard checks for elevated memory pressure, limits process memory and stops on excessive system swap growth. Power, storage, physical memory and model integrity checks remain in force. The `min_headroom` field in the aggregate data gives the benchmark cutoff and the corresponding chat recommendation.

On the development Mac the small workspace peaked at **3.25 GiB footprint** and **2.94 GiB resident** over four complete chat sessions. The prompts were shorter than 16K. The two memory metrics overlap. Footprint measures what macOS charges to the process. Resident size measures pages in physical RAM. Additional system costs vary with other applications.

Qwen4 uses recurrent state in 30 layers. The remaining ten retain two attention heads for keys and values, each 256 numbers wide at two bytes per value. That gives 10 × 2 × 2 × 256 × 2 = 20,480 bytes per position. A separate index stores 128 two-byte values per group of four positions in each of those ten layers.

| Total tokens | Calculated key and value cache | Calculated index | Chat support |
| ---: | ---: | ---: | --- |
| 16,384 | 320 MiB | 10 MiB | Current limit |
| 1,048,576 | 20 GiB | 640 MiB | Model configuration only |

Those calculations exclude model weights, recurrent state and scratch buffers. A future chat summary can extend a conversation while leaving the number of active tokens unchanged.

## What still needs testing

- **16 GB hardware.** The small C6 chat workspace recommends 7.375 GiB of free plus file-backed memory. We still need a physical 16 GB Mac to test this.
- **Reliability.** On a separate set of 116 development prompts, C6 required six attempts to complete four 29-question chat sessions. We keep interrupted attempts visible and exclude them from answer scores.
- **Quality with longer inputs.** The chat limit is 16,384 total tokens, including generated text. No million-token interaction or quality claim is supported.
