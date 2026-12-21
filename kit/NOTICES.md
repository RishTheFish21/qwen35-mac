# Qwen4 local preview inventory

## What the source kit contains

The proposed Mac archive contains the selected Python and shell files, local chat assets, static configurations, benchmark fixtures, dependency inventory and checksum list. The Reader generates a synthetic ledger locally. There are no model weights, tokenizers, benchmark datasets, third-party executables, private logs, recorded conversations, account identifiers or machine-specific locations in the allowlist. The archive is for local testing. A public release needs a project license decision and review of attribution for the source and interface assets. No project license has been selected by this audit.

## Dependency checks

The [version lock](evals/q35-mac-requirements.txt) has 40 distributions. The [hashed lock](evals/q35-mac-hashes.txt) records the accepted SHA-256 values from the local package index cache. Installation into an empty native Python 3.12 environment on the SSD succeeded offline with binary distributions only and hash checking enabled. The package manager found no conflicts. All installed versions matched the original freeze. This verifies one Apple silicon environment.

The [local checker](evals/q35_dependency_audit.py) compared 6,238 installed files with SHA-256 entries in their installation records. It excludes entry points outside the package directory and unhashed files. The [result](evals/dependencies.json) identifies versions, declared license fields, and packaged notice paths and hashes without storing local roots. A checksum verifies consistency with a record. It does not by itself establish authorship or grant rights.

Separate license files were absent from the distribution metadata for three packages on this installation. Their tagged upstream trees supply the Apache License 2.0 texts for [Hugging Face Kernels 0.19.1](https://github.com/huggingface/kernels/blob/v0.19.1/LICENSE), [Google SentencePiece 0.2.3](https://github.com/google/sentencepiece/blob/v0.2.3/LICENSE) and [Hugging Face Tokenizers 0.23.3](https://github.com/huggingface/tokenizers/blob/v0.23.3/LICENSE). Dependencies are installed separately. This inspection makes no determination about redistributing preinstalled wheels or a bundled Python runtime.

## Model inputs

The main balanced checkpoint combines a fit from [the original Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) with the four-bit lexical lookup and other retained fields from [MLX Community's text conversion](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text). The community card lists Apache 2.0. The staged original, [Unsloth comparison](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit) and [LiteRT-LM comparison](https://huggingface.co/litert-community/Qwen4-35B-A3B) each have an identical local LICENSE file headed Apache License, Version 2.0. Its SHA-256 is `bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a`. The two comparison models supply no weights to the main balanced checkpoint.

Keep the pinned source revision, conversion method, lookup provenance and any accompanying notices with any future weight release. Review the exact export separately, including tokenizer and template contents. No third-party weights, private evaluation data or live model service have been published by these tests.
