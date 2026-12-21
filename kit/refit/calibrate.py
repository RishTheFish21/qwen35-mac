"""Recover the 96 public training documents and their calibration activations."""

from __future__ import annotations

import os
from time import perf_counter

import numpy as np
from convert import pack
from nanoquant_mlx.active_bundle import Bundle
from nanoquant_mlx.qwen4_chat import Codec
from refit.alg import q35_corpus as corpus
from refit.alg import q35_gather
from refit.alg.q35_natural import ROWS, groups, positions
from refit.common import deployment, pin, verify


def examples(c, paths, codec):
    # Request only the preselected training records. There is no model-driven
    # selection, validation split or answer file in this archive.
    docs = {}
    for source, spec in c["training"].items():
        path = paths[source]
        verify(path, spec["size"], spec["hash"])
        wanted = {v["row"]: v for v in c["documents"] if v["file"] == source}
        start = 0
        for block in corpus.blocks(path, source):
            for index in sorted(i for i in wanted if start <= i < start + len(block)):
                header = wanted.pop(index)
                row = block.slice(index - start, 1).to_pylist()[0]
                parsed = corpus.classify(source, row)
                if not parsed or parsed[0] != header["domain"]:
                    raise ValueError("Document type differs from the reference")
                result = corpus.render(codec, *parsed)
                if (
                    not result
                    or len(result[0]) != header["tokens"]
                    or pin(result[0]) != header["sha256"]
                ):
                    raise ValueError("Document tokenization differs from the reference")
                docs[source, index] = header | {"ids": result[0]}
            if not wanted:
                break
            start += len(block)
        if wanted:
            raise ValueError("Missing calibration documents")
    if len(docs) != 96:
        raise ValueError("Require 96 distinct records")
    return [docs[d["file"], d["row"]] for d in c["documents"]]


def capture(c, community, paths, folder, guard):
    import mlx.core as mx
    from nanoquant_mlx.active_canonical import Canonical
    from nanoquant_mlx.mac.common import limits
    from nanoquant_mlx.qwen4_model import Block, State, Weights

    limits()
    deployment(community, "community")
    docs = examples(c, paths, Codec(community))
    depth = 40
    partitions = list(groups(docs))
    chosen = [positions(len(d["ids"])) for d in docs]
    sequences = [
        [d["ids"][i : i + 96] for i in range(0, len(d["ids"]), 96)] for d in docs
    ]
    ndoc = len(docs)
    with Bundle(community, verify=True, bulk=True) as store:
        table = Weights(store, "model.embed_tokens.")
        hidden = []
        for sequence in sequences:
            parts = [mx.tile(table.rows(part), (1, 1, 4)) for part in sequence]
            mx.eval(parts)
            hidden.append(parts)
        del table
        lexical = store.lexical
        for layer in range(depth):
            t = perf_counter()
            last = layer == depth - 1
            block = (
                Block(store, layer, 0)
                if last
                else Block(store, layer, 256, factory=Canonical)
            )
            bank = None if last else block.weights(block.slots.data)
            if bank is not None:
                block.slots.validated()
            bits = np.empty((ndoc, ROWS, 2048), dtype="<u2")
            routes = np.empty((ndoc, ROWS, 8), dtype=np.uint8)
            prob = np.empty((ndoc, ROWS, 8), dtype="<f4")
            gaps = np.empty((ndoc, ROWS), dtype="<f4")
            for group in partitions:
                if layer == 1:
                    store.lexical, _ = q35_gather.prefetch(
                        store, [docs[j]["ids"] for j in group]
                    )
                for j in group:
                    state = State()
                    pos = cursor = 0
                    for k, part in enumerate(sequences[j]):
                        w = block.prepare(
                            hidden[j][k], part, state, pos, True, None, direct=True
                        )
                        # Use exactly the same arithmetic and causal state as the streaming decoder.
                        if not last:
                            hidden[j][k] = block.finish(w, bank, w[-1])
                        x = w[1]
                        if x.dtype != mx.bfloat16:
                            raise TypeError("Unexpected hidden precision")
                        logits = x.astype(mx.float32) @ block.w.get("mlp.gate.weight").T
                        top = mx.take_along_axis(logits, w[-1], axis=-1)
                        gap = (
                            mx.min(top, axis=-1)
                            + mx.partition(-logits, 8, axis=-1)[..., 8]
                        )
                        mx.eval(hidden[j][k], state.arrays(), x, w[-1], w[3], gap)
                        take = (
                            chosen[j][
                                (chosen[j] >= pos) & (chosen[j] < pos + len(part))
                            ]
                            - pos
                        )
                        end = cursor + len(take)
                        sl = slice(cursor, end)
                        bits[j, sl] = np.asarray(mx.view(x[0], mx.uint16))[take]
                        ids = np.asarray(w[-1][0])[take]
                        if ids.size and (ids.max() >= 256 or ids.min() < 0):
                            raise ValueError("Invalid active bank")
                        routes[j, sl] = ids
                        prob[j, sl] = np.asarray(w[3][0].astype(mx.float32))[take]
                        gaps[j, sl] = np.asarray(gap[0])[take]
                        cursor = end
                        pos += len(part)
                        del w, x, logits, gap, top
                    if cursor != ROWS or pos != docs[j]["tokens"]:
                        raise ArithmeticError("Missing activation rows")
                store.lexical = lexical
            mx.synchronize()
            del bank, block, state
            if not np.isfinite(gaps).all() or np.min(gaps) < -1e-3:
                raise ValueError("Router boundary error")
            entry = c["traces"][layer]

            def save(fd, bits=bits, routes=routes, prob=prob, gaps=gaps):
                with os.fdopen(os.dup(fd), "wb") as out:
                    np.savez(
                        out,
                        x=bits.reshape(-1, 2048),
                        ids=routes.reshape(-1, 8),
                        p=prob.reshape(-1, 8),
                        gap=gaps.ravel(),
                    )

            wrote = pack.component(
                folder, entry["file"], entry["bytes"], entry["sha256"], save, guard
            )
            print(
                f"{layer + 1}/40 {'Captured' if wrote else 'Rechecked'} {entry['file']} in {perf_counter() - t:.1f} s",
                flush=True,
            )
            del save, bits, routes, prob, gaps
