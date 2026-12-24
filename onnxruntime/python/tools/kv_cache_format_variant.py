# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# --------------------------------------------------------------------------
"""Write a graph-only KV cache format variant of an ONNX model.

The KV cache format of PagedAttention, SparsePagedAttention, and DynamicSparseAttention is part of the model: the
k_cache_format / v_cache_format node attributes, the cache input and output types, and the side-plane inputs and
outputs some formats use. This tool writes another format into a copy of the graph, so a package can ship it as a model
file (for example model_k8v4.onnx next to model.onnx) that a runtime selects, e.g. through a profile in
genai_config.json.

Only the graph changes. Initializers stored in external data files are neither read nor copied. The variant references
the same files by the same relative paths, so it is written to the directory of the source model.

The rewrite assumes that the target execution provider is built with every optional KV cache kernel. A build without
them rejects the variant when it creates the session.

Example:
    python -m onnxruntime.tools.kv_cache_format_variant --input model.onnx --output model_k8v4.onnx --kv-format k8v4
"""

from __future__ import annotations

import argparse
import os
import sys

from onnxruntime.capi import _pybind_state as C


def make_kv_cache_format_variant(
    model: bytes,
    kv_format: str | None = None,
    layer_formats: dict[str, str] | None = None,
    strict: bool = True,
    target_providers: list[str] | None = None,
    model_path: str | os.PathLike | None = None,
) -> bytes | None:
    """Write KV cache formats into a serialized model.

    Args:
        model: The serialized ModelProto. Initializers in external data files stay references.
        kv_format: The K/V format pair of every layer: a preset name such as "k8v4", one side applied to both K and V,
            or "k=<side>|v=<side>".
        layer_formats: Pairs for individual layers, keyed by the name of the layer's key-cache graph input. They replace
            `kv_format` for those layers.
        strict: Fail when a format cannot be applied to a node. Otherwise leave that node unchanged.
        target_providers: The execution providers the variant runs on, in registration order. Defaults to CUDA.
        model_path: Path of the source model. Resolving the graph reads any small external initializer it needs (such
            as a constant Gather index) relative to it.

    Returns:
        The serialized variant, or None when the formats leave the model unchanged.
    """
    layer_formats = dict(layer_formats or {})
    if not kv_format and not layer_formats:
        raise ValueError("Specify a KV cache format or at least one layer format.")
    providers = list(target_providers) if target_providers else ["CUDAExecutionProvider"]
    return C.apply_kv_cache_layout(
        model, kv_format or "", layer_formats, strict, providers, os.fspath(model_path) if model_path else ""
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n", 1)[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True, help="Source ONNX model.")
    parser.add_argument(
        "--output", required=True, help="New file to write the variant to, in the directory of the source model."
    )
    parser.add_argument(
        "--kv-format",
        help="K/V format of every layer: a preset name such as k8v4 or nvfp4_g16, or a pair 'k=<side>|v=<side>'.",
    )
    parser.add_argument(
        "--layer-format",
        action="append",
        default=[],
        metavar="KEY_INPUT=PAIR",
        help="Format pair for the layer whose key-cache graph input is KEY_INPUT. May be repeated.",
    )
    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="Leave nodes a format cannot be applied to unchanged instead of failing.",
    )
    parser.add_argument(
        "--target-provider",
        action="append",
        dest="target_providers",
        help="Execution provider the variant runs on, in registration order (default: CUDAExecutionProvider). "
        "May be repeated.",
    )
    args = parser.parse_args(argv)

    layer_formats = {}
    for entry in args.layer_format:
        name, sep, spec = entry.partition("=")
        if not sep or not name or not spec:
            parser.error(f"--layer-format expects KEY_INPUT=PAIR, got '{entry}'.")
        layer_formats[name] = spec
    if not args.kv_format and not layer_formats:
        parser.error("Specify --kv-format or at least one --layer-format.")

    # External data references resolve against the directory the model is opened from, so symlinks in that directory's
    # path are resolved but a symlinked model file (e.g. in a Hugging Face snapshot) is not followed.
    source = os.path.abspath(args.input)
    output = os.path.abspath(args.output)
    source_dir = os.path.normcase(os.path.realpath(os.path.dirname(source)))
    if source_dir != os.path.normcase(os.path.realpath(os.path.dirname(output))):
        parser.error("--output must be in the directory of --input, where the external data references resolve.")

    with open(source, "rb") as f:
        model = f.read()
    variant = make_kv_cache_format_variant(
        model,
        args.kv_format,
        layer_formats,
        strict=not args.no_strict,
        target_providers=args.target_providers,
        model_path=source,
    )
    if variant is None:
        print("The KV cache formats leave the model unchanged; no variant written.", file=sys.stderr)
        return 1
    # Never replace an existing file: it may be the source model, a hard link to it, or a weights file it references.
    try:
        with open(output, "xb") as f:
            f.write(variant)
    except FileExistsError:
        parser.error(f"--output '{args.output}' already exists; choose a new file name.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
