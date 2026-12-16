"""Command-line entry points for prediction, server and bundle management."""

import argparse
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from . import __version__
from .weights import (
    BACKBONE_V2, FORMAT_V2, download_weights, export_portable_weights,
    export_portable_weights_v2, load_weights, package_release, read_manifest,
)


def engine_parser(parser=None):
    parser = parser or argparse.ArgumentParser(prog="dom-scout-mcp")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--backbone", help="Override the model ID from the bundle")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"))
    parser.add_argument("--mode", choices=("auto", "zoom", "scout", "hybrid"), default="auto")
    parser.add_argument("--union", action="store_true", help="Include MiniLM candidates in Zoom")
    parser.add_argument("--top-m", type=int, help="Zoom candidate budget (128 pure, 100 with --union)")
    return parser


def resolve_mode(args, manifest):
    """Resolve tool availability without loading the model."""
    mode = args.mode
    v2 = manifest["format"] == FORMAT_V2
    command = getattr(args, "command", "serve")
    if mode == "auto":
        mode = "zoom" if v2 else ("scout" if command == "shortlist" else "hybrid")
    if command == "step" and mode != "hybrid":
        raise ValueError("Step requires a v1 hybrid bundle")
    if (v2 and mode == "hybrid") or (not v2 and mode == "zoom"):
        raise ValueError("Mode is incompatible with the bundle format")
    if mode != "zoom" and (args.union or args.top_m is not None):
        raise ValueError("--union and --top-m require zoom mode")
    if args.union and "cross.pt" not in manifest["files"]:
        raise ValueError("--union requires cross.pt")
    if args.top_m is not None and not 1 <= args.top_m <= 256:
        raise ValueError("--top-m must be in 1..256")
    return mode


def load_engine(args):
    from .engine import DOMScout, HybridDOMAgent

    manifest = read_manifest(args.weights_dir)
    mode = resolve_mode(args, manifest)
    backbone = args.backbone or manifest.get("backbone_hf_id", BACKBONE_V2)
    if mode == "hybrid":
        return HybridDOMAgent(args.weights_dir, backbone, args.device, args.precision)
    return DOMScout(args.weights_dir, backbone, args.device, args.precision,
                    mode=mode, use_union=args.union, top_m=args.top_m)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dom-scout")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = engine_parser(commands.add_parser("serve", help="Serve JSON requests over HTTP"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    for operation in ("shortlist", "step"):
        sub = engine_parser(commands.add_parser(operation, help=f"Run one {operation} request"))
        sub.add_argument("--input", type=argparse.FileType("r", encoding="utf-8"), default=sys.stdin,
                         help="JSON request as for HTTP (default stdin)")
    export = commands.add_parser("export-weights", help="Convert a matching pair of training checkpoints")
    export.add_argument("--scout-ckpt", required=True)
    reader = export.add_mutually_exclusive_group(required=True)
    reader.add_argument("--hybrid-ckpt")
    reader.add_argument("--zoom-ckpt")
    export.add_argument("--cross-ckpt")
    export.add_argument("--variant", choices=("4b", "1.7b"), help="Optional release archive variant label")
    export.add_argument("--out-dir", type=Path, required=True)
    fetch = commands.add_parser("download-weights", help="Install a verified release archive")
    fetch.add_argument("source", help="owner/repo for gh, or HTTPS/file URL")
    fetch.add_argument("--out-dir", type=Path, required=True)
    fetch.add_argument("--sha256", help="Trusted archive digest (required for URLs)")
    fetch.add_argument("--variant", choices=("4b", "1.7b"), default="4b",
                       help="Model size variant (4b flagship default, or 1.7b legacy preview)")
    fetch.add_argument("--release", help="Optional GitHub release tag (defaults to v<version>, e.g. v0.2.2)")
    doctor = commands.add_parser("doctor", help="Report dependencies, device and optional bundle hashes")
    doctor.add_argument("--weights-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "export-weights":
            if args.zoom_ckpt:
                result = export_portable_weights_v2(args.scout_ckpt, args.zoom_ckpt, args.out_dir, args.cross_ckpt)
            elif args.cross_ckpt:
                parser.error("--cross-ckpt requires --zoom-ckpt")
            else:
                result = export_portable_weights(args.scout_ckpt, args.hybrid_ckpt, args.out_dir)
            package_release(args.out_dir, variant=args.variant)
        elif args.command == "download-weights":
            result = {"weights_dir": str(download_weights(args.source, args.out_dir, args.sha256,
                                                          variant=args.variant, release=args.release))}
        elif args.command == "doctor":
            from .engine import resolve_device

            result = dict(version=__version__, device=str(resolve_device()), torch=version("torch"),
                          transformers=version("transformers"))
            if args.weights_dir:
                manifest = read_manifest(args.weights_dir)
                result.update(format=manifest["format"], backbone_hf_id=manifest["backbone_hf_id"])
                if "cross.pt" in manifest["files"]:
                    result["cross_backbone_hf_id"] = manifest["cross_backbone_hf_id"]
                result["weights_sha256"] = load_weights(args.weights_dir, cross="cross.pt" in manifest["files"])[1]
        elif args.command == "serve":
            from .server import serve

            return serve(load_engine(args), args.host, args.port)
        else:
            from .server import predict

            body = json.load(args.input)
            result = predict(load_engine(args), args.command, body)
    except subprocess.CalledProcessError as exc:
        parser.error(
            f"Download command failed (exit {exc.returncode}). "
            "Ensure GitHub CLI (gh) is authenticated and you have access to the repository and release tag."
        )
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
