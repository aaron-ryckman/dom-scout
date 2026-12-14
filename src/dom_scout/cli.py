"""Command-line entry points for prediction, server and bundle management."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

from . import __version__
from .weights import BACKBONE, download_weights, export_portable_weights, load_weights, package_release


def engine_parser(parser=None):
    parser = parser or argparse.ArgumentParser(prog="dom-scout-mcp")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--backbone", default=BACKBONE)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--precision", choices=("fp16", "bf16", "fp32"))
    parser.add_argument("--mode", choices=("hybrid", "scout"), default="hybrid")
    return parser


def load_engine(args):
    from .engine import DOMScout, HybridDOMAgent

    cls = HybridDOMAgent if args.mode == "hybrid" else DOMScout
    return cls(args.weights_dir, args.backbone, args.device, args.precision)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dom-scout")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = engine_parser(commands.add_parser("serve", help="Serve JSON requests over HTTP"))
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    for operation in ("shortlist", "step"):
        sub = engine_parser(commands.add_parser(operation, help=f"Run one {operation} request"))
        sub.set_defaults(mode="scout" if operation == "shortlist" else "hybrid")
        sub.add_argument("--input", type=argparse.FileType("r", encoding="utf-8"), default=sys.stdin,
                         help="JSON request as for HTTP (default stdin)")
    export = commands.add_parser("export-weights", help="Convert a matching pair of training checkpoints")
    export.add_argument("--scout-ckpt", required=True)
    export.add_argument("--hybrid-ckpt", required=True)
    export.add_argument("--out-dir", type=Path, required=True)
    fetch = commands.add_parser("download-weights", help="Install a verified release archive")
    fetch.add_argument("source", help="owner/repo for gh, or HTTPS/file URL")
    fetch.add_argument("--out-dir", type=Path, required=True)
    fetch.add_argument("--sha256", help="Trusted archive digest (required for URLs)")
    doctor = commands.add_parser("doctor", help="Report dependencies, device and optional bundle hashes")
    doctor.add_argument("--weights-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "export-weights":
            result = export_portable_weights(args.scout_ckpt, args.hybrid_ckpt, args.out_dir)
            package_release(args.out_dir)
        elif args.command == "download-weights":
            result = {"weights_dir": str(download_weights(args.source, args.out_dir, args.sha256))}
        elif args.command == "doctor":
            from .engine import resolve_device

            result = dict(version=__version__, device=str(resolve_device()), torch=version("torch"),
                          transformers=version("transformers"))
            if args.weights_dir:
                result["weights_sha256"] = load_weights(args.weights_dir)[1]
        elif args.command == "serve":
            from .server import serve

            return serve(load_engine(args), args.host, args.port)
        else:
            from .server import predict

            body = json.load(args.input)
            result = predict(load_engine(args), args.command, body)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
