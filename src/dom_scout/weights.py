"""Export, verify and install the two inference-only adapters."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

from . import __version__

BACKBONE = "Qwen/Qwen3-1.7B"
FORMAT = "dom_scout_v1"
ARCHIVE = f"dom-scout-weights-v{__version__}.tar.gz"
KINDS = {"scout.pt": "dom_port_v2", "hybrid.pt": "dom_hybrid_a5"}
BUNDLE = (*KINDS, "manifest.json")
SCOUT_FIELDS = """
d_g gnn_layers gnn_ffn_mult gnn_dropout d_p pointer_key aside_rotate aside_seed use_lora
lora_r lora_alpha lora_dropout lora_targets init_w_own init_w_ctx init_gamma aux_gnn_weight
action_weight max_history max_text_toks max_ctx_toks max_goal_toks seed
""".split()
READER_FIELDS = "top_k topk_budget train_value_gen max_ctx max_new_tokens max_history".split()
LORA_FIELDS = "r alpha dropout targets model_seed".split()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _config(source, fields):
    clean = {key: source[key] for key in fields if key in source}
    for key, value in clean.items():
        if key in ("targets", "lora_targets"):
            if isinstance(value, (list, tuple)) and set(value) <= {"q_proj", "k_proj", "v_proj", "o_proj"}:
                continue
        elif key == "pointer_key":
            if value in ("both", "gnn", "hidden"):
                continue
        elif type(value) in (float, int, bool):
            continue
        raise ValueError(f"Unsupported configuration value for {key}")
    return clean


def _portable(source, filename):
    import torch

    if source["kind"] != KINDS[filename] or source.get("synthetic"):
        raise ValueError(f"Wrong checkpoint kind for {filename}")
    state = {}
    for key, value in source["trainable"].items():
        if not re.fullmatch(r"[A-Za-z0-9_.]+", key) or not isinstance(value, torch.Tensor):
            raise ValueError("Invalid adapter tensor")
        # Drop tensor attributes and unrelated bytes in shared storage.
        state[key] = value.detach().clone(memory_format=torch.contiguous_format)
    scout = filename == "scout.pt"
    result = dict(format=FORMAT, kind=source["kind"], step=int(source["step"]), state_dict=state,
                  cfg=_config(source["cfg"], SCOUT_FIELDS if scout else READER_FIELDS))
    if scout:
        result["x0_rms"] = float(state["projector.x0_rms"])
    else:
        result["lora_cfg"] = _config(source["lora_cfg"], LORA_FIELDS)
    return result


def _read(stream):
    import torch

    return torch.load(stream, map_location="cpu", weights_only=True)


def _publish(stage, dest, names):
    # Commit the manifest last. A reader racing an update fails checksum validation.
    for name in names:
        os.replace(stage / name, dest / name)


def export_portable_weights(scout_ckpt, hybrid_ckpt, out_dir) -> dict:
    """Export only inference configuration and tensors from a matching training pair."""
    import torch

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    hybrid = _read(hybrid_ckpt)
    original = Path(scout_ckpt).read_bytes()
    if hybrid["retriever"]["retriever_sha256"] != hashlib.sha256(original).hexdigest():
        raise ValueError("Hybrid was trained with a different scout")
    manifest = dict(version=__version__, backbone_hf_id=BACKBONE, files={})
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        for filename, source in zip(KINDS, (_read(io.BytesIO(original)), hybrid)):
            data = _portable(source, filename)
            if filename == "hybrid.pt":
                data["scout_sha256"] = manifest["files"]["scout.pt"]["sha256"]
            path = stage / filename
            # The flat stream has no ZIP member paths or output directory names.
            torch.save(data, path, _use_new_zipfile_serialization=False)
            manifest["files"][filename] = dict(bytes=path.stat().st_size, sha256=sha256_file(path))
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        load_weights(stage)
        _publish(stage, dest, BUNDLE)
    return manifest


def load_weights(weights_dir, hybrid=True):
    """Verify hashes before restricted deserialization, then check cross-adapter identity."""
    root = Path(weights_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != __version__ or manifest["backbone_hf_id"] != BACKBONE:
        raise ValueError("Unsupported bundle version or backbone")
    weights, hashes = {}, {}
    for name, kind in KINDS.items():
        if not hybrid and name == "hybrid.pt":
            continue
        meta = manifest["files"][name]
        data = (root / name).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if len(data) != meta["bytes"] or digest != meta["sha256"]:
            raise ValueError(f"Size or SHA256 mismatch for {name}")
        adapter = _read(io.BytesIO(data))
        if adapter["format"] != FORMAT or adapter["kind"] != kind:
            raise ValueError(f"Unsupported format or kind for {name}")
        weights[name], hashes[name] = adapter, digest
    if hybrid and weights["hybrid.pt"]["scout_sha256"] != hashes["scout.pt"]:
        raise ValueError("Hybrid and scout do not match")
    return weights, hashes


def package_release(out_dir) -> Path:
    """Create a flat archive and checksum list alongside the verified weights."""
    root = Path(out_dir)
    load_weights(root)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        with tarfile.open(stage / ARCHIVE, "w:gz") as archive:
            for name in BUNDLE:
                data = (root / name).read_bytes()
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        sums = [f"{sha256_file(root / name)}  {name}\n" for name in BUNDLE]
        sums.append(f"{sha256_file(stage / ARCHIVE)}  {ARCHIVE}\n")
        (stage / "SHA256SUMS.txt").write_text("".join(sums), encoding="ascii")
        _publish(stage, root, (ARCHIVE, "SHA256SUMS.txt"))
    return root / ARCHIVE


def download_weights(source: str, out_dir, sha256: str | None = None) -> Path:
    """Use authenticated gh for owner/repo, or a pinned HTTPS or file URL."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        bundle = stage / ARCHIVE
        if re.fullmatch(r"[\w.-]+/[\w.-]+", source):
            subprocess.run(["gh", "release", "download", f"v{__version__}", "--repo", source,
                            "--pattern", ARCHIVE, "--pattern", "SHA256SUMS.txt", "--dir", tmp], check=True)
            if not sha256:
                lines = (stage / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
                sha256 = dict((name, digest) for digest, name in map(str.split, lines)).get(ARCHIVE)
        elif source.startswith(("https://", "file://")) and sha256:
            with urlopen(source, timeout=60) as response, bundle.open("wb") as output:
                shutil.copyfileobj(response, output)
        else:
            raise ValueError("Supply owner/repo or a URL with a trusted SHA256")
        if sha256_file(bundle) != sha256:
            raise ValueError("Archive SHA256 mismatch")
        seen = set()
        with tarfile.open(bundle, "r:gz") as tar:
            for member in tar:
                if (member.name not in BUNDLE or member.name in seen or not member.isfile()
                        or not 0 < member.size <= 128 * 1024 * 1024):
                    raise ValueError("Unexpected archive member")
                seen.add(member.name)
                with tar.extractfile(member) as src, (stage / member.name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        if seen != set(BUNDLE):
            raise ValueError("Incomplete bundle")
        load_weights(stage)
        _publish(stage, root, BUNDLE)
    return root
