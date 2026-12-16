"""Export, verify and install portable Scout bundles."""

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
BACKBONE_V2 = "Qwen/Qwen3-4B"
CROSS_BACKBONE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FORMAT = "dom_scout_v1"
FORMAT_V2 = "dom_scout_v2"
VERSIONS = {FORMAT: "0.1.0", FORMAT_V2: "0.2.0"}
VARIANT_BACKBONES = {"4b": BACKBONE_V2, "1.7b": BACKBONE}
VARIANTS = tuple(VARIANT_BACKBONES)
ARCHIVE = f"dom-scout-weights-v{VERSIONS[FORMAT_V2]}.tar.gz"


def archive_filename(version: str = VERSIONS[FORMAT_V2], variant: str | None = None) -> str:
    if variant in (None, "4b"):
        return f"dom-scout-weights-v{version}.tar.gz"
    if variant not in VARIANT_BACKBONES:
        raise ValueError(f"Unsupported weights variant: {variant}")
    return f"dom-scout-weights-{variant}-v{version}.tar.gz"


def _parse_checksums(text: str) -> dict[str, str]:
    digests: dict[str, str] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError("Invalid SHA256SUMS.txt entry")
        digest, name = parts
        if name in digests:
            raise ValueError(f"Duplicate SHA256SUMS.txt entry for {name}")
        digests[name] = digest
    return digests


KINDS = {"scout.pt": "dom_port_v2", "hybrid.pt": "dom_hybrid_a5"}
KINDS_V2 = {"scout.pt": "dom_scout_v4", "zoom.pt": "dom_zoom_v5", "cross.pt": "dom_cross_v5"}
BUNDLE = (*KINDS, "manifest.json")
ALLOWED_MEMBERS = set(BUNDLE) | set(KINDS_V2)
MAX_MEMBER_BYTES = 256 * 1024 * 1024
SCOUT_FIELDS = """
d_g gnn_layers gnn_ffn_mult gnn_dropout d_p pointer_key aside_rotate aside_seed use_lora
lora_r lora_alpha lora_dropout lora_targets init_w_own init_w_ctx init_gamma aux_gnn_weight
action_weight max_history max_text_toks max_ctx_toks max_goal_toks seed
""".split()
READER_FIELDS = "top_k topk_budget train_value_gen max_ctx max_new_tokens max_history".split()
LORA_FIELDS = "r alpha dropout targets model_seed".split()
FIELDS_V2 = {
    "scout.pt": SCOUT_FIELDS + (
        "gate_cap init_gate_logit gnn_key_alpha ptr_init_scale ptr_max_scale late_interact "
        "d_li bidir_layers bidir_d bidir_heads bidir_ff bidir_dropout"
    ).split(),
    "zoom.pt": "lora_r lora_alpha bidir_layers top_m max_seq_toks".split(),
    "cross.pt": ["max_len"],
}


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
            if isinstance(value, (list, tuple)) and all(
                name in ("q_proj", "k_proj", "v_proj", "o_proj") for name in value
            ):
                continue
        elif key == "pointer_key":
            if value in ("both", "gnn", "hidden"):
                continue
        elif type(value) in (float, int, bool):
            continue
        raise ValueError(f"Unsupported configuration value for {key}")
    return clean


def _validate_state(state):
    import torch

    if not isinstance(state, dict):
        raise ValueError("Expected adapter tensor mapping")
    for key, value in state.items():
        if (not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_.]+", key)
                or not isinstance(value, torch.Tensor) or value.layout != torch.strided):
            raise ValueError("Invalid adapter tensor")


def _portable(source, filename, fmt):
    import torch

    kinds = KINDS if fmt == FORMAT else KINDS_V2
    if source["kind"] != kinds[filename] or source.get("synthetic"):
        raise ValueError(f"Wrong checkpoint kind for {filename}")
    tensors = source["state_dict" if filename == "cross.pt" else "trainable"]
    _validate_state(tensors)
    # Drop tensor attributes and unrelated bytes in shared storage.
    state = {k: v.detach().clone(memory_format=torch.contiguous_format) for k, v in tensors.items()}
    result = dict(format=fmt, kind=source["kind"], step=int(source["step"]), state_dict=state)
    if fmt == FORMAT_V2:
        # The Zoom and MiniLM trainers persist options under args.
        config = source.get("cfg", source.get("args", {}))
        result["cfg"] = _config(config, FIELDS_V2[filename])
        result["backbone"] = source["backbone"]
    elif filename == "scout.pt":
        result["cfg"] = _config(source["cfg"], SCOUT_FIELDS)
        result["x0_rms"] = float(state["projector.x0_rms"])
    else:
        result["cfg"] = _config(source["cfg"], READER_FIELDS)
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
    return _export(scout_ckpt, hybrid_ckpt, out_dir, FORMAT)


def export_portable_weights_v2(scout_ckpt, zoom_ckpt, out_dir, cross_ckpt=None) -> dict:
    """Export a shared-backbone Scout/Zoom pair and optional MiniLM reranker."""
    return _export(scout_ckpt, zoom_ckpt, out_dir, FORMAT_V2, cross_ckpt)


def _export(scout_ckpt, reader_ckpt, out_dir, fmt, cross_ckpt=None):
    import torch

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    reader = _read(reader_ckpt)
    original = Path(scout_ckpt).read_bytes()
    expected = reader["retriever"]["retriever_sha256"] if fmt == FORMAT else reader.get("scout_sha256")
    if (fmt == FORMAT or expected is not None) and expected != hashlib.sha256(original).hexdigest():
        raise ValueError("Reader was trained with a different scout")
    scout = _read(io.BytesIO(original))
    del original
    backbone = BACKBONE if fmt == FORMAT else scout["backbone"]
    manifest = dict(format=fmt, version=VERSIONS[fmt], backbone_hf_id=backbone, files={})
    sources = {"scout.pt": scout, "hybrid.pt" if fmt == FORMAT else "zoom.pt": reader}
    if cross_ckpt is not None:
        sources["cross.pt"] = _read(cross_ckpt)
        manifest["cross_backbone_hf_id"] = sources["cross.pt"]["backbone"]
    _validate_backbones(manifest)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        for filename, source in sources.items():
            data = _portable(source, filename, fmt)
            if filename in ("hybrid.pt", "zoom.pt"):
                if fmt == FORMAT_V2 and data["backbone"] != backbone:
                    raise ValueError("Scout and Zoom backbones do not match")
                data["scout_sha256"] = manifest["files"]["scout.pt"]["sha256"]
            path = stage / filename
            # The flat stream has no ZIP member paths or output directory names.
            torch.save(data, path, _use_new_zipfile_serialization=False)
            manifest["files"][filename] = dict(bytes=path.stat().st_size, sha256=sha256_file(path))
            del data
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        load_weights(stage, cross=cross_ckpt is not None)
        _publish(stage, dest, (*sources, "manifest.json"))
    return manifest


def _validate_backbones(manifest):
    allowed = (BACKBONE,) if manifest["format"] == FORMAT else (BACKBONE_V2, BACKBONE)
    if manifest.get("backbone_hf_id") not in allowed:
        raise ValueError("Unsupported bundle backbone")
    if "cross_backbone_hf_id" in manifest and (
        manifest["format"] != FORMAT_V2 or manifest["cross_backbone_hf_id"] != CROSS_BACKBONE
    ):
        raise ValueError("Unsupported cross encoder backbone")


def _parse_manifest(raw):
    _check_portable(raw)
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError("Invalid bundle manifest")
    fmt = manifest.setdefault("format", FORMAT)
    if not isinstance(fmt, str) or fmt not in VERSIONS or manifest.get("version") != VERSIONS[fmt]:
        raise ValueError("Unsupported bundle format or version")
    _validate_backbones(manifest)
    files = set(manifest["files"])
    required = set(KINDS) if fmt == FORMAT else {"scout.pt", "zoom.pt"}
    if fmt == FORMAT_V2 and "cross_backbone_hf_id" in manifest:
        required.add("cross.pt")
    if files != required:
        raise ValueError("Unexpected or missing bundle files")
    return manifest


def read_manifest(weights_dir) -> dict:
    """Read validated bundle metadata, including the format of legacy manifests."""
    return _parse_manifest((Path(weights_dir) / "manifest.json").read_bytes())


def _check_portable(data):
    markers = [b"/" + prefix for prefix in (b"home/", b"models", b"data")]
    user = Path.home().name
    if len(user) > 5:
        markers.append(user.encode())
    if any(marker in data for marker in markers):
        raise ValueError("Non-portable bundle bytes")


def _verified_files(root, manifest, names):
    # Pin and verify all requested bytes before deserializing even the first file.
    blobs = {}
    for name in names:
        meta = manifest["files"][name]
        data = (root / name).read_bytes()
        if (not isinstance(meta, dict) or len(data) != meta.get("bytes")
                or hashlib.sha256(data).hexdigest() != meta.get("sha256")):
            raise ValueError(f"Size or SHA256 mismatch for {name}")
        _check_portable(data)
        blobs[name] = data
    return blobs


def _deserialize(manifest, blobs):
    fmt = manifest["format"]
    kinds = KINDS if fmt == FORMAT else KINDS_V2
    weights, hashes = {}, {}
    for name, data in blobs.items():
        adapter = _read(io.BytesIO(data))
        if adapter["format"] != fmt or adapter["kind"] != kinds[name]:
            raise ValueError(f"Unsupported format or kind for {name}")
        _validate_state(adapter["state_dict"])
        if fmt == FORMAT_V2:
            field = "cross_backbone_hf_id" if name == "cross.pt" else "backbone_hf_id"
            if adapter.get("backbone") != manifest[field]:
                raise ValueError(f"Wrong backbone for {name}")
        weights[name], hashes[name] = adapter, manifest["files"][name]["sha256"]
    for name in ("hybrid.pt", "zoom.pt"):
        if name in weights and weights[name].get("scout_sha256") != hashes["scout.pt"]:
            raise ValueError(f"{name} and scout do not match")
    return weights, hashes


def load_weights(weights_dir, hybrid=True, zoom=True, cross=False):
    """Verify and load the requested adapters, checking their shared Scout identity."""
    manifest = read_manifest(weights_dir)
    names = ["scout.pt"]
    if manifest["format"] == FORMAT:
        if hybrid:
            names.append("hybrid.pt")
    else:
        if zoom:
            names.append("zoom.pt")
        if cross:
            if "cross.pt" not in manifest["files"]:
                raise ValueError("Union requires a bundle with cross.pt")
            names.append("cross.pt")
    return _deserialize(manifest, _verified_files(Path(weights_dir), manifest, names))


def package_release(out_dir, variant: str | None = None) -> Path:
    """Create a flat archive and checksum list alongside the verified weights."""
    root = Path(out_dir)
    raw = (root / "manifest.json").read_bytes()
    manifest = _parse_manifest(raw)
    if manifest["format"] == FORMAT_V2 and variant is not None:
        expected_backbone = VARIANT_BACKBONES.get(variant)
        if expected_backbone is None or manifest["backbone_hf_id"] != expected_backbone:
            raise ValueError(f"Bundle backbone {manifest['backbone_hf_id']} does not match variant {variant}")
    blobs = _verified_files(root, manifest, manifest["files"])
    _deserialize(manifest, blobs)
    blobs["manifest.json"] = raw
    filename = archive_filename(manifest["version"], variant)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        with tarfile.open(stage / filename, "w:gz") as archive:
            for name, data in blobs.items():
                if not 0 < len(data) <= MAX_MEMBER_BYTES:
                    raise ValueError("Invalid archive member size")
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        sums = [f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in blobs.items()]
        sums.append(f"{sha256_file(stage / filename)}  {filename}\n")
        (stage / "SHA256SUMS.txt").write_text("".join(sums), encoding="ascii")
        _publish(stage, root, (filename, "SHA256SUMS.txt"))
    return root / filename


def download_weights(source: str, out_dir, sha256: str | None = None, variant: str | None = None,
                     release: str | None = None) -> Path:
    """Use authenticated gh for owner/repo, or a pinned HTTPS or file URL."""
    archive_name = archive_filename(VERSIONS[FORMAT_V2], variant)
    tag = release or f"v{__version__}"
    if not re.fullmatch(r"v[0-9A-Za-z._-]+", tag):
        raise ValueError(f"Invalid release tag: {tag}")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        bundle = stage / archive_name
        if re.fullmatch(r"[\w.-]+/[\w.-]+", source):
            subprocess.run(["gh", "release", "download", tag, "--repo", source,
                            "--pattern", archive_name, "--pattern", "SHA256SUMS.txt", "--dir", tmp], check=True)
            if not sha256:
                checksums = _parse_checksums((stage / "SHA256SUMS.txt").read_text(encoding="ascii"))
                sha256 = checksums.get(archive_name)
                if not sha256:
                    raise ValueError(f"Missing SHA256SUMS.txt entry for {archive_name}")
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
                if (member.name not in ALLOWED_MEMBERS or member.name in seen
                        or member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.issparse()
                        or not 0 < member.size <= MAX_MEMBER_BYTES):
                    raise ValueError("Unexpected archive member")
                seen.add(member.name)
                with tar.extractfile(member) as src, (stage / member.name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        if "manifest.json" not in seen:
            raise ValueError("Incomplete bundle")
        manifest = read_manifest(stage)
        if variant is not None and manifest["format"] == FORMAT_V2:
            if manifest["backbone_hf_id"] != VARIANT_BACKBONES[variant]:
                raise ValueError(f"Downloaded bundle backbone {manifest['backbone_hf_id']} does not match variant {variant}")
        if seen != {*manifest["files"], "manifest.json"}:
            raise ValueError("Missing or unexpected archive members")
        load_weights(stage, cross="cross.pt" in seen)
        _publish(stage, root, (*manifest["files"], "manifest.json"))
    return root
