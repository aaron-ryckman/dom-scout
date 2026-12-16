"""Portable bundle checks using small, synthetic tensor stores."""

import io
import json
import tarfile
from pathlib import Path

import pytest
import torch

from dom_scout.weights import (
    BACKBONE, BACKBONE_V2, CROSS_BACKBONE, download_weights, export_portable_weights_v2,
    load_weights, package_release, read_manifest, sha256_file,
)


SCOUT_CFG = dict(d_g=256, gate_cap=0.35, init_gate_logit=-1.79, gnn_key_alpha=0.25,
                 ptr_init_scale=20.0, ptr_max_scale=50.0, late_interact=True, d_li=128,
                 bidir_layers=2, bidir_d=384, bidir_heads=6, bidir_ff=768, bidir_dropout=0.1)
ZOOM_CFG = dict(lora_r=16, lora_alpha=16.0, bidir_layers=2, top_m=100, max_seq_toks=1536)


def checkpoints(tmp_path, backbone=BACKBONE_V2):
    scout, zoom, cross = (tmp_path / name for name in ("s.pt", "z.pt", "c.pt"))
    marker = str(tmp_path / "private-run")
    # A narrow view and a tensor attribute both retain unrelated bytes in training.
    blob = torch.tensor(list(marker.encode()) + [1, 2, 3, 4], dtype=torch.uint8)
    view = blob[-4:].reshape(2, 2).T
    view.note = marker
    torch.save(dict(kind="dom_scout_v4", step=1, backbone=backbone,
                    trainable={"projector.x0_rms": torch.tensor(0.25), "extra.0": view},
                    cfg=dict(SCOUT_CFG, out=marker)), scout)
    torch.save(dict(kind="dom_zoom_v5", step=2, backbone=backbone,
                    trainable={"slot_embed": torch.ones(2)}, args=dict(ZOOM_CFG, scout_ckpt=marker)), zoom)
    torch.save(dict(kind="dom_cross_v5", step=3, backbone=CROSS_BACKBONE,
                    state_dict={"encoder.0": view}, args=dict(max_len=160, path=marker)), cross)
    return scout, zoom, cross


def assert_portable(root):
    forbidden = [b"/" + prefix for prefix in (b"home/", b"models", b"data")]
    if len(Path.home().name) > 5:
        forbidden.append(Path.home().name.encode())
    for name in (*read_manifest(root)["files"], "manifest.json"):
        blob = (Path(root) / name).read_bytes()
        assert b"private-run" not in blob
        assert all(marker not in blob for marker in forbidden)
        assert not blob.startswith(b"PK")


@pytest.mark.parametrize("backbone,union", [(BACKBONE_V2, True), (BACKBONE, False)])
def test_v2_bundle_roundtrip(tmp_path, backbone, union):
    scout, zoom, cross = checkpoints(tmp_path, backbone)
    root = tmp_path / "bundle"
    manifest = export_portable_weights_v2(scout, zoom, root, cross if union else None)
    assert_portable(root)
    assert manifest == read_manifest(root)
    assert manifest["format"] == "dom_scout_v2" and manifest["version"] == "0.2.0"
    assert manifest["backbone_hf_id"] == backbone
    assert set(load_weights(root, zoom=False)[0]) == {"scout.pt"}
    assert set(load_weights(root)[0]) == {"scout.pt", "zoom.pt"}
    weights, hashes = load_weights(root, cross=union)
    assert hashes == {name: sha256_file(root / name) for name in manifest["files"]}
    assert weights["scout.pt"]["cfg"] == SCOUT_CFG
    view = weights["scout.pt"]["state_dict"]["extra.0"]
    assert view.is_contiguous() and view.tolist() == [[1, 3], [2, 4]]
    assert weights["zoom.pt"]["cfg"] == ZOOM_CFG
    assert weights["zoom.pt"]["scout_sha256"] == hashes["scout.pt"]
    if union:
        assert manifest["cross_backbone_hf_id"] == CROSS_BACKBONE
        assert weights["cross.pt"]["cfg"] == {"max_len": 160}
    else:
        assert "cross_backbone_hf_id" not in manifest and "cross.pt" not in hashes
        with pytest.raises(ValueError, match="cross.pt"):
            load_weights(root, cross=True)
    archive = package_release(root)
    assert archive.name == "dom-scout-weights-v0.2.0.tar.gz"
    with tarfile.open(archive) as tar:
        assert tar.getnames() == [*hashes, "manifest.json"]
        assert all(not member.uname and not member.gname for member in tar)
    installed = download_weights(archive.as_uri(), tmp_path / "copy", sha256_file(archive))
    assert load_weights(installed, cross=union)[1] == hashes


def test_legacy_manifest_without_format(tmp_path):
    manifest = dict(version="0.1.0", backbone_hf_id=BACKBONE, files={})
    for name, kind in (("scout.pt", "dom_port_v2"), ("hybrid.pt", "dom_hybrid_a5")):
        data = dict(format="dom_scout_v1", kind=kind, state_dict={"w": torch.ones(1)})
        if name == "hybrid.pt":
            data["scout_sha256"] = manifest["files"]["scout.pt"]["sha256"]
        path = tmp_path / name
        torch.save(data, path, _use_new_zipfile_serialization=False)
        manifest["files"][name] = dict(bytes=path.stat().st_size, sha256=sha256_file(path))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert read_manifest(tmp_path)["format"] == "dom_scout_v1"
    assert set(load_weights(tmp_path, False)[0]) == {"scout.pt"}
    assert package_release(tmp_path).name == "dom-scout-weights-v0.1.0.tar.gz"


@pytest.mark.parametrize("change", [
    dict(format="unknown"), dict(version="0.1.0"), dict(backbone_hf_id="../unexpected"),
    dict(cross_backbone_hf_id="../unexpected"), dict(files={"../outside.pt": {}}),
])
def test_v2_reject_invalid_manifest(tmp_path, change):
    manifest = dict(format="dom_scout_v2", version="0.2.0", backbone_hf_id=BACKBONE_V2,
                    cross_backbone_hf_id=CROSS_BACKBONE,
                    files={"scout.pt": {}, "zoom.pt": {}, "cross.pt": {}})
    (tmp_path / "manifest.json").write_text(json.dumps({**manifest, **change}))
    with pytest.raises(ValueError):
        read_manifest(tmp_path)


def test_v2_hashes_checked_before_deserialization(tmp_path, monkeypatch):
    scout, zoom, cross = checkpoints(tmp_path)
    root = tmp_path / "bundle"
    export_portable_weights_v2(scout, zoom, root, cross)
    data = (root / "cross.pt").read_bytes()
    (root / "cross.pt").write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    assert len(load_weights(root)[0]) == 2
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("unverified deserialization"))
    with pytest.raises(ValueError, match="SHA256 mismatch for cross.pt"):
        load_weights(root, cross=True)
    with pytest.raises(ValueError, match="SHA256 mismatch for cross.pt"):
        package_release(root)


def test_v2_mismatched_scout(tmp_path):
    scout, zoom, _ = checkpoints(tmp_path)
    root = tmp_path / "bundle"
    manifest = export_portable_weights_v2(scout, zoom, root)
    path = root / "zoom.pt"
    data = torch.load(path, weights_only=True)
    data["scout_sha256"] = "0" * 64
    torch.save(data, path, _use_new_zipfile_serialization=False)
    manifest["files"][path.name] = dict(bytes=path.stat().st_size, sha256=sha256_file(path))
    (root / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="do not match"):
        load_weights(root)


@pytest.mark.parametrize("change", [
    dict(backbone=BACKBONE), dict(backbone="../unexpected"), dict(kind="dom_scout_v4"),
    dict(args={"lora_r": "invalid"}), dict(trainable={"../bad": torch.ones(1)}),
    dict(trainable={"weight": "invalid"}), dict(scout_sha256="0" * 64),
    dict(trainable={"weight": torch.tensor(list(b"/" + b"home/"), dtype=torch.uint8)}),
])
def test_v2_invalid_training_data(tmp_path, change):
    scout, zoom, _ = checkpoints(tmp_path)
    root = tmp_path / "bundle"
    torch.save(dict(torch.load(zoom, weights_only=True), **change), zoom)
    with pytest.raises(ValueError):
        export_portable_weights_v2(scout, zoom, root)
    assert not list(root.iterdir())


@pytest.mark.parametrize("extra", ["../outside.pt", "extra.pt", "scout.pt", "hybrid.pt", "cross.pt", "link"])
def test_v2_disallowed_archive_members(tmp_path, extra):
    scout, zoom, _ = checkpoints(tmp_path)
    root = tmp_path / "bundle"
    export_portable_weights_v2(scout, zoom, root)
    archive = tmp_path / "invalid.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in ("scout.pt", "zoom.pt", "manifest.json"):
            data = (root / name).read_bytes()
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
        member = tarfile.TarInfo(extra)
        if extra == "link":
            member.name = "cross.pt"
            member.type = tarfile.SYMTYPE
            member.linkname = "scout.pt"
        member.size = 1
        tar.addfile(member, io.BytesIO(b"!"))
    dest = tmp_path / "copy"
    with pytest.raises(ValueError, match="archive member"):
        download_weights(archive.as_uri(), dest, sha256_file(archive))
    assert not list(dest.iterdir())


def test_download_weights_release_tag_validation(tmp_path):
    with pytest.raises(ValueError, match="Invalid release tag"):
        download_weights("owner/repo", tmp_path / "out", release="../bad")
