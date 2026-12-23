import argparse
import hashlib
import io
import json
import runpy
import tarfile
from pathlib import Path

import pytest


SCRIPT = Path(__file__).parents[1] / "scripts/download_navverse_data.py"


def release(tmp_path, monkeypatch):
    module = runpy.run_path(str(SCRIPT))
    episode, scene, config = b"[]", b"mesh", b"a: 1\n"
    digest = lambda data: hashlib.sha256(data).hexdigest()
    manifest = {"episode_files": {"a.json": digest(episode)}, "scene_files": {"navmesh/a.bin": digest(scene)},
                "config_files": {"configs/a.yaml": digest(config)}, "shared_scene_directories": []}
    archive = tmp_path / "update.tar.gz"
    with tarfile.open(archive, "w:gz") as output:
        for name, data in {"episodes/test500/a.json": episode, "configs/a.yaml": config,
                           "episodes/test500/scene_data/navmesh/a.bin": scene, "vc_plus/city_test500.usd": b"repaired",
                           "episodes/test500/dataset_manifest.json": json.dumps(manifest).encode()}.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            output.addfile(member, io.BytesIO(data))
    root = tmp_path / "data"
    for name in ("vc_plus", "grscenes_commercial", "nvidia", "episodes"):
        (root / name).mkdir(parents=True)
    (root / "vc_plus/city.usd").write_bytes(b"base")
    scope = module["install_release_episodes"].__globals__
    monkeypatch.setitem(scope, "SCENE_UPDATE_SHA256", digest(archive.read_bytes()))
    monkeypatch.setitem(scope, "download_file", lambda *_, **__: archive)
    monkeypatch.setitem(scope, "validate_episode_layout", lambda _: {"episodes": 1})
    args = argparse.Namespace(repo_id="repo", token=None, download_dir=tmp_path, update_revision="main", keep_archive=True)
    return module, scope, args, root, archive


def test_existing_install_receives_update_once(tmp_path, monkeypatch):
    module, scope, args, root, archive = release(tmp_path, monkeypatch)
    install = module["install_release_episodes"]
    assert install(args, root, reuse_installed=True) == {"episodes": 1}
    assert (root / "vc_plus/city.usd").read_bytes() == b"base"
    assert (root / "vc_plus/city_test500.usd").read_bytes() == b"repaired"
    link = root / "episodes/test500/scene_data/vc_plus"
    assert link.is_symlink() and link.resolve() == root / "vc_plus"
    module["write_release_marker"](root / module["RELEASE_MARKER"], repo_id="repo", archive_name="base", checksum="0",
                                   counts={}, scene_update_sha256=scope["SCENE_UPDATE_SHA256"])
    archive.unlink()
    install(args, root, reuse_installed=True)


def test_changed_update_or_installed_file_is_rejected(tmp_path, monkeypatch):
    module, scope, args, root, _ = release(tmp_path, monkeypatch)
    expected = scope["SCENE_UPDATE_SHA256"]
    monkeypatch.setitem(scope, "SCENE_UPDATE_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        module["install_release_episodes"](args, root, reuse_installed=True)
    monkeypatch.setitem(scope, "SCENE_UPDATE_SHA256", expected)
    module["install_release_episodes"](args, root, reuse_installed=True)
    (root / "episodes/test500/a.json").write_text("[1]")
    with pytest.raises(RuntimeError, match="Incorrect Test500 file"):
        module["validate_test500"](root)
