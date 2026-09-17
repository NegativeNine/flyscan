"""Offline tests for verified publisher ZIP acquisition; no network calls."""
import json
import stat
import sys
from types import SimpleNamespace
import zipfile

import pytest

from flysec.ember_download import download_ember, extract_features, selected_archives, REPO_ID
from flysec.io_utils import FlySecError, sha256_file

REVISION = "a" * 40


def archive(tmp_path, name="APK_train.zip", members=None):
    path = tmp_path / name
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for item in (members if members is not None else ["dataset/2023-09-24_APK_train.jsonl"]):
            z.writestr(item, b'{"fixture":true}\n')
    return path


def offline(tmp_path, path, output="out", **kwargs):
    checksums = tmp_path / "checksums.json"
    checksums.write_text(json.dumps({path.name: sha256_file(path)}))
    return download_ember(tmp_path / output, file_type="APK", split="train",
                           archives=tmp_path, checksums=checksums, revision=REVISION, **kwargs)


def test_archive_selection():
    assert len(selected_archives()) == 13
    assert len(selected_archives("PE")) == 7
    assert selected_archives("APK", "train") == ["APK_train.zip"]
    assert selected_archives("PDF", "challenge") == ["challenge.zip"]
    assert "Dot_Net_test.zip" in selected_archives()
    for args in [("exe", "all"), ("PE", "validation")]:
        with pytest.raises(FlySecError): selected_archives(*args)


def test_archive_extracts_features_only(tmp_path):
    path = archive(tmp_path, members=["features/2023-09-24_APK_train.jsonl", "README.md", "malware.exe"])
    out = tmp_path / "out"; out.mkdir()
    hashes = extract_features(path, out, expected_split="train")
    assert set(hashes) == {"2023-09-24_APK_train.jsonl"}
    assert len(list(out.iterdir())) == 1


@pytest.mark.parametrize("bad", ["../escape.jsonl", "/absolute", "a\\b", "C:drive"])
def test_archive_path_traversal_refused(tmp_path, bad):
    path = archive(tmp_path, members=[bad])
    out = tmp_path / "out"; out.mkdir()
    with pytest.raises(FlySecError, match="Unsafe"):
        extract_features(path, out, expected_split="train")


@pytest.mark.parametrize("kind", [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFCHR])
def test_archive_links_and_special_files_refused(tmp_path, kind):
    member = zipfile.ZipInfo("link_train.jsonl")
    member.create_system = 3
    member.external_attr = (kind | 0o777) << 16
    path = archive(tmp_path, members=[member])
    out = tmp_path / "out"; out.mkdir()
    with pytest.raises(FlySecError, match="special files"):
        extract_features(path, out, expected_split="train")


def test_bad_checksum_never_publishes(tmp_path):
    archive(tmp_path)
    (tmp_path / "checksums.json").write_text(json.dumps({"APK_train.zip": "0"*64}))
    with pytest.raises(FlySecError, match="verification failed"):
        download_ember(tmp_path / "out", file_type="APK", split="train", archives=tmp_path,
                        checksums=tmp_path / "checksums.json", revision=REVISION)
    assert not (tmp_path / "out").exists()


def test_local_archive_verified_path(tmp_path):
    path = archive(tmp_path)
    result = offline(tmp_path, path)
    assert result["archive_verified"] and result["revision"] == REVISION
    assert result["feature_version"] == 3 and result["dataset"] == "EMBER2024"
    assert "caller-supplied" in result["checksum_origin"]
    assert path.exists() and (tmp_path / "out/download.json").exists()


def test_offline_requires_checksums_and_immutable_revision(tmp_path):
    path = archive(tmp_path)
    with pytest.raises(FlySecError, match="both"):
        download_ember(tmp_path / "out", archives=tmp_path)
    (tmp_path / "checksums.json").write_text(json.dumps({path.name: sha256_file(path)}))
    with pytest.raises(FlySecError, match="40-character"):
        download_ember(tmp_path / "out", archives=tmp_path, checksums=tmp_path / "checksums.json")


def mock_hub(monkeypatch, path, *, missing_hash=False, bad_revision=False):
    calls = []
    class API:
        def dataset_info(self, repo_id, **kwargs):
            calls.append((repo_id, kwargs))
            return SimpleNamespace(sha="main" if bad_revision else REVISION, siblings=[
                SimpleNamespace(rfilename=path.name, size=path.stat().st_size,
                                lfs=None if missing_hash else {"sha256": sha256_file(path)})])
    def fetch(**kwargs):
        calls.append(kwargs)
        return str(path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=API, hf_hub_download=fetch))
    return calls


def test_hub_revision_pinned_and_cache_preserved(tmp_path, monkeypatch):
    path = archive(tmp_path)
    calls = mock_hub(monkeypatch, path)
    result = download_ember(tmp_path / "out", file_type="APK", split="train", cache_dir=tmp_path / "cache")
    assert result["revision"] == REVISION
    assert calls[0] == (REPO_ID, {"revision": "main", "files_metadata": True})
    assert calls[1]["revision"] == REVISION and calls[1]["repo_id"] == REPO_ID
    assert path.exists()  # never unlink the shared Hugging Face cache


@pytest.mark.parametrize("flag,phrase", [("missing_hash", "LFS SHA256"), ("bad_revision", "immutable")])
def test_unverifiable_publisher_refused(tmp_path, monkeypatch, flag, phrase):
    path = archive(tmp_path)
    mock_hub(monkeypatch, path, **{flag: True})
    with pytest.raises(FlySecError, match=phrase):
        download_ember(tmp_path / "out", file_type="APK", split="train")
    assert not (tmp_path / "out").exists()


def test_download_network_failure_has_actionable_error(tmp_path, monkeypatch):
    class API:
        def dataset_info(self, *a, **kw): raise OSError("DNS unavailable")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(HfApi=API, hf_hub_download=lambda **kw: None))
    with pytest.raises(FlySecError, match="--archives"):
        download_ember(tmp_path / "out", file_type="APK", split="train")
    assert not (tmp_path / "out").exists()


def test_feature_members_role_size_duplicates_and_missing(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    path = archive(tmp_path, members=["unused.txt"])
    with pytest.raises(FlySecError, match="No feature"):
        extract_features(path, out, expected_split="train")
    path = archive(tmp_path, members=["test_features.jsonl"])
    with pytest.raises(FlySecError, match="wrong"):
        extract_features(path, out, expected_split="train")
    path = archive(tmp_path)
    with pytest.raises(FlySecError, match="size limit"):
        extract_features(path, out, expected_split="train", max_bytes=1)
    path = archive(tmp_path, members=["a/train_one.jsonl", "b/train_one.jsonl"])
    with pytest.raises(FlySecError, match="Duplicate"):
        extract_features(path, out, expected_split="train")


def test_corrupt_zip(tmp_path):
    path=tmp_path / "bad.zip";path.write_bytes(b"not a zip")
    out=tmp_path / "out";out.mkdir()
    with pytest.raises(FlySecError, match="Invalid"):
        extract_features(path,out,expected_split="train")


def test_missing_download_extra_has_install_hint(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(FlySecError, match="download"):
        download_ember(tmp_path / "out", file_type="APK", split="train")


def test_hub_fetch_failure_leaves_no_published_directory(tmp_path, monkeypatch):
    path = archive(tmp_path)
    mock_hub(monkeypatch, path)
    def fail(**kwargs): raise OSError("connection lost")
    monkeypatch.setattr(sys.modules["huggingface_hub"], "hf_hub_download", fail)
    with pytest.raises(FlySecError, match="reuse the Hub cache"):
        download_ember(tmp_path / "out", file_type="APK", split="train")
    assert path.exists() and not (tmp_path / "out").exists()


def test_cross_archive_casefold_collision_refused(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    (out / "APK_train.jsonl").write_text("original")
    path = archive(tmp_path, members=["apk_train.jsonl"])
    with pytest.raises(FlySecError, match="Duplicate"):
        extract_features(path, out, expected_split="train")
    assert (out / "APK_train.jsonl").read_text() == "original"
