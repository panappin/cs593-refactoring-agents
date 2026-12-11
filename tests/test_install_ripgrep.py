"""Exercise binary installation with a tiny in-memory archive, no network/processes."""

import hashlib
import io
import tarfile
from unittest.mock import Mock

import pytest

from agent_eval.agents import install_ripgrep


def archive_bytes():
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as bundle:
        for name, content in [
            (f"{install_ripgrep.ARCHIVE}/rg", b"fake-binary"),
            ("../outside", b"must-not-extract"),
        ]:
            member = tarfile.TarInfo(name)
            member.size = len(content)
            bundle.addfile(member, io.BytesIO(content))
    return stream.getvalue()


@pytest.mark.parametrize("correct_checksum", [True, False])
def test_download_is_verified_before_installing(tmp_path, monkeypatch, correct_checksum):
    archive = archive_bytes()
    download = Mock(return_value=io.BytesIO(archive))
    monkeypatch.setattr(install_ripgrep.urllib.request, "urlopen", download)
    monkeypatch.setattr(
        install_ripgrep,
        "SHA256",
        hashlib.sha256(archive).hexdigest() if correct_checksum else "0" * 64,
    )
    runner = Mock()
    monkeypatch.setattr(install_ripgrep.subprocess, "run", runner)
    destination = tmp_path / "bin" / "rg"
    if correct_checksum:
        install_ripgrep.install(destination)
        assert destination.read_bytes() == b"fake-binary"
        assert sorted(p.name for p in tmp_path.rglob("*")) == ["bin", "rg"]
        runner.assert_called_once_with([str(destination), "--version"], check=True, timeout=10)
    else:
        with pytest.raises(RuntimeError, match="checksum"):
            install_ripgrep.install(destination)
        assert not destination.exists()
        runner.assert_not_called()
    download.assert_called_once_with(install_ripgrep.URL, timeout=60)
