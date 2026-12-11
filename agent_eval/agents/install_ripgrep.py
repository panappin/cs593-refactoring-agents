"""Install the pinned official Linux/amd64 binary inside a solving container only."""

import hashlib
import io
import subprocess
import tarfile
import urllib.request
from pathlib import Path

VERSION = "15.1.0"
ARCHIVE = f"ripgrep-{VERSION}-x86_64-unknown-linux-musl"
URL = f"https://github.com/BurntSushi/ripgrep/releases/download/{VERSION}/{ARCHIVE}.tar.gz"
# SHA-256 published on the official GitHub release asset.
SHA256 = "1c9297be4a084eea7ecaedf93eb03d058d6faae29bbc57ecdaf5063921491599"


def install(destination: Path = Path("/usr/local/bin/rg")) -> None:
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != SHA256:
        raise RuntimeError("Ripgrep archive checksum mismatch.")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
        member = bundle.getmember(f"{ARCHIVE}/rg")
        if not member.isfile():
            raise RuntimeError("Ripgrep archive does not contain the expected binary.")
        with bundle.extractfile(member) as binary:
            contents = binary.read()
    # Read one known member; do not extract archive paths into the container.
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(contents)
    destination.chmod(0o755)
    subprocess.run([str(destination), "--version"], check=True, timeout=10)


if __name__ == "__main__":
    install()
