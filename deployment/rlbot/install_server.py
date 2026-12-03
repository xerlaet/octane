"""Download a checksum-pinned official Linux server. Does not run it."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

VERSION = "v5.0.0"
SHA256 = "29ea72ea1b322be205ebbd1f1df621cec395c1719fbf14ad86b477bd4ac40e75"
URL = f"https://github.com/RLBot/core/releases/download/{VERSION}/RLBotServer"


def install(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("RLBotServer download checksum mismatch")
    target = Path(__file__).parent / "bin/RLBotServer"
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(data)
    target.chmod(0o755)
    print(f"Installed {VERSION} at {target} (SHA-256 verified); nothing launched.")


if __name__ == "__main__":
    with urlopen(URL, timeout=60) as response:
        install(response.read())
