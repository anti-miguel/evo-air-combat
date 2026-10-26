import hashlib
import json

from pig.resources import ASSETS


def test_bundled_asset_hashes_survive_installation():
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    for name, record in manifest["files"].items():
        data = (ASSETS / name).read_bytes()
        if name.endswith(".json"):
            data = data.replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == record["sha256"], name
