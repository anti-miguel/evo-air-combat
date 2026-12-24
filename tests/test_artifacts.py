import hashlib
import json
from pathlib import Path

from evo.resources import ASSETS


def test_bundled_asset_hashes_survive_installation():
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    for name, record in manifest["files"].items():
        data = (ASSETS / name).read_bytes()
        if name.endswith(".json"):
            data = data.replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == record["sha256"], name


def test_curated_report_hashes():
    reports = Path(__file__).resolve().parents[1] / "reports"
    manifest = json.loads((reports / "provenance.json").read_bytes())
    for name, record in manifest.items():
        if isinstance(record, dict) and "public_sha256" in record:
            data = (reports / name).read_bytes()
            if name.endswith(".json"):
                data = data.replace(b"\r\n", b"\n")
            assert hashlib.sha256(data).hexdigest() == record["public_sha256"], name
