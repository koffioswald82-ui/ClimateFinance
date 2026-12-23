"""Retrieve only missing inputs and verify the study's original file digests."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

root = Path(__file__).resolve().parents[1]
urls = {
    "ppi.dta": "https://www.worldbank.org/content/dam/PPI/documents/2024-PPI-Full-DTA.dta",
    "owid.csv": "https://raw.githubusercontent.com/owid/co2-data/7c2082bcb5a4d340aa8b32a3374c68743848e2b0/owid-co2-data.csv",
}
for line in (root / "data/checksums").read_text().splitlines():
    expected, relative = line.split()
    path = root / relative
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(urls[path.name], timeout=120) as response:
            content = response.read()
    if hashlib.sha256(content).hexdigest() != expected:
        raise SystemExit(f"Unexpected digest for {relative}. Check source version.")
    if not path.exists():
        path.write_bytes(content)
    print(f"{relative} verified")
