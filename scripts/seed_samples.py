"""Upload the sample knowledge base (samples/knowledge-base/*.md) to a running API.

Usage: python scripts/seed_samples.py [http://localhost:8000]
Only uses the standard library, so it runs without the project's dependencies.
"""

import json
import sys
import uuid
import urllib.request
from pathlib import Path

COLLECTIONS = {"employee-handbook.md": "hr", "support-plans.md": "product"}


def upload(base: str, path: Path, collection: str) -> dict:
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="collection"\r\n\r\n{collection}\r\n'.encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
        f"Content-Type: text/markdown\r\n\r\n".encode() + path.read_bytes() + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    req = urllib.request.Request(
        f"{base}/api/v1/documents",
        data=b"".join(parts),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main() -> None:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
    folder = Path(__file__).resolve().parent.parent / "samples" / "knowledge-base"
    for path in sorted(folder.glob("*.md")):
        res = upload(base, path, COLLECTIONS.get(path.name, "support"))
        print(f"{res['title']}: {res['chunks_indexed']} passages ({'hybrid' if res['vector_search'] else 'BM25 only'})")


if __name__ == "__main__":
    main()
