"""Uploads the sample documents to a running backend and waits for indexing to finish.

Start the server first, then, from the backend folder:
    uv run python -m scripts.load_samples
"""

import sys
import time
from pathlib import Path

import httpx

from app.core.config import get_settings

BASE_URL = "http://localhost:8000/api/v1"
SAMPLES = Path(__file__).resolve().parents[2] / "data" / "sample_documents"


def main() -> int:
    headers = {"X-API-Key": get_settings().admin_api_key}
    files = sorted(p for p in SAMPLES.iterdir() if p.suffix in {".txt", ".pdf", ".docx"})
    if not files:
        print(f"No sample documents found in {SAMPLES}")
        return 1

    with httpx.Client(base_url=BASE_URL, headers=headers, timeout=30) as client:
        try:
            client.get("/health").raise_for_status()
        except httpx.HTTPError:
            print("Cannot reach the backend. Start it with: uv run uvicorn app.main:app --reload")
            return 1

        pending: dict[str, str] = {}
        for path in files:
            with path.open("rb") as handle:
                response = client.post("/documents", files={"file": (path.name, handle)})
            if response.status_code == 202:
                pending[response.json()["id"]] = path.name
                print(f"uploaded   {path.name}")
            else:
                print(f"skipped    {path.name}: {response.json()['error']['message']}")

        deadline = time.time() + 600  # the first run also downloads the embedding model
        while pending and time.time() < deadline:
            time.sleep(2)
            for doc_id, name in list(pending.items()):
                doc = client.get(f"/documents/{doc_id}").json()
                if doc["status"] == "indexed":
                    print(f"indexed    {name}: {doc['chunk_count']} chunks")
                    del pending[doc_id]
                elif doc["status"] == "failed":
                    print(f"FAILED     {name}: {doc['error_message']}")
                    del pending[doc_id]
        if pending:
            print("Timed out waiting for:", ", ".join(pending.values()))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
