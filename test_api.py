# test_api.py
# Needs Ollama and the server running: uvicorn app.main:app --reload
import time
from pathlib import Path

import requests

BASE_URL = "http://127.0.0.1:8000"
SAMPLE_CONTRACT = Path(__file__).parent / "sample_contract.txt"


def test_health_check():
    response = requests.get(f"{BASE_URL}/", timeout=5)
    assert response.status_code == 200
    print("Health check OK:", response.json())


def test_ask():
    # Generous timeout: the local model can take a while, especially on first load.
    response = requests.post(
        f"{BASE_URL}/ask",
        json={"question": "What is a force majeure clause?"},
        timeout=120,
    )
    assert response.status_code == 200
    print("Ask OK:", response.json())


def ask_when_ready(question, document_id, max_wait=60):
    """Ask about one contract, retrying while /ask answers 409 because it is still processing."""
    deadline = time.monotonic() + max_wait
    while True:
        response = requests.post(
            f"{BASE_URL}/ask",
            json={"question": question, "document_id": document_id},
            timeout=120,
        )
        still_processing = response.status_code == 409 and "processing" in response.json()["detail"]
        if not still_processing or time.monotonic() > deadline:
            return response
        time.sleep(0.5)


def test_upload_and_ask():
    with open(SAMPLE_CONTRACT, "rb") as f:
        response = requests.post(f"{BASE_URL}/upload", files={"file": (SAMPLE_CONTRACT.name, f)}, timeout=30)
    assert response.status_code == 200, response.text
    document_id = response.json()["document_id"]
    print("Uploaded:", document_id)

    response = ask_when_ready("What is the notice period to terminate for convenience?", document_id)
    assert response.status_code == 200, response.text
    result = response.json()
    print("RAG answer:", result["answer"])
    print("Quotes:", [citation["quote"] for citation in result["citations"]])
    print("Clauses used:", result["clauses_used"])

    # Clause 4.2 of the sample contract says ninety (90) days.
    assert result["clauses_used"] > 0
    assert result["status"] == "answered"
    assert "90" in result["answer"] or "ninety" in result["answer"].lower()
    assert any("4.2" in citation["clause"] for citation in result["citations"])
    assert all(citation["document_id"] == document_id for citation in result["citations"])


if __name__ == "__main__":
    test_health_check()
    test_ask()
    test_upload_and_ask()
    print("All checks passed")
