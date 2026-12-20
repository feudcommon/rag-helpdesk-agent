from fastapi.testclient import TestClient

FAQ = (
    (
        "Invoices are emailed on the first day of every month and payment is due in fourteen "
        "days. A late fee applies after fourteen days. "
    )
    * 3
    + "\n\n"
    + "To factory reset the router hold the reset button for ten seconds until the lights blink. "
    * 3
).encode()


def upload(client: TestClient, headers: dict[str, str]) -> None:
    r = client.post(
        "/api/v1/documents", headers=headers, files={"file": ("faq.txt", FAQ, "text/plain")}
    )
    assert r.status_code == 202


def test_search_returns_traceable_evidence(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    upload(client, admin_headers)
    r = client.post("/api/v1/search", json={"query": "when are invoices emailed every month"})
    assert r.status_code == 200
    body = r.json()
    assert body["confident"] is True
    top = body["results"][0]
    assert top["filename"] == "faq.txt" and "Invoices" in top["text"]
    assert top["doc_id"] and top["chunk_index"] >= 0
    assert 0 <= top["score"] <= 1 and top["dense_score"] is not None
    assert body["threshold"] == 0.5 and "total_ms" in body["timings_ms"]


def test_search_reports_not_confident_for_unrelated_questions(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    upload(client, admin_headers)
    body = client.post("/api/v1/search", json={"query": "do you sell mobile phone plans"}).json()
    assert body["confident"] is False and body["results"] == []


def test_search_with_an_empty_knowledge_base(client: TestClient) -> None:
    body = client.post("/api/v1/search", json={"query": "anything"}).json()
    assert body["confident"] is False and body["top_score"] is None


def test_top_k_is_honoured(client: TestClient, admin_headers: dict[str, str]) -> None:
    upload(client, admin_headers)
    body = client.post("/api/v1/search", json={"query": "router invoices", "top_k": 1}).json()
    assert len(body["results"]) <= 1


def test_search_reflects_deleted_documents(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    upload(client, admin_headers)
    doc_id = client.get("/api/v1/documents").json()["items"][0]["id"]
    client.delete(f"/api/v1/documents/{doc_id}", headers=admin_headers)
    body = client.post("/api/v1/search", json={"query": "invoices emailed"}).json()
    assert body["confident"] is False


def test_invalid_requests_use_the_standard_error_shape(client: TestClient) -> None:
    for payload in ({"query": ""}, {"query": "x", "top_k": 0}, {"query": "x", "top_k": 99}, {}):
        r = client.post("/api/v1/search", json=payload)
        assert r.status_code == 422
        assert r.json()["error"]["code"] == "validation_failed"


def test_blank_but_non_empty_query_is_rejected(client: TestClient) -> None:
    r = client.post("/api/v1/search", json={"query": "   "})
    assert r.status_code == 422 and "empty" in r.json()["error"]["message"]
