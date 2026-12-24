from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import SecretStr

from copilot.api.app import create_app
from copilot.audit import AuditLog
from copilot.config import Settings
from copilot.graph.builder import build_graph
from tests.fakes import VPN_DOC, make_deps


def make_client(tmp_path, *replies, admin_key="s3cret-test-key"):
    settings = Settings(
        _env_file=None,
        audit_db_path=tmp_path / "audit.db",
        upload_dir=tmp_path / "uploads",
        admin_api_key=SecretStr(admin_key) if admin_key else None,
    )
    deps, _, _ = make_deps(*replies, docs=[VPN_DOC])
    store = InMemoryVectorStore(DeterministicFakeEmbedding(size=16))
    app = create_app(settings=settings, graph=build_graph(deps), vectorstore=store)
    return TestClient(app), settings, store


def test_home_page_renders(tmp_path):
    client, _, _ = make_client(tmp_path)
    with client:
        response = client.get("/")
    assert response.status_code == 200
    assert "Enterprise Knowledge Copilot" in response.text


def test_chat_returns_answer_and_writes_audit(tmp_path):
    client, settings, _ = make_client(
        tmp_path, '{"route": "kb"}', '{"grade": "good"}', "Use the VPN client."
    )
    with client:
        response = client.post("/api/chat", json={"question": "How do I use the VPN?"})

    body = response.json()
    assert response.status_code == 200
    assert body["source_used"] == "private_kb"
    assert body["final_query"] == "How do I use the VPN?"
    assert body["confidence"] == "low"  # prose reply, so the fallback applies
    assert body["suggested_ticket"] is None
    assert AuditLog(settings.audit_db_path).recent()[0]["source_used"] == "private_kb"


def test_chat_rejects_too_short_question(tmp_path):
    client, _, _ = make_client(tmp_path)
    with client:
        assert client.post("/api/chat", json={"question": "x"}).status_code == 422


def test_ingest_requires_admin_key(tmp_path):
    client, _, _ = make_client(tmp_path)
    with client:
        response = client.post(
            "/api/ingest",
            files={"file": ("kb.md", b"# VPN\nUse the client.", "text/markdown")},
            headers={"X-Admin-Key": "wrong"},
        )
    assert response.status_code == 401


def test_ingest_disabled_without_admin_key(tmp_path):
    client, _, _ = make_client(tmp_path, admin_key=None)
    with client:
        response = client.post("/api/ingest", files={"file": ("kb.md", b"text", "text/markdown")})
    assert response.status_code == 503


def test_ingest_indexes_file_and_strips_directories(tmp_path):
    client, settings, store = make_client(tmp_path)
    with client:
        response = client.post(
            "/api/ingest",
            files={"file": ("../../evil.md", b"# VPN\nUse the client.", "text/markdown")},
            headers={"X-Admin-Key": "s3cret-test-key"},
        )
    assert response.status_code == 200
    assert response.json() == {"file": "evil.md", "chunks": 1}
    assert (settings.upload_dir / "evil.md").exists()
    assert len(store.store) == 1


def test_ingest_rejects_unsupported_type(tmp_path):
    client, _, _ = make_client(tmp_path)
    with client:
        response = client.post(
            "/api/ingest",
            files={"file": ("data.exe", b"MZ", "application/octet-stream")},
            headers={"X-Admin-Key": "s3cret-test-key"},
        )
    assert response.status_code == 400


def test_chat_returns_suggested_ticket(tmp_path):
    reply = (
        '{"answer": "Contact IT.", "confidence": "medium", "suggested_ticket": '
        '{"title": "Laptop will not boot", "description": "Black screen.", '
        '"priority": "high", "category": "hardware"}}'
    )
    client, _, _ = make_client(tmp_path, '{"route": "kb"}', '{"grade": "good"}', reply)
    with client:
        body = client.post("/api/chat", json={"question": "My laptop won't boot"}).json()

    assert body["confidence"] == "medium"
    assert body["suggested_ticket"]["category"] == "hardware"
    assert body["suggested_ticket"]["priority"] == "high"
