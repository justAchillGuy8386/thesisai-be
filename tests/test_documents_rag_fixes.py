"""Document versions, extraction, embeddings, retrieval and the knowledge profile."""
from datetime import datetime, timedelta
import sys

import docx
import pytest

from app.core.config import settings
from app.models.document import Document
from app.models.document_chunk import DocumentChunk
from app.models.knowledge_profile import ProjectKnowledgeProfile
from app.models.project import ThesisProject
from app.repositories.chunk_repo import chunk_repo
from app.services.chunking_service import chunking_service
from app.services.document_extractor import ExtractedPage, document_extractor
from app.services.document_service import document_service
from app.services.embedding_service import EmbeddingUnavailableError, embedding_service
from app.services.knowledge_profile_service import knowledge_profile_service
from app.services.rag_retriever import rag_retriever
from tests.test_access_control import make_user

# app.services exports the service object under the module's name
document_module = sys.modules["app.services.document_service"]


@pytest.fixture
def project(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(document_module.storage_provider, "base_dir", tmp_path.resolve())
    user, headers = make_user(db_session, "student")
    item = ThesisProject(student_id=user.id, title="Đề tài", topic="CNTT", status="IN_PROGRESS")
    db_session.add(item)
    db_session.commit()
    item.headers = headers
    return item


def docx_bytes(tmp_path, *paragraphs):
    document = docx.Document()
    for text in paragraphs:
        document.add_paragraph(text)
    path = tmp_path / "source.docx"
    document.save(str(path))
    return path.read_bytes()


def upload(client, project, name, content):
    return client.post(
        f"/api/projects/{project.id}/documents/upload",
        files={"file": (name, content, "application/octet-stream")},
        headers=project.headers,
    )


def state(db):
    db.expire_all()
    return {
        d.original_filename: (d.processing_status, d.is_archived, any(c.is_active for c in d.chunks))
        for d in db.query(Document)
    }


V1 = "Hệ thống phiên bản một dùng MySQL để lưu dữ liệu đơn hàng của cửa hàng."
V2 = "Hệ thống phiên bản hai chuyển sang PostgreSQL để lưu dữ liệu đơn hàng."


def test_new_version_replaces_the_old_one_only_when_ready(db_session, api_client, project, tmp_path):
    assert upload(api_client, project, "v1.docx", docx_bytes(tmp_path, V1)).status_code == 201
    assert upload(api_client, project, "broken.pdf", b"not a pdf").status_code == 201
    assert state(db_session) == {"v1.docx": ("ready", False, True), "broken.pdf": ("failed", False, False)}

    upload(api_client, project, "v2.docx", docx_bytes(tmp_path, V2))
    assert state(db_session)["v1.docx"] == ("ready", True, False)
    assert state(db_session)["v2.docx"] == ("ready", False, True)


def test_deleting_the_current_version_restores_the_previous_one(db_session, api_client, project, tmp_path):
    upload(api_client, project, "v1.docx", docx_bytes(tmp_path, V1))
    v2 = upload(api_client, project, "v2.docx", docx_bytes(tmp_path, V2)).json()
    resp = api_client.delete(f"/api/projects/{project.id}/documents/{v2['id']}", headers=project.headers)
    assert resp.status_code == 200 and "v1" in resp.json()["message"]
    assert state(db_session) == {"v1.docx": ("ready", False, True)}


def test_reprocessing_keeps_chunk_ids_and_adds_no_duplicates(db_session, api_client, project, tmp_path):
    doc = upload(api_client, project, "v1.docx", docx_bytes(tmp_path, V1)).json()
    before = [c.id for c in db_session.query(DocumentChunk)]
    # A duplicate left by an earlier version of the pipeline
    db_session.add(
        DocumentChunk(document_id=doc["id"], project_id=project.id, chunk_index=0, text=V1, is_active=True)
    )
    db_session.commit()
    assert len(chunk_repo.get_active_chunks_by_project(db_session, project.id)) == 1

    url = f"/api/projects/{project.id}/documents/{doc['id']}/reprocess"
    assert api_client.post(url, headers=project.headers).status_code == 202
    db_session.expire_all()
    chunks = db_session.query(DocumentChunk).all()
    assert [c.id for c in chunks] == before
    assert chunks[0].embedding_model == settings.EMBEDDING_MODEL


def test_document_fails_and_old_one_stays_when_embeddings_are_unavailable(
    db_session, api_client, project, tmp_path, monkeypatch
):
    upload(api_client, project, "v1.docx", docx_bytes(tmp_path, V1))
    monkeypatch.setattr(settings, "ALLOW_FAKE_EMBEDDINGS", False)
    doc = upload(api_client, project, "v2.docx", docx_bytes(tmp_path, V2)).json()
    assert state(db_session) == {"v1.docx": ("ready", False, True), "v2.docx": ("failed", False, False)}
    assert "Ollama" in db_session.get(Document, doc["id"]).error_message

    monkeypatch.setattr(settings, "ALLOW_FAKE_EMBEDDINGS", True)
    api_client.post(f"/api/projects/{project.id}/documents/{doc['id']}/reprocess", headers=project.headers)
    assert state(db_session) == {"v1.docx": ("ready", True, False), "v2.docx": ("ready", False, True)}


def test_unexpected_processing_error_hides_details(db_session, api_client, project, tmp_path, monkeypatch):
    def broken(_pages):
        raise RuntimeError(r"D:\secret\file")

    monkeypatch.setattr(chunking_service, "chunk_extracted_pages", broken)
    doc = upload(api_client, project, "v1.docx", docx_bytes(tmp_path, V1)).json()
    message = db_session.get(Document, doc["id"]).error_message
    assert "Xử lý lại" in message and "secret" not in message


def test_upload_limits_and_legacy_formats(api_client, project, monkeypatch):
    legacy = upload(api_client, project, "cu.doc", b"x")
    assert legacy.status_code == 400 and ".docx" in legacy.json()["detail"]
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 1)
    assert upload(api_client, project, "to.pdf", b"x" * (1024 * 1024 + 1)).status_code == 413


# ---------------------------------------------------------------- extraction and chunking


def test_docx_tables_keep_their_place_caption_and_header(tmp_path):
    document = docx.Document()
    document.add_heading("Thiết kế dữ liệu", level=1)
    document.add_paragraph("Đoạn trước bảng.")
    document.add_paragraph("Bảng 3.2: mon_an")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Tên cột", "Ý nghĩa"
    for i in range(40):
        cells = table.add_row().cells
        cells[0].text, cells[1].text = f"cot_{i}", f"Mô tả của cột số {i}"
    document.add_paragraph("Đoạn sau bảng.")
    path = tmp_path / "t.docx"
    document.save(str(path))

    pages = document_extractor.extract(path, "t.docx")
    assert {p.page_number for p in pages} == {None}
    text = "\n\n".join(p.text for p in pages)
    assert text.index("trước bảng") < text.index("cot_0 | ") < text.index("cot_39 | ") < text.index("sau bảng")

    chunks = chunking_service.chunk_extracted_pages(pages)
    with_rows = [c for c in chunks if "cot_" in c.text]
    assert len(with_rows) > 1
    assert all("Bảng 3.2: mon_an" in c.text and "Tên cột | Ý nghĩa" in c.text for c in with_rows)


def test_text_without_sentence_ends_is_split_without_losing_words():
    words = [f"từ{i}" for i in range(1000)]
    chunks = chunking_service.chunk_extracted_pages([ExtractedPage(3, None, " ".join(words) + " " + "x" * 1500)])
    assert max(len(c.text) for c in chunks) <= chunking_service.target_chunk_size + chunking_service.overlap_size
    joined = " ".join(c.text for c in chunks)
    assert all(w in joined for w in words)
    assert joined.count("x") == 1500


def test_corrupt_file_message_has_no_path(tmp_path):
    path = tmp_path / "bad.docx"
    path.write_bytes(b"nope")
    with pytest.raises(ValueError) as error:
        document_extractor.extract(path, "bad.docx")
    assert str(tmp_path) not in str(error.value) and "DOCX" in str(error.value)


# ---------------------------------------------------------------- embeddings and retrieval


def test_no_fake_vectors_outside_tests(monkeypatch):
    monkeypatch.setattr(settings, "ALLOW_FAKE_EMBEDDINGS", False)
    with pytest.raises(EmbeddingUnavailableError):
        embedding_service.embed_batch(["a"])


def test_rag_threshold_and_missing_llm_are_reported(db_session, api_client, project, tmp_path, monkeypatch):
    upload(api_client, project, "v1.docx", docx_bytes(tmp_path, V1))
    url = f"/api/projects/{project.id}/rag/query"

    data = api_client.post(url, json={"query": V1}, headers=project.headers).json()
    assert data["has_evidence"] is True and data["answered_by_llm"] is False
    assert "không phải câu trả lời do AI viết" in data["answer"]

    monkeypatch.setattr(settings, "RAG_MIN_SIMILARITY", 0.99)
    data = api_client.post(url, json={"query": "Cách nấu phở bò"}, headers=project.headers).json()
    assert data["has_evidence"] is False and data["citations"] == []

    monkeypatch.setattr(settings, "ALLOW_FAKE_EMBEDDINGS", False)
    assert api_client.post(url, json={"query": V1}, headers=project.headers).status_code == 503


def test_retrieval_skips_duplicate_passages(db_session, api_client, project, tmp_path):
    doc = upload(api_client, project, "v1.docx", docx_bytes(tmp_path, V1)).json()
    db_session.add(DocumentChunk(
        document_id=doc["id"], project_id=project.id, chunk_index=0, text=V1,
        embedding=embedding_service.embed_text(V1),
    ))
    db_session.commit()
    assert len(rag_retriever.retrieve(db_session, project.id, V1, top_k=4)) == 1


# ---------------------------------------------------------------- knowledge profile


def test_template_profile_says_so(db_session, api_client, project, tmp_path):
    upload(api_client, project, "v1.docx", docx_bytes(tmp_path, V1))
    url = f"/api/projects/{project.id}/knowledge-profile"
    profile = api_client.get(url, headers=project.headers).json()
    assert profile["status"] == "ready" and profile["profile_data"]["source"] == "template"
    assert profile["version"] == 1

    api_client.post(f"{url}/generate", json={}, headers=project.headers)
    assert api_client.get(url, headers=project.headers).json()["version"] == 2


def test_stuck_profile_can_be_generated_again(db_session, api_client, project, tmp_path):
    upload(api_client, project, "v1.docx", docx_bytes(tmp_path, V1))
    row = db_session.query(ProjectKnowledgeProfile).one()
    url = f"/api/projects/{project.id}/knowledge-profile/generate"

    row.status, row.updated_at = "generating", datetime.utcnow()
    db_session.commit()
    api_client.post(url, json={}, headers=project.headers)
    db_session.expire_all()
    assert row.status == "generating"

    row.updated_at = datetime.utcnow() - timedelta(hours=1)
    db_session.commit()
    api_client.post(url, json={}, headers=project.headers)
    db_session.expire_all()
    assert row.status == "ready"


def test_profile_without_documents_ends_as_failed(db_session, api_client, project):
    url = f"/api/projects/{project.id}/knowledge-profile"
    api_client.post(f"{url}/generate", json={}, headers=project.headers)
    assert api_client.get(url, headers=project.headers).json()["status"] == "failed"


def test_profile_reads_passages_spread_over_the_thesis():
    chunks = [
        DocumentChunk(id=i, chunk_index=i, text=f"Đoạn {i} mô tả kiến trúc hệ thống và cơ sở dữ liệu. " * 4)
        for i in range(100)
    ]
    sampled = knowledge_profile_service._sample_chunks(chunks)
    assert len(sampled) == knowledge_profile_service.MAX_PASSAGES
    assert sampled[0].id == 0 and sampled[-1].id > 85
