import asyncio
import io
from types import SimpleNamespace

import pymupdf as fitz
import pytest
from docx import Document as WordDocument
from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from starlette.datastructures import Headers, UploadFile

from app.db.session import Base
from app.core.config import Settings
from app.models import Conversation, Document, DocumentChunk, User
from app.services import document_service

DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument."
    "wordprocessingml.document"
)


@pytest.fixture
def document_settings(monkeypatch):
    settings = SimpleNamespace(
        document_embedding_model="test-embedding-model",
        document_embedding_dimensions=384,
        document_chunk_size=80,
        document_chunk_overlap=15,
        document_retrieval_limit=5,
        document_max_context_characters=12000,
    )
    monkeypatch.setattr(document_service, "get_settings", lambda: settings)
    monkeypatch.setattr(
        document_service,
        "_get_embedding_model",
        lambda model_name: SimpleNamespace(token_count=_test_token_count),
    )
    return settings


def _test_token_count(text: str) -> int:
    import re

    return len(re.findall(r"\w+|[^\w\s]", text))


def test_chunk_token_counter_uses_configured_fastembed_model(
    document_settings,
    monkeypatch,
):
    observed_models = []

    class FakeTokenizer:
        def token_count(self, text):
            return 17

    monkeypatch.setattr(
        document_service,
        "_get_embedding_model",
        lambda model_name: observed_models.append(model_name) or FakeTokenizer(),
    )

    assert document_service._count_tokens("actual tokenizer input") == 17
    assert observed_models == [document_settings.document_embedding_model]


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(513, 50), (100, 201), (50, 50)],
)
def test_chunk_token_settings_validate_size_and_overlap(
    chunk_size,
    chunk_overlap,
):
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            database_url="postgresql://test:test@localhost/test",
            jwt_secret_key="test-only",
            document_chunk_size=chunk_size,
            document_chunk_overlap=chunk_overlap,
        )


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _upload(filename: str, content_type: str, data: bytes) -> UploadFile:
    return UploadFile(
        file=io.BytesIO(data),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


def _pdf_bytes(pages: list[str]) -> bytes:
    pdf = fitz.open()
    for text in pages:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


def _docx_bytes(paragraphs: list[str]) -> bytes:
    document = WordDocument()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_txt_extraction_chunks_with_overlap_and_line_locations(
    document_settings,
):
    text = "\n".join(f"line {index} contains source content" for index in range(40))
    extracted = document_service._extract_document(
        "notes.txt",
        "text/plain",
        text.encode(),
    )

    assert extracted.filename == "notes.txt"
    assert len(extracted.chunks) > 1
    assert extracted.chunks[0].source_location.startswith("lines ")
    assert extracted.chunks[0].content[-20:] in extracted.chunks[1].content


def test_pdf_extraction_preserves_page_numbers(document_settings):
    extracted = document_service._extract_document(
        "report.pdf",
        "application/pdf",
        _pdf_bytes(["Revenue was 10.", "Costs were 4."]),
    )

    assert extracted.page_count == 2
    assert len(extracted.chunks) == 1
    assert extracted.chunks[0].page_number == 1
    assert extracted.chunks[0].page_start == 1
    assert extracted.chunks[0].page_end == 2
    assert extracted.chunks[0].source_location == "pages 1-2"


def test_docx_extraction_preserves_paragraph_locations(document_settings):
    extracted = document_service._extract_document(
        "report.docx",
        DOCX_MIME,
        _docx_bytes(["First paragraph.", "Second paragraph."]),
    )

    assert extracted.page_count is None
    assert len(extracted.chunks) == 1
    assert extracted.chunks[0].source_location == "paragraphs 1-2"
    assert "First paragraph." in extracted.chunks[0].content
    assert "Second paragraph." in extracted.chunks[0].content


def test_txt_headings_and_long_paragraphs_keep_section_context(
    document_settings,
):
    document_settings.document_chunk_size = 24
    document_settings.document_chunk_overlap = 6
    text = (
        "# Research\n\n## Methods\n\n"
        + " ".join(
            f"Sentence {index} contains important measured evidence."
            for index in range(1, 18)
        )
    )

    extracted = document_service._extract_document(
        "research.txt",
        "text/plain",
        text.encode(),
    )

    assert len(extracted.chunks) > 2
    sentence_chunks = [
        chunk
        for chunk in extracted.chunks
        if "Sentence " in chunk.content
    ]
    assert sentence_chunks
    assert all(
        chunk.section_title == "Research > Methods"
        for chunk in sentence_chunks
    )
    combined_content = "\n".join(chunk.content for chunk in extracted.chunks)
    for index in range(1, 18):
        assert f"Sentence {index} contains important measured evidence." in combined_content
    assert all(_test_token_count(chunk.content) <= 24 for chunk in extracted.chunks)


def test_list_items_remain_structured(document_settings):
    document = WordDocument()
    document.add_paragraph("First item", style="List Bullet")
    document.add_paragraph("Second item", style="List Bullet")
    buffer = io.BytesIO()
    document.save(buffer)

    extracted = document_service._extract_document(
        "list.docx",
        DOCX_MIME,
        buffer.getvalue(),
    )

    assert len(extracted.chunks) == 1
    assert "- First item" in extracted.chunks[0].content
    assert "- Second item" in extracted.chunks[0].content


def test_docx_preserves_body_order_and_table_headers_with_rows(
    document_settings,
):
    document_settings.document_chunk_size = 40
    document = WordDocument()
    document.add_heading("Quarterly Results", level=1)
    document.add_paragraph("Revenue increased during the quarter.")
    document.add_paragraph("Table 1: Regional revenue", style="Caption")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Region"
    table.rows[0].cells[1].text = "Revenue"
    for region, revenue in (("North", "$12"), ("South", "$9")):
        row = table.add_row()
        row.cells[0].text = region
        row.cells[1].text = revenue
    buffer = io.BytesIO()
    document.save(buffer)

    extracted = document_service._extract_document(
        "results.docx",
        DOCX_MIME,
        buffer.getvalue(),
    )
    content = "\n".join(chunk.content for chunk in extracted.chunks)

    assert content.index("Quarterly Results") < content.index(
        "Revenue increased"
    ) < content.index("Table 1: Regional revenue")
    for row in ("North | $12", "South | $9"):
        assert any(
            f"Row: {row}" in chunk.content
            and "Columns: Region | Revenue" in chunk.content
            for chunk in extracted.chunks
        )
    assert all(
        chunk.section_title == "Quarterly Results"
        for chunk in extracted.chunks
    )


def test_pdf_chunks_continue_across_empty_page_boundaries(document_settings):
    extracted = document_service._extract_document(
        "multi-page.pdf",
        "application/pdf",
        _pdf_bytes(["First page text.", "", "Third page text."]),
    )

    assert extracted.page_count == 3
    assert len(extracted.chunks) == 1
    assert extracted.chunks[0].page_start == 1
    assert extracted.chunks[0].page_end == 3
    assert extracted.chunks[0].source_location == "pages 1-3"
    assert "First page text." in extracted.chunks[0].content
    assert "Third page text." in extracted.chunks[0].content


def test_sentence_overlap_does_not_split_sentences(document_settings):
    document_settings.document_chunk_size = 17
    document_settings.document_chunk_overlap = 9
    extracted = document_service._extract_document(
        "overlap.txt",
        "text/plain",
        (
            "Alpha sentence has five words. "
            "Bravo sentence has five words. "
            "Charlie sentence has five words. "
            "Delta sentence has five words."
        ).encode(),
    )

    assert len(extracted.chunks) > 1
    assert any(
        "Bravo sentence has five words." in left.content
        and "Bravo sentence has five words." in right.content
        for left, right in zip(extracted.chunks, extracted.chunks[1:])
    )
    assert all(_test_token_count(chunk.content) <= 17 for chunk in extracted.chunks)


def test_ingestion_persists_section_and_page_range_metadata(
    db_session,
    document_settings,
    monkeypatch,
):
    user = User(email="document-metadata@example.com")
    db_session.add(user)
    db_session.commit()
    conversation = Conversation(user_id=user.id, title="Document metadata")
    db_session.add(conversation)
    db_session.commit()
    monkeypatch.setattr(
        document_service,
        "_encode_texts",
        lambda texts: [[0.5] * 384 for _ in texts],
    )

    asyncio.run(
        document_service.ingest_documents(
            db_session,
            user.id,
            conversation.id,
            [
                _upload(
                    "quarterly.txt",
                    "text/plain",
                    b"# Quarterly\fRevenue was 12.",
                )
            ],
        )
    )

    chunk = db_session.query(DocumentChunk).one()
    assert chunk.chunk_index == 0
    assert chunk.section_title == "Quarterly"
    assert chunk.page_number == 1
    assert chunk.page_start == 1
    assert chunk.page_end == 2
    assert chunk.source_location == "pages 1-2"


def test_embedding_wrapper_checks_dimension_and_model_configuration(
    document_settings,
    monkeypatch,
):
    class FakeEmbeddingModel:
        def embed(self, texts):
            return [[0.25] * 384 for _ in texts]

    monkeypatch.setattr(
        document_service,
        "_get_embedding_model",
        lambda model_name: FakeEmbeddingModel(),
    )

    vectors = document_service._encode_texts(["an example passage"])

    assert len(vectors) == 1
    assert len(vectors[0]) == document_settings.document_embedding_dimensions
    assert vectors[0][0] == 0.25


@pytest.mark.parametrize(
    ("filename", "content_type", "content", "status"),
    [
        ("report.pdf", "text/plain", b"%PDF-1.7", 415),
        ("report.pdf", "application/pdf", b"not a PDF", 422),
        ("notes.txt", "text/plain", b"\x00binary", 422),
        ("report.docx", DOCX_MIME, b"not a zip archive", 422),
        ("program.exe", "application/octet-stream", b"x", 415),
    ],
)
def test_document_extraction_rejects_mime_and_content_mismatches(
    filename,
    content_type,
    content,
    status,
    document_settings,
):
    with pytest.raises(HTTPException) as error:
        document_service._extract_document(filename, content_type, content)

    assert error.value.status_code == status


def test_scanned_pdf_reports_ocr_limitation(document_settings):
    with pytest.raises(HTTPException, match="OCR") as error:
        document_service._extract_document(
            "scan.pdf",
            "application/pdf",
            _pdf_bytes([""]),
        )

    assert error.value.status_code == 422


def test_document_upload_rejects_oversized_file():
    upload = _upload(
        "large.txt",
        "text/plain",
        b"x" * (document_service.MAX_DOCUMENT_SIZE_BYTES + 1),
    )

    with pytest.raises(HTTPException) as error:
        asyncio.run(document_service._read_and_extract_uploads([upload]))

    assert error.value.status_code == 413


def test_ingestion_deduplicates_and_retrieval_is_owner_scoped(
    db_session,
    document_settings,
    monkeypatch,
):
    user = User(email="document-owner@example.com")
    other_user = User(email="other-owner@example.com")
    db_session.add_all([user, other_user])
    db_session.commit()
    conversation = Conversation(user_id=user.id, title="Docs")
    other_conversation = Conversation(user_id=other_user.id, title="Other")
    db_session.add_all([conversation, other_conversation])
    db_session.commit()

    def fake_encode(texts):
        return [
            [1.0, *([0.0] * 383)]
            if "revenue" in text.lower()
            else [0.0, 1.0, *([0.0] * 382)]
            for text in texts
        ]

    monkeypatch.setattr(document_service, "_encode_texts", fake_encode)
    first_upload = _upload(
        "financials.txt",
        "text/plain",
        b"# Revenue\n\nThe annual revenue was 42 million dollars.",
    )
    attached = asyncio.run(
        document_service.ingest_documents(
            db_session,
            user.id,
            conversation.id,
            [first_upload],
        )
    )
    duplicate = asyncio.run(
        document_service.ingest_documents(
            db_session,
            user.id,
            conversation.id,
            [
                _upload(
                    "renamed.txt",
                    "text/plain",
                    b"# Revenue\n\nThe annual revenue was 42 million dollars.",
                )
            ],
        )
    )

    assert len(attached) == 1
    assert attached[0]["status"] == "ready"
    assert duplicate[0]["document_id"] == attached[0]["document_id"]
    assert db_session.query(Document).count() == 1
    assert db_session.query(DocumentChunk).count() == 1
    persisted_chunk = db_session.query(DocumentChunk).one()
    assert persisted_chunk.section_title == "Revenue"
    assert persisted_chunk.page_start is None
    assert persisted_chunk.page_end is None

    monkeypatch.setattr(
        document_service,
        "_encode_texts",
        lambda texts: [[1.0, *([0.0] * 383)] for _ in texts],
    )
    context = document_service.retrieve_document_context(
        db_session,
        user.id,
        conversation.id,
        "What was the annual revenue?",
    )
    assert "financials.txt" in context
    assert "document-1" in context
    assert "lines 1-3" in context

    other_owner_context = document_service.retrieve_document_context(
        db_session,
        other_user.id,
        other_conversation.id,
        "What was the annual revenue?",
    )
    assert other_owner_context == ""


def test_document_question_with_no_matching_chunk_is_honest(
    db_session,
    document_settings,
    monkeypatch,
):
    user = User(email="no-match@example.com")
    db_session.add(user)
    db_session.commit()
    conversation = Conversation(user_id=user.id, title="Docs")
    db_session.add(conversation)
    db_session.commit()
    monkeypatch.setattr(
        document_service,
        "_encode_texts",
        lambda texts: [[0.0, 1.0, *([0.0] * 382)] for _ in texts],
    )
    document = Document(
        user_id=user.id,
        conversation_id=conversation.id,
        filename="notes.txt",
        content_type="text/plain",
        file_size=20,
        sha256="a" * 64,
        status="ready",
        metadata_json={},
    )
    db_session.add(document)
    db_session.flush()
    db_session.add(
        DocumentChunk(
            document_id=document.id,
            chunk_index=0,
            content="The document discusses gardening.",
            page_number=None,
            source_location="lines 1-1",
            embedding=[1.0, *([0.0] * 383)],
        )
    )
    db_session.commit()

    context = document_service.retrieve_document_context(
        db_session,
        user.id,
        conversation.id,
        "What does this document say about space travel?",
    )

    assert "no relevant text" in context
    assert "Do not invent a document citation." in context


def test_multiple_documents_are_ingested_in_one_conversation(
    db_session,
    document_settings,
    monkeypatch,
):
    user = User(email="multiple-docs@example.com")
    db_session.add(user)
    db_session.commit()
    conversation = Conversation(user_id=user.id, title="Multiple docs")
    db_session.add(conversation)
    db_session.commit()
    monkeypatch.setattr(
        document_service,
        "_encode_texts",
        lambda texts: [[0.5] * 384 for _ in texts],
    )

    attachments = asyncio.run(
        document_service.ingest_documents(
            db_session,
            user.id,
            conversation.id,
            [
                _upload("one.txt", "text/plain", b"First source."),
                _upload("two.txt", "text/plain", b"Second source."),
            ],
        )
    )

    assert [attachment["filename"] for attachment in attachments] == [
        "one.txt",
        "two.txt",
    ]
    assert [attachment["status"] for attachment in attachments] == [
        "ready",
        "ready",
    ]
    assert db_session.query(Document).count() == 2
    assert db_session.query(DocumentChunk).count() == 2
