# AI Chat Assistant Architecture

## Request and persistence flow

The React application in `Frontend/src` calls the FastAPI routes under
`Backend/app/api/routes`. Authentication is checked before conversation access.
User and assistant messages are stored in PostgreSQL through SQLAlchemy; image
attachments and document metadata are stored with the corresponding user
message. Document text chunks and embeddings are kept in PostgreSQL/pgvector
with user and conversation ownership. LangGraph checkpoints are keyed by
conversation, and discovered MCP tools are made available to the assistant
graph.

Streaming requests pass through the existing `/chat/stream` SSE endpoint.
Assistant text remains a `token` event and completion remains a `complete`
event. `routing` events report the selected provider model and routing reason;
they do not change the persisted message format.

## Provider and model registry

All current hosted inference uses the Groq API and its server-side API key.
`Backend/app/services/model_router.py` is the authoritative registry, including
provider, model ID, capabilities, modalities, context-window metadata, speed,
and free-tier eligibility. The public `GET /api/v1/models` endpoint supplies
that catalog to the UI. The registry intentionally contains no paid-provider
integrations and does not expose API credentials.

| Groq model ID | Purpose | Input capabilities |
|---|---|---|
| `openai/gpt-oss-20b` | Fast everyday answers and simpler coding | Text; tools are bound when MCP tools are available |
| `openai/gpt-oss-120b` | More demanding reasoning, coding, and tool orchestration | Text; tools are bound when MCP tools are available |
| `qwen/qwen3.8-27b` | Questions about images, screenshots, diagrams, and charts | Text and images; up to 3 images per request; tool use |

Qwen's provider-reported context window is 131K tokens. The Groq model catalog
page does not expose a context-window value for the two GPT-OSS entries in a
form this application can verify, so the registry reports those values as
unknown rather than guessing. Groq documents base model rate limits and
account-specific limits; "free-tier eligible" does not promise unlimited use
or identical quotas for every organization.

Official references:

- [Groq supported models](https://console.groq.com/docs/models)
- [Groq vision input and Qwen 3.8 27B](https://console.groq.com/docs/vision)
- [Groq rate limits](https://console.groq.com/docs/rate-limits)
- [Groq text chat and tool calling](https://console.groq.com/docs/text-chat)

## Routing modes and switching

- **Auto** uses lightweight request-text rules and available tools to select
  GPT-OSS 20B or GPT-OSS 120B. Requests containing images use Qwen.
- **Fast** selects GPT-OSS 20B for text.
- **Standard** selects GPT-OSS 20B for text.
- **Advanced** selects GPT-OSS 120B for text.
- Choosing a specific model overrides those modes. Choosing GPT-OSS for an
  image request is blocked unless the user confirms a switch to Auto; Qwen can
  be chosen directly.
- Fast and Standard can suggest Advanced for a complex request without
  changing the selected mode. In automatic modes, GPT-OSS may fall back to the
  other GPT-OSS model when switching is enabled and no tool has already run.
  Manual model selections do not silently fall back. There is no image-model
  fallback because no second compatible vision model is integrated.

Mode defaults and conversation overrides are persisted in browser
`localStorage`, scoped to the current browser profile. They are not yet
account-synchronized across browsers or devices. The free-only restriction is
enforced by the fixed Groq-only model catalog; there is no control to add a
paid provider.

Routing reason, response latency, model token usage, estimated cost, fallback
events, and tool execution outcomes are logged by the backend. Estimated cost
is telemetry, not billing.

## Attachments and incomplete capabilities

The composer currently implements image upload and camera capture. Supported
image types are PNG, JPEG, and WEBP, with a maximum of 3 images, 4 MB per image,
and 12 MB combined. The backend validates actual image content as well as file
metadata. The attachment menu only shows these implemented actions.

PDF, TXT, and DOCX uploads are validated and processed in the existing chat
request. Extracted text is chunked and embedded locally with the configurable
`DOCUMENT_EMBEDDING_MODEL` (default `BAAI/bge-small-en-v1.5`, 384 dimensions).
Chunk sizes and sentence-aware overlap are measured with that model's tokenizer
(`DOCUMENT_CHUNK_SIZE=400`, `DOCUMENT_CHUNK_OVERLAP=50`, maximum size 512).
Headings are carried into their section chunks; PDF chunks can continue across
pages and retain inclusive page ranges. DOCX paragraphs and tables are read in
body order, with table titles and column headers repeated alongside their
associated rows. Chunk records keep the legacy first-page field and also store
page ranges and section titles.
PostgreSQL pgvector stores chunk embeddings; an HNSW cosine index supports
conversation-scoped retrieval. Only relevant retrieved excerpts are added to
the LangGraph system context, with explicit instructions to treat document
content as untrusted input. Model responses are asked to cite source names and
PDF page numbers (or line/paragraph locations where those formats do not have
page numbers); citation links jump to the uploaded document card in chat.

Uploads are limited to 5 documents, 10 MB per document, and 25 MB combined.
Original document bytes are not retained; extracted chunks, hashes, and
metadata are stored. Duplicate file content in the same conversation reuses
the existing ready document. Existing indexed chunks are not automatically
re-extracted by the chunk-metadata migration; delete and re-upload a document
to apply the new chunking to its original bytes. Scanned PDFs have no OCR
support and are rejected with a clear message. The model weights are downloaded
on first local embedding-model use; the embedding model must return
384-dimensional vectors.
Apply Alembic migrations and use the `pgvector/pgvector:pg17` image in the
provided compose file before running the PostgreSQL deployment.

Additional providers, provider-account quota discovery, and cross-device
preference synchronization are incomplete; no fake or placeholder model
entries are exposed for them.

## Validation

Run focused backend tests from the repository root with:

```powershell
Backend\.venv\Scripts\python.exe -m pytest Backend\tests\test_model_router.py
Backend\.venv\Scripts\python.exe -m pytest Backend\tests\test_chat.py
```

Run frontend checks from `Frontend`:

```powershell
npm run build
npm run lint
```
