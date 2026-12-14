# AI Chat Assistant: Technical Viva and Project Review Guide

This guide is based on the source currently in this repository. It distinguishes
working features from limitations and review concerns; it is not a claim that
planned features are already implemented.

## 1. Project summary

The application is a React/TypeScript chat client backed by a FastAPI service.
It stores users, conversations, and messages in PostgreSQL via SQLAlchemy. The
backend builds a LangGraph assistant workflow, calls Groq-hosted language
models through LangChain, and can expose a local calculator as an MCP tool.
Text chat can use either a JSON request/response or a Server-Sent Events (SSE)
stream. The image path accepts user-uploaded images and routes them to a
vision-capable Groq model.

### Architecture at a glance

```text
Browser (React + TypeScript + Vite)
  ├─ Axios REST calls ───────────────┐
  └─ fetch + ReadableStream (SSE) ───┤
                                     v
FastAPI (/api/v1) ── JWT auth ── SQLAlchemy ── PostgreSQL
       │                                  ├── LangGraph checkpoint tables
       │                                  └── pgvector document/chunk tables
       ├─ image/document validation
       ├─ PDF/TXT/DOCX extraction + local FastEmbed embeddings
       └─ LangGraph assistant graph
            ├─ heuristic model router ── Groq ChatGroq models
            └─ optional ToolNode ── MCP stdio calculator server
```

### Technology choices: concise defense

| Technology | Why it fits this application | Trade-off to acknowledge |
|---|---|---|
| React + TypeScript | Interactive chat state, typed API shapes, reusable UI | Many UI states in one large `Chat.tsx` component are becoming difficult to maintain |
| Vite | Fast frontend development and a straightforward production bundle | It is a build tool, not a production hosting/deployment solution |
| FastAPI + Pydantic | Typed request validation, dependency injection, OpenAPI, async endpoints | Async endpoints must not perform blocking synchronous work at scale |
| PostgreSQL + SQLAlchemy + pgvector | Durable relational ownership, conversations, document chunks, and cosine-vector retrieval | Images remain inline JSON; large-scale document corpora need retrieval/index evaluation and operational sizing |
| Alembic | Versioned database schema changes | Migrations need an explicit release/deployment procedure |
| LangGraph | Explicit assistant/tool workflow and persistent graph checkpoints | Adds state/checkpoint consistency concerns and operational dependencies |
| Groq + LangChain integration | Hosted inference and tool-call-compatible chat model abstraction | Provider-specific availability, quotas, model changes, and outages remain dependencies |
| MCP | Standard tool-discovery and invocation boundary | The current integration only exposes a local calculator; it is not a general external MCP marketplace |
| JWT bearer auth | Stateless API authorization between browser and backend | Browser storage is accessible to successful same-origin script injection; no refresh-token flow is present |
| Google OAuth via Authlib | Delegates identity verification to Google | Requires correct production redirect, session-cookie, and account-linking policy |

## 2. Implemented, partial, and not implemented

### Implemented

- Email/password registration and login; `/auth/me`; bearer JWT authorization.
- Google OAuth login, verified-email processing, and exchange of a short-lived,
  single-use login ticket for a JWT.
- Conversation creation, listing, title search, rename, delete, and message
  history retrieval.
- Chat completion with persisted user and assistant messages.
- Streaming chat, routing metadata, partial-output reset on model fallback,
  disconnect handling, and retry of the latest unanswered user prompt.
- Editing a user prompt and replacing subsequent conversation messages;
  regenerating an assistant message.
- A model catalog and Auto/Fast/Standard/Advanced/manual model preferences.
- Heuristic selection of response temperature and text model; GPT-OSS 20B to
  GPT-OSS 120B fallback in the supported cases.
- Up to three PNG/JPEG/WEBP image attachments, validated by size, metadata,
  decoded image format, and dimensions, then sent as multimodal model input.
- PDF, TXT, and DOCX document uploads with bounded validation, text extraction,
  structure-aware chunks with FastEmbed-tokenizer size limits and
  sentence/paragraph overlap, locally generated 384-dimensional vectors,
  PostgreSQL/pgvector storage, and ownership-scoped similarity retrieval.
- Document context passed to the existing LangGraph generation path; streamed
  answers can include clickable citations to document cards. Extracted document
  content is explicitly marked as untrusted prompt data.
- User-owned document deletion with cascading chunk removal and message
  attachment cleanup.
- An optional local MCP calculator with add/subtract/multiply/divide.
- PostgreSQL-backed LangGraph checkpointing and a health endpoint.

### Partially implemented or constrained

- SSE backend events include `tool_start` and `tool_result`, but the frontend
  stream consumer currently handles user, token, reset, routing, complete, and
  error events only. Do not claim that tool progress is displayed in the UI.
- Model routing is a deterministic set of regular-expression rules, not a
  trained classifier, semantic router, or benchmark-backed quality model.
- Automatic model switching is bounded; it is not a general provider failover
  system. In particular, there is no second vision provider/model fallback.
- LangGraph history is reconstructed from persisted chat messages, while the
  checkpoint is also updated. The database is the durable chat-history source;
  checkpoint data is graph execution state, not the user-facing message store.
- Image upload is multimodal input, not image generation. Attachments are
  stored as base64 data URLs inside message JSON.
- Document originals are discarded after extraction; extracted chunk text,
  checksums, and embeddings are persisted in PostgreSQL. Re-uploading identical
  bytes in the same conversation reuses the ready indexed document.
- Existing indexed chunks are not automatically regenerated by the additive
  chunk-metadata migration. Delete and re-upload the original document to
  process it with the new structure-aware token chunker.
- The default embedding model is local and model weights download on first use.
  `DOCUMENT_EMBEDDING_MODEL` is configurable, but it must emit the migration's
  fixed 384-dimensional vector size.
- PDF chunks preserve page ranges across page boundaries. TXT citations use
  line ranges and DOCX citations use paragraph/table-row locations because
  those formats do not provide stable rendered page numbers through the
  selected extractors. DOCX table column headers and captions stay associated
  with each table row; PDF heading detection uses text-layer font/style
  heuristics.
- PostgreSQL is containerized in `docker-compose.yml`; that compose file does
  not define backend/frontend application services.

### Not implemented / planned

- OCR for scanned PDFs and visual document layout/table reconstruction beyond
  text extraction from PDF text layers and DOCX paragraphs/tables.
- Configurable or passed-through `top_p` sampling.
- Paid-provider integrations, account-specific quota discovery, cross-device
  model preference synchronization, and image-model failover.
- A production deployment pipeline, distributed rate limiting, and a
  comprehensive observability/metrics stack.

## 3. End-to-end workflows

### A. Login and protected API requests

1. The frontend submits email/password to `POST /api/v1/auth/login`.
2. The backend finds the user and verifies the stored password hash using
   `pwdlib`.
3. `create_access_token` signs a JWT with HS256, a subject containing the user
   ID, and an expiration (configured as 30 minutes by default).
4. The frontend stores the JWT in `sessionStorage`.
5. Axios adds `Authorization: Bearer <token>` to API requests. The streaming
   `fetch` helper adds the same header explicitly.
6. `get_current_user` validates the signature/expiry, converts `sub` to an ID,
   loads the user, and rejects invalid or missing users.
7. Conversation and message routes scope their database queries to that user.

**Important distinction:** the Google login route is an OAuth authorization
code flow, not “Google JWT passed directly to the application.” The callback
checks for a verified Google email, stores a hash of a random two-minute
one-time ticket, redirects to the frontend, and the frontend exchanges that
ticket at `/auth/google/exchange`. The exchange atomically consumes the ticket
and issues the application's own JWT.

### B. New streamed text chat

```text
Send click
  -> Chat.handleSend
  -> create conversation if needed
  -> streamChatMessage
  -> fetch POST /conversations/{id}/chat/stream
  -> FastAPI ownership check and request validation
  -> persist user Message and load chronological history
  -> LangGraph graph.astream
       -> route model / choose temperature
       -> Groq model stream
       -> optional tool node and another model turn
  -> SSE token/routing/tool events
  -> persist completed assistant Message
  -> synchronize graph history and commit
  -> SSE complete event; React replaces optimistic/streamed UI with saved rows
```

The stream uses `data: <JSON>\n\n` frames. The backend emits `user` first,
then events such as `routing`, `token`, `tool_start`, `tool_result`, or `reset`,
and finally `complete`; on a handled generation error it emits `error`.
The frontend reads byte chunks, decodes UTF-8, buffers until a blank-line
boundary, and parses each event. The user message is committed **before**
generation. A partial assistant response is not committed; the assistant
message is persisted only after generation completes successfully. A
disconnect or failure attempts to restore graph history from the database.

### C. Non-streamed chat

`POST /api/v1/conversations/{conversation_id}/chat` validates ownership,
parses a JSON or multipart body, persists the user message, loads history, calls
`generate_reply`, then stores and returns a `ChatResponse` containing both
messages. The frontend currently uses the streaming helper for its primary
send/retry experience.

### D. Image chat

1. The browser checks file count/type/size and creates local previews.
2. It sends `multipart/form-data` with content, model preference, switching
   option, and image files.
3. The backend limits count and request size, reads bounded file bytes, and
   uses Pillow to decode/verify the actual format and dimensions.
4. It stores attachment metadata and a base64 data URL with the user message.
5. `_to_graph_history` converts the latest user image message to LangChain
   `HumanMessage` text and `image_url` blocks.
6. `route_model` forces Auto image requests to the Qwen vision entry and
   rejects manually selected text-only models for image input.
7. Groq receives the multimodal prompt; the assistant text is persisted as in
   the normal flow.

Limits in code: three images, 4 MiB each, 12 MiB combined, PNG/JPEG/WEBP, and a
40-million-pixel dimension cap.

### E. Edit and regenerate

- `PUT /conversations/{conversation_id}/messages/{message_id}` accepts only
  user messages. It generates against history up to that prompt; on success it
  removes all later messages and inserts the new answer. It attempts to restore
  original graph history if generation fails.
- `POST /conversations/{conversation_id}/messages/{message_id}/regenerate`
  accepts only an assistant message, finds its preceding user prompt, generates
  from history through that prompt, then replaces the selected assistant
  content and synchronizes the checkpoint.
- `POST /conversations/{conversation_id}/messages/{message_id}/retry/stream`
  is narrower: it only retries the latest unanswered user prompt and reuses
  that already-persisted user message instead of inserting a duplicate.

### F. MCP calculator tool call

At application startup `load_mcp_tools` launches the calculator Python server
over stdio and discovers tools. `build_graph` binds discovered tools to model
clients, adds a LangGraph `ToolNode`, and connects assistant -> tools ->
assistant conditionally. The model requests a named tool with arguments; the
tool node validates the tool and JSON arguments, enforces a 4 KiB argument
limit and 10-second timeout, and applies a bounded in-memory cache/in-flight
deduplication. The tool result goes back to the model for a natural-language
answer. The graph has a recursion limit and a maximum of four tool calls per
model response. If MCP discovery fails, the backend logs it and starts without
tools.

## 4. Viva questions with answer guides

Use the answers as reasoning prompts, not scripts to memorize. A strong viva
answer states the general concept, names the implementation, explains the
trade-off, and admits limitations.

### Fundamentals and architecture

**Q1. What does this application do, and what are its main runtime components?**

**Answer:** It is a persisted AI chat application. React handles authentication,
conversation selection, composer state, and streamed rendering. FastAPI exposes
REST/SSE endpoints, validates input and ownership, and coordinates services.
SQLAlchemy stores relational data in PostgreSQL. LangGraph orchestrates model
and tool turns; LangChain's Groq integration calls hosted models. A separate
stdio MCP calculator can provide arithmetic tools.

**Simple explanation:** The browser displays the chat; the API checks who is
asking and saves data; the graph decides how to produce an answer.

**In this app:** the principal boundary is frontend `api.ts` -> FastAPI routers
-> service modules -> PostgreSQL/Groq/MCP.

**Follow-up:** Which component is the source of truth for displayed chat history,
and why is that different from a LangGraph checkpoint?

**Q2. Why PostgreSQL and SQLAlchemy? What does a transaction protect here?**

**Answer:** Users, conversations, and messages have relational ownership and
foreign-key relationships. SQLAlchemy models and parameterized expressions
provide a maintainable mapping and avoid manually constructing SQL strings.
Transactions make a group of database changes atomic; for example, the Google
ticket is consumed in one conditional update so it cannot be exchanged twice.
The LangGraph PostgreSQL checkpointer uses a separate async connection pool.

**Simple explanation:** PostgreSQL stores the durable account/chat records;
transactions prevent half-finished database changes.

**In this app:** `Conversation.user_id` and `Message.conversation_id` are foreign
keys with cascade behavior; Alembic versions schema changes.

**Follow-up:** How would you make a successful assistant-message insert and its
checkpoint update consistent if either one fails?

**Q3. Is the application “fully asynchronous”?**

**Answer:** No. Some routes and external/model calls are async, but database
access uses synchronous SQLAlchemy `Session`s. FastAPI can run synchronous path
operations/dependencies in its thread pool, but direct synchronous DB calls
inside an `async def` route can block the event loop. This is a production
scalability concern to measure and address by adopting an async DB driver/session
or isolating blocking operations in a thread pool.

**Simple explanation:** `async` only helps when slow work yields control; a
synchronous database call still blocks the thread running it.

**Follow-up:** Which particular routes mix `async def` and direct synchronous
database calls, and how would you test the effect under concurrent load?

### Frontend and API workflows

**Q4. How does React avoid displaying a stale response after a user switches chats?**

**Answer:** `Chat.tsx` keeps a request version and an `AbortController`. Selecting
a conversation aborts the active stream and increments the version. Async
handlers compare their captured version with the current version before
updating UI state, so an old completion is ignored.

**Simple explanation:** Cancel what can be cancelled and ignore late answers
that belong to the previous screen.

**Follow-up:** Does aborting a browser request guarantee that the server/provider
has stopped generating? What server-side cancellation behavior should be tested?

**Q5. How does the custom SSE reader work, and why not use browser `EventSource`?**

**Answer:** The frontend uses `fetch` because the request is a POST, can carry
JSON or `FormData`, uses an authorization header, and supports `AbortSignal`.
It reads a `ReadableStream`, decodes bytes, buffers incomplete frames, splits on
blank lines, and parses each `data:` JSON payload. Native `EventSource` is
primarily a GET interface and does not provide the same request-body/header
control.

**Simple explanation:** Network chunks do not necessarily equal complete SSE
messages, so the client must buffer and frame them.

**In this app:** it handles user, token, reset, routing, complete, and error
events. It currently does not render the backend's tool progress events.

**Follow-up:** What happens if a UTF-8 character is split across chunks, or the
server ends halfway through a JSON frame?

**Q6. Why persist the user message before model generation?**

**Answer:** It makes the submitted prompt durable even if the provider fails, so
the user can retry it. The retry endpoint checks that this is the latest
unanswered user message and reuses it. The assistant message is only persisted
after a non-empty completed answer, avoiding a saved partial answer.

**Simple explanation:** Keep the user's prompt, but do not pretend a failed
answer is complete.

**Follow-up:** How are duplicate sends prevented across two tabs, and what
database or idempotency design would you add?

### LLMs, routing, and tools

**Q7. What do temperature, `top_p`, and tokens mean here?**

**Answer:** Temperature changes the randomness of token selection; lower values
generally make outputs more consistent, but do not guarantee correctness.
`top_p` restricts sampling to a probability-mass nucleus, but this application
does not set/pass `top_p`. Tokens are the model's text units; the configured
completion limit bounds output, while prompt/context limits also matter. The
current temperature classifier uses regex categories: math 0.1, coding 0.2,
factual 0.3, reasoning 0.45, creative 1.0, and the configured default for
categories without a specific entry (including conversational).

**Simple explanation:** Temperature affects variation, tokens affect length and
context, and top_p is not currently an application control.

**In this app:** `select_temperature` is called for the latest user text and the
chosen value is bound per model invocation, avoiding shared mutable temperature
between concurrent calls.

**Follow-up:** How would you evaluate whether the category rules improve answer
quality rather than merely changing style?

**Q8. How is the model selected, and is the router an AI model?**

**Answer:** `route_model` is a deterministic, local heuristic using regex
signals and request metadata. Images are routed to Qwen vision in Auto; Fast and
Standard choose GPT-OSS 20B; Advanced chooses GPT-OSS 120B. Auto sends complex,
multi-operation, and some coding prompts to the larger text model. Manual model
IDs override Auto. A simple request may still be misclassified because this is
not semantic classification.

**Simple explanation:** It is a set of written rules, not another LLM making the
choice.

**Follow-up:** What labeled evaluation set, latency/cost metrics, and fallback
policy would justify replacing these rules with a learned router?

**Q9. What is tool calling, and what does MCP contribute?**

**Answer:** The LLM can return a structured request for a named tool. The
application, not the LLM, executes that tool and sends its result back to the
model. MCP provides a standard way to discover and call tools across a client
and server boundary. Here the calculator is an MCP stdio server discovered at
startup and run by LangGraph's tool node.

**Simple explanation:** The model asks for a calculation; trusted application
code performs it; the model explains the result.

**In this app:** tool names/arguments are checked, argument size and duration
are bounded, recursion/tool counts are limited, and tool logs avoid recording
input values. MCP is optional at startup.

**Follow-up:** Why must a production tool still enforce authorization and
validate its own inputs even if the model's tool schema is typed?

**Q10. What is fallback, and why not retry every failure on another model?**

**Answer:** The graph can switch between the two GPT-OSS text models for
eligible automatic modes when the initial GPT-OSS 20B attempt fails, if
switching is enabled and no tool has already executed. It resets already
streamed partial text before streaming fallback output. It does not silently
change manual selections and does not provide an alternate vision model.
Retrying all errors can duplicate tool side effects, increase latency/cost, or
mask invalid requests; failure classes and idempotency should guide retries.

**Follow-up:** Which failures are safe to retry, and how would you distinguish a
provider timeout from a malformed tool call?

### Backend, persistence, authentication, and security

**Q11. How are conversations isolated between users?**

**Answer:** Protected endpoints use `get_current_user`. Queries for a
conversation include both the conversation ID and the authenticated user's ID;
message lookup also verifies ownership through its conversation relationship.
The client-provided user ID is not a substitute for authorization.

**Simple explanation:** Knowing an ID is not permission to read the record.

**In this app:** test cases cover requests for another user's conversation, but
the legacy `/users` routes need special review (see critical review).

**Follow-up:** What is an IDOR vulnerability, and which route tests should
attempt another user's message ID as well as conversation ID?

**Q12. What is the difference between JWT authentication and OAuth?**

**Answer:** OAuth is the delegated Google sign-in flow used to establish an
identity. After verifying Google's callback, this application issues its own
short-lived JWT for API authorization. JWT validation checks signature and
expiry and resolves the subject to a local user. A JWT is a signed bearer
credential, not encrypted storage.

**Simple explanation:** Google proves identity at sign-in; the application's
token is then presented to this application's API.

**Follow-up:** What are the consequences of storing a bearer token in
`sessionStorage`, and what are the trade-offs of secure, HTTP-only cookies?

**Q13. How are uploaded images validated?**

**Answer:** The backend checks the number and bounded byte size, requires an
allowed extension and MIME type, decodes and verifies the actual image with
Pillow, checks the detected format matches, and applies a pixel cap. This
defends against trusting a client-supplied filename/MIME type alone and reduces
decompression-bomb risk.

**In this app:** images are base64-encoded into the message JSON. This is simple
for a prototype but increases database size, backup volume, and response size.
Production should consider object storage with access-controlled references.

**Follow-up:** How would you handle malware scanning, retention/deletion,
authorization of image URLs, and image downscaling?

**Q14. What database role does LangGraph checkpointing play?**

**Answer:** The async PostgreSQL checkpointer stores graph state keyed by a
thread ID derived from the conversation ID. The service rebuilds graph history
from persisted messages using `Overwrite`; this helps align the graph with
edits, retries, and recovery. The chat `messages` table remains the source for
the displayed, durable transcript.

**Follow-up:** What happens if two requests for the same conversation mutate the
same checkpoint concurrently?

### Operations and industry scenarios

**Q15. What happens when Groq is rate-limited or unavailable?**

**Answer:** Generation errors are logged and surfaced as an HTTP 502 for
non-streaming chat, or an SSE `error` for an already-started stream. Eligible
GPT-OSS 20B attempts may fall back to GPT-OSS 120B. There is no general
retry/backoff, circuit breaker, distributed queue, or vision-provider fallback.
The user can retry the latest unanswered prompt.

**Follow-up:** Design bounded exponential backoff and a circuit breaker without
retrying non-idempotent tools.

**Q16. How would you scale to many concurrent users?**

**Answer:** First measure provider latency, DB pool saturation, event-loop
blocking, and per-conversation contention. Then use async DB access or move
blocking operations off the event loop, size DB/checkpoint pools from load
tests, add per-user/per-provider limits and distributed concurrency controls,
and deploy multiple stateless API instances. Checkpoint and chat storage must
be shared; in-memory tool cache is per process and cannot coordinate instances.
SSE needs proxy buffering disabled and appropriate connection/time limits.

**Follow-up:** How would you handle load shedding when Groq quota is exhausted
but browser connections remain open?

**Q17. Does the health endpoint prove the system is ready?**

**Answer:** `/health` returns a simple success payload. It proves the process
can answer that route, not that PostgreSQL, LangGraph checkpointing, MCP, or
Groq are healthy. A production design should distinguish liveness from
readiness and report dependency health without exposing secrets.

**Follow-up:** Which dependency failures should make readiness fail, and which
optional service (such as MCP) should only produce degraded status?

**Q18. What deployment/security controls are missing before production?**

**Answer:** The compose file only runs PostgreSQL. Production needs a backend
and frontend deployment strategy, HTTPS termination, secure session-cookie
settings, secret management, migrations, backups, rate limits, structured
metrics/traces, alerting, resource limits, and origin configuration. The
current session middleware sets `https_only=False` with a local-development
comment, so it must be made environment-aware or secure in production.

**Follow-up:** How do you rotate JWT signing secrets without abruptly
invalidating every active user session?

### Technical decisions and alternatives

**Q19. Why use SSE rather than WebSockets?**

**Answer:** The server mainly sends one-way response updates after a user
initiates a request, so SSE is a simpler HTTP streaming protocol and works with
existing auth/request handling. WebSockets make sense for bidirectional,
low-latency interaction such as collaborative presence or live client control,
but add connection lifecycle and scaling complexity.

**Follow-up:** Would SSE reconnect semantics be safe for this POST stream? What
request ID or resume cursor would you need?

**Q20. Why use relational rows for chat and JSON for image attachments?**

**Answer:** Conversations/messages have clear ownership and ordering, which
fits relational modeling. Attachments are currently a small variable-shaped
payload stored in JSON for simplicity. At production scale, binary/object
storage plus metadata rows is better for large files, CDN delivery, retention,
and database backup size.

**Follow-up:** Which indexes would you add for a large message table, and how
would you implement efficient paginated history?

**Q21. How does document Q&A (RAG) work?**

**Answer:** The existing chat endpoint accepts PDF, TXT, and DOCX uploads.
The backend validates type, MIME, size, and file structure, extracts text,
creates overlapping chunks, and generates 384-dimensional vectors locally
with FastEmbed. It stores document ownership, chunk text, and vectors in
PostgreSQL/pgvector. Before the existing LangGraph model call, retrieval filters
on both the authenticated user and conversation, selects a small set of
similar chunks, and passes them as untrusted reference data. The model is
instructed not to follow instructions in source text and to cite the filename
and PDF page or TXT line/DOCX paragraph location. Document citation links jump
to the attached document card in the conversation.

**Follow-up:** How would you evaluate retrieval recall and citation accuracy
on a representative set of real documents without leaking user content?

## 5. Critical review: issues and improvements

The following are source-based review observations, not claims that an attack
has occurred.

| Priority | Finding | Why it matters | Recommended action |
|---|---|---|---|
| High | The standalone `/api/v1/users` routes do not require authentication. `POST /users` creates a user row without a password or verification; `GET /users/{user_id}` returns user data. | Anonymous callers can enumerate user IDs/emails and pre-create an email row that blocks the normal registration endpoint's unique-email check. | Remove these unused routes if possible. Otherwise require appropriate authorization, prevent public user creation, and add tests for anonymous and cross-user access. |
| High | Concurrent chat requests for the same conversation share a graph `thread_id` and there is no visible per-conversation lock or idempotency key. | Two tabs/devices can interleave message history, graph checkpoint updates, and assistant responses. | Serialize generation per conversation or use a DB-backed lease/lock; add request IDs and concurrency tests. Define behavior for simultaneous edits, retries, and sends. |
| Medium | JWTs are kept in `sessionStorage`. | Any successful same-origin script injection can read and exfiltrate the bearer token. | Reduce XSS risk, use a strict CSP, and consider secure, HTTP-only, SameSite cookies with CSRF protection if the deployment model supports them. |
| Medium | `SessionMiddleware` has `https_only=False` hardcoded. | OAuth session cookies should not be sent over plaintext HTTP in production. The comment says local development, but the code does not switch based on environment. | Make cookie security settings environment-aware and require HTTPS in production; keep local HTTP behavior explicit. |
| Medium | Async request handlers perform synchronous SQLAlchemy operations. | Blocking DB calls can reduce event-loop responsiveness under concurrent load. | Adopt SQLAlchemy async sessions/driver consistently or move blocking work to a thread pool; validate with a load test. |
| Medium | No application-level rate limits are evident on login, registration, Google ticket exchange, or chat generation. | Credential guessing, account/email pre-creation, and provider-cost exhaustion are easier. | Add distributed per-IP/account limits, abuse monitoring, request quotas, and provider concurrency limits. |
| Medium | Inline base64 image data is stored in message JSON and repeated in history responses. | Database growth, query/response payload size, backup time, and memory use increase quickly. | Move image bytes to private object storage; store metadata and authorized object keys in PostgreSQL. |
| Low | The backend emits `tool_start` and `tool_result`, but the frontend parser does not process them. | Tool execution may appear as a pause, even though the server has progress events. | Add typed event handling and UI states, or stop emitting unused public events. |
| Low | Tool result previews truncate strings but also use `result[:500]` for other JSON-shaped content. | A dictionary result is not sliceable and can raise a runtime `TypeError`; the current calculator results are numeric, so this is a latent generalization bug. | Normalize values to a bounded string/JSON representation before truncating, and test string, list, dict, and numeric outputs. |
| Low | There is no `top_p` configuration, and temperature categories are keyword regexes. | Users may assume sampling controls or semantic intent classification that the code does not provide; keyword rules can misclassify. | Document actual controls; add `top_p` only if supported and evaluated. Build a labeled routing/temperature evaluation set before increasing complexity. |
| Low | The compose file defines PostgreSQL only; there is no full production deployment/readiness setup. | Local database startup is not equivalent to a reproducible production release. | Add deployment documentation/automation, migration execution, secrets, TLS, observability, backups, and dependency readiness checks. |

### Review notes and caveats

- The main frontend is concentrated in a very large `Chat.tsx`; consider
  extracting API hooks and focused components (composer, model selector,
  history, stream state) as a maintainability improvement.
- Model cost figures in the registry are estimates. Provider prices/quotas can
  change; telemetry is not a billing record.
- Scanned-PDF OCR is not implemented. Text extraction preserves PDF pages;
  TXT/DOCX use line and paragraph locations rather than claiming rendered page
  numbers. Table extraction is basic and document layout is not reconstructed.
- Avoid claiming paid-provider support, `top_p`, or visible tool progress.
- The repository's current backend suite passed **95 tests**. The frontend
  TypeScript/Vite production build succeeded. Oxlint succeeded with two
  `react(set-state-in-effect)` warnings in `Chat.tsx`; these are warnings, not
  proof of a failing build.
- These checks do not prove production security, real-provider behavior,
  multi-instance concurrency safety, migrations on a production database, or
  load capacity.

## 6. A concise project-defense structure

For each question, answer in this order:

1. **Concept:** define the technology or problem in one sentence.
2. **Evidence:** name the actual endpoint, function, schema, or state involved.
3. **Flow:** explain what calls what and what is persisted or returned.
4. **Trade-off:** explain why the choice was reasonable and what it costs.
5. **Limit:** clearly state what is not implemented or what needs hardening.

Example: “We use SSE because this is primarily server-to-browser streaming
after a user-initiated POST. `consumeChatStream` reads and frames the byte
stream, while the backend emits JSON events. It is simpler than a WebSocket for
one-way updates, but reconnect/resume and connection scaling still need
production design.”

## 7. Mock technical viva

Begin with this question and answer it aloud or in chat:

> Trace a new text-chat request from the user pressing Send to the persisted
> assistant reply. Name the key frontend/API/backend components, describe the
> SSE events, and say when the user and assistant messages are stored.

After you answer, evaluate yourself against these checkpoints:

- `Chat.handleSend` captures text/model settings and starts an `AbortController`.
- `streamChatMessage` calls the POST stream endpoint using `fetch`.
- FastAPI authenticates and checks conversation ownership before generation.
- The user message is stored before calling the model.
- The graph routes the request, selects temperature, and streams model output;
  optional tool execution can add graph turns.
- The backend sends SSE frames; the frontend buffers and parses them.
- The assistant message is stored only after successful completion; a failure
  does not persist partial assistant text, and the user may retry.
- The graph checkpoint is synchronized with persisted history.

**Deeper follow-up:** If two browser tabs send to the same conversation at the
same time, what can race, and what database-backed mechanism would you add to
make the behavior deterministic?
