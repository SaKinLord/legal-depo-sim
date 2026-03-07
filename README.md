# Legal Mock Deposition Simulator

> **Voice-first AI training tool for lawyers** — junior attorneys cross-examine an AI witness while opposing counsel interrupts with real-time objections, all powered by a self-hosted 4B model on consumer hardware.

[![CI](https://github.com/SaKinLord/legal-depo-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/SaKinLord/legal-depo-sim/actions/workflows/ci.yml)
![Tests](https://img.shields.io/badge/tests-148_passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Why This Project

Most AI portfolio projects call a cloud API. This one runs a complete multi-agent voice system on a **GTX 1650 with 4 GB VRAM** — engineering under real constraints.

The 4B LLM generates witness speech and mentor feedback. The **DeBERTa classifier** runs on GPU (fp16, ~350 MB VRAM) deciding objections in ~5-10 ms. **MiniLM embeddings** detect contradictions in ~20 ms on CPU, and **regex-based guardrails** scrub PII in <1 ms. The architecture proves that a small model plus smart task allocation can deliver a functional multi-agent system without cloud dependencies or expensive hardware.

---

## Architecture

Three AI agents — **Witness**, **Opposing Counsel**, and **Mentor** — are orchestrated by a LangGraph state graph with 10 nodes. The user asks questions via REST or WebSocket; the graph retrieves documents, checks for objections, generates witness responses, tracks consistency, and delivers structured feedback.

![Architecture Diagram](docs/architecture-diagram.mermaid)

See [docs/architecture-diagram.mermaid](docs/architecture-diagram.mermaid) for the full Mermaid diagram (renders natively on GitHub).

### Graph Flow

```
setup → start → user_input → retrieve_context → objection_check
                                                       │
                                          ┌────────────┼────────────┐
                                     sustained      overruled      none
                                          │            │             │
                                          │        witness → consistency_check
                                          │            │
                                          └────────────┘
                                                  │
                                               update
                                                  │
                                        ┌─────────┴──────────┐
                                     continue              complete
                                        │                     │
                                   user_input            mentor → save → END
```

---

## Key Features

- **Multi-agent LangGraph orchestration** — Witness, Opposing Counsel, and Mentor agents coordinated through a 10-node state graph with conditional routing
- **DeBERTa objection classifier on CPU** (<50 ms) — the LLM never decides objections; DeBERTa classifies, LLM only generates the spoken text afterward
- **RAG with Weaviate + MiniLM embeddings** — all-MiniLM-L6-v2 (384-dim, CPU), top-2 chunks, 500-token context budget
- **5 MCP servers** — document-repo, rules-of-evidence, persona-config, scoring-rubric, transcript-store
- **Voice pipeline** — Deepgram Nova-2 STT + ElevenLabs Turbo v2 TTS + WebSocket duplex with barge-in support
- **3 witness personas** — hostile CFO, cooperative engineer, evasive executive — each with personality traits, knowledge boundaries, few-shot examples, and 300-token prompt budgets
- **Embedding-based consistency checker** (~20 ms CPU) — cosine similarity threshold 0.80 catches contradictions across turns
- **MLOps** — MLflow experiment tracking, DVC data versioning, Evidently AI drift monitoring
- **LoRA fine-tuning pipeline** — Unsloth QLoRA (rank=8, 4-bit) fits in 4 GB VRAM
- **Safety guardrails** — PII scrubber (regex: SSN, email, phone, case numbers, addresses), content filter (legal advice prevention, harmful content blocking), character-break detection on LLM output

---

## Tech Stack

| Component | Technology | Runs On |
|-----------|-----------|---------|
| LLM | Qwen 3.5-4B (Q4_K_M GGUF) via llama.cpp | GPU (GTX 1650, ~2.7 GB VRAM) |
| Orchestration | LangGraph + FastAPI | CPU |
| Objection classifier | DeBERTa-v3-base-mnli-fever-anli (zero-shot, 11 types) | GPU fp16 (~350 MB, ~5-10 ms) |
| Embeddings | all-MiniLM-L6-v2 (384-dim) | CPU |
| Vector store | Weaviate | CPU |
| STT | Deepgram Nova-2 (streaming WebSocket) | Cloud API |
| TTS | ElevenLabs Turbo v2 (3 voice profiles) | Cloud API |
| Tools | 5 MCP servers (Python MCP SDK) | CPU |
| ML tracking | MLflow (local file store) | CPU |
| Data versioning | DVC (local remote) | CPU |
| Drift monitoring | Evidently AI | CPU |
| Fine-tuning | Unsloth QLoRA (rank=8, 4-bit) | GPU |
| Guardrails | Regex PII scrubber + keyword content filter | CPU (<1 ms) |

---

## Quick Start

### Prerequisites

- Python 3.11+
- NVIDIA GPU with 4+ GB VRAM (or CPU-only for testing, ~5x slower)
- [llama.cpp](https://github.com/ggerganov/llama.cpp) built with CUDA support

### 1. Clone and install

```bash
git clone https://github.com/SaKinLord/legal-depo-sim.git
cd legal-depo-sim
pip install -e ".[dev]"
```

### 2. Download the model

```bash
# Requires huggingface-cli (pip install huggingface-hub)
huggingface-cli download unsloth/Qwen3.5-4B-GGUF \
  Qwen3.5-4B-Q4_K_M.gguf \
  --local-dir ./serving/models/
```

### 3. Start llama-server

```bash
llama-server \
  --model ./serving/models/qwen3.5-4b-q4_k_m.gguf \
  --port 8000 \
  --n-gpu-layers 999 \
  --ctx-size 2048 \
  --threads 4 \
  --flash-attn
```

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env — LLM settings work out of the box
# Voice keys (DEEPGRAM_API_KEY, ELEVENLABS_API_KEY) are optional
```

### 5. Start the API server

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8080 --reload
```

### 6. Run a deposition (text mode)

```bash
# Start a session
curl -X POST http://localhost:8080/session/start \
  -H "Content-Type: application/json" \
  -d '{"persona_id": "hostile_cfo", "max_turns": 5}'

# Ask a question (replace SESSION_ID)
curl -X POST http://localhost:8080/session/{SESSION_ID}/turn \
  -H "Content-Type: application/json" \
  -d '{"user_text": "When did you first learn about the audit discrepancies?"}'
```

### 7. Run tests

```bash
pytest tests/ -v
```

---

## Port Map

| Port | Service | Notes |
|------|---------|-------|
| 8000 | llama-server (Qwen 3.5-4B) | Runs on host, direct GPU access |
| 8080 | FastAPI gateway | REST + WebSocket |
| 8090 | Weaviate | Vector store for RAG |
| 8100 | MCP: document-repo | Case file retrieval |
| 8101 | MCP: rules-of-evidence | FRE rule lookup |
| 8102 | MCP: persona-config | Witness persona management |
| 8103 | MCP: scoring-rubric | Mentor scoring criteria |
| 8104 | MCP: transcript-store | In-memory session storage |

---

## Project Structure

```
legal-depo-sim/
├── src/
│   ├── api/                    # FastAPI gateway + WebSocket handler
│   │   ├── main.py             # REST endpoints + WS /voice
│   │   └── session_manager.py  # LangGraph session lifecycle
│   ├── graph/                  # LangGraph state machine
│   │   ├── state.py            # DepositionState TypedDict
│   │   ├── nodes.py            # 10 node functions
│   │   ├── edges.py            # Conditional routing (has_objection, session_complete)
│   │   └── deposition_graph.py # Graph assembly + compile
│   ├── agents/                 # Agent implementations
│   │   ├── counsel.py          # OpposingCounsel (DeBERTa + LLM two-stage)
│   │   ├── mentor.py           # DepositionMentor (structured JSON feedback)
│   │   └── persona_engine.py   # 3 witness personas + prompt builder
│   ├── classifier/             # CPU-only ML models
│   │   ├── objection_model.py  # DeBERTa zero-shot classifier
│   │   └── consistency_checker.py  # MiniLM embedding contradiction detector
│   ├── llm/                    # LLM client + per-agent presets
│   │   ├── client.py           # ChatOpenAI → llama.cpp bridge
│   │   ├── config.py           # Witness/Counsel/Mentor presets
│   │   └── prompts/            # System prompts (<300 tokens each)
│   ├── rag/                    # Document retrieval pipeline
│   │   ├── embedder.py         # MiniLM query embedding
│   │   ├── vector_store.py     # Weaviate async client
│   │   └── chunker.py          # Document chunking (250 tokens/chunk)
│   ├── mcp_servers/            # 5 standalone MCP servers
│   │   ├── document_repo/      # Port 8100 — case file search
│   │   ├── rules_of_evidence/  # Port 8101 — FRE lookup
│   │   ├── persona_config/     # Port 8102 — persona management
│   │   ├── scoring_rubric/     # Port 8103 — rubric retrieval
│   │   └── transcript_store/   # Port 8104 — in-memory transcripts
│   ├── voice/                  # Voice pipeline
│   │   ├── stt_client.py       # Deepgram Nova-2 streaming
│   │   ├── tts_client.py       # ElevenLabs Turbo v2
│   │   ├── pipeline.py         # Voice session orchestrator
│   │   └── websocket_handler.py # WS message dispatch
│   └── guardrails/             # Safety layer
│       ├── pii_scrubber.py     # Regex PII detection + redaction
│       └── content_filter.py   # Legal advice + harmful content blocking
├── ml/                         # MLOps layer
│   ├── tracking.py             # MLflow DepositionTracker
│   ├── monitoring.py           # Evidently DriftMonitor
│   ├── training/               # Unsloth QLoRA pipeline
│   └── dvc/                    # DVC data versioning configs
├── serving/                    # llama.cpp server configs
├── infra/                      # Docker + CI/CD
│   ├── docker-compose.yml      # API container (LLM runs on host)
│   └── Dockerfile.api          # FastAPI image
├── scripts/                    # Utility scripts
│   ├── demo.py                 # Full demo (requires llama-server)
│   └── demo_no_llm.py          # Mock demo (no GPU needed)
├── tests/                      # 136 tests across 5 phases
│   ├── test_phase1.py          # Graph, LLM client, API (20 tests)
│   ├── test_phase2.py          # RAG, MCP servers (23 tests)
│   ├── test_phase3.py          # Voice pipeline (26 tests)
│   ├── test_phase4.py          # Classifier, personas, consistency (30 tests)
│   └── test_phase5.py          # MLOps, guardrails, mentor (37 tests)
└── docs/                       # Documentation
    ├── architecture.md          # Full architecture document
    ├── architecture-diagram.mermaid  # Mermaid system diagram
    └── api-reference.md         # API + WebSocket docs
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | API status + model info |
| `POST` | `/session/start` | Create a new deposition session |
| `POST` | `/session/{id}/turn` | Submit a question, get witness response |
| `GET` | `/session/{id}/status` | Current session metadata |
| `POST` | `/session/{id}/end` | End session early, get mentor feedback |
| `WS` | `/session/{id}/voice` | WebSocket for voice/text duplex |

See [docs/api-reference.md](docs/api-reference.md) for full request/response schemas and examples.

---

## Voice Mode

Voice is **optional**. The system works fully in text mode via REST endpoints. To enable voice:

1. Set `DEEPGRAM_API_KEY` and `ELEVENLABS_API_KEY` in `.env`
2. Connect to `ws://localhost:8080/session/{id}/voice` after starting a session
3. Send JSON-framed messages:

```json
{"type": "text", "text": "When did you learn about the audit?"}
{"type": "audio", "data": "<base64-encoded-pcm>"}
{"type": "control", "action": "barge_in"}
```

The server responds with transcript updates, objections, audio output, and status changes. See [docs/api-reference.md](docs/api-reference.md) for the full WebSocket protocol.

---

## LoRA Fine-Tuning

Train a LoRA adapter for the Witness agent to improve persona consistency:

```bash
pip install -e ".[training]"
pip install unsloth

python scripts/train_lora.py \
  --data-path ml/training/data/witness_qa.jsonl \
  --output-dir ml/adapters/witness_v1 \
  --epochs 3
```

Configuration: rank=8, alpha=8, dropout=0, 4-bit QLoRA, gradient checkpointing. Fits in 4 GB VRAM. Load the adapter at llama-server startup with `--lora <path>`.

---

## Testing

```bash
# All 136 tests
pytest tests/ -v

# Unit tests only (no GPU, no external services)
pytest tests/ -v -k "not gpu"

# Specific phase
pytest tests/test_phase3.py -v
```

**Coverage targets**: 80% on `src/`, 100% on `src/graph/edges.py`.

Tests mock all external services (LLM, Weaviate, Deepgram, ElevenLabs) so they run without a GPU or API keys.

---

## Architecture Decision Records

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Objection detection | DeBERTa classifier (GPU fp16), not LLM | Classification needs ~5-10 ms and high precision; 4B LLM is unreliable for yes/no decisions |
| Embeddings | all-MiniLM-L6-v2 (CPU) | 384-dim is sufficient for legal text similarity; runs on CPU to save GPU VRAM |
| Consistency checking | Embedding cosine similarity | Deterministic, ~20 ms on CPU; LLM can't reliably detect contradictions at 4B |
| Prompt budget | 300 tokens system prompt | 4B model degrades past 2K input tokens; short prompts leave room for RAG context |
| RAG strategy | Top-2 chunks, 250 tokens each | 500-token RAG budget balances grounding quality vs. prompt length |
| Guardrails | Regex + keyword, not NeMo | <1 ms deterministic; no ML model overhead for pattern-matching tasks |
| Voice protocol | JSON-framed WebSocket | Simpler than raw binary; base64 audio with typed message routing |
| Storage | Weaviate + in-memory MCP | No SQL database needed; vector store for RAG, in-memory for session transcripts |
| Deployment | Local only | Single GPU constraint means one concurrent session; cloud deployment adds complexity without benefit |
| LLM serving | llama.cpp (not vLLM) | Lower overhead, better GGUF support, runs efficiently on consumer GPUs |

---

## Demo Scripts

```bash
# Full demo — requires llama-server running on port 8000
python scripts/demo.py

# Mock demo — no GPU or model needed, shows the full pipeline with mocked LLM
python scripts/demo_no_llm.py
```

---

## License

MIT
