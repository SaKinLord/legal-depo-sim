# Legal Mock Deposition Simulator

> **Voice-first AI training tool for lawyers** — junior attorneys cross-examine an AI witness while opposing counsel interrupts with real-time objections, all powered by a self-hosted 4B model on consumer hardware.

[![CI](https://github.com/SaKinLord/legal-depo-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/SaKinLord/legal-depo-sim/actions/workflows/ci.yml)
![Tests](https://img.shields.io/badge/tests-177_passing-brightgreen)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

---

## Why This Project

Most AI portfolio projects call a cloud API. This one runs a complete multi-agent voice system on a **GTX 1650 with 4 GB VRAM** — engineering under real constraints.

The 4B LLM generates witness speech and mentor feedback, enhanced by a **LoRA-adapted witness** with 3 distinct personas (hostile CFO, cooperative engineer, evasive executive) trained on 4,491 examples. The **fine-tuned DeBERTa classifier** (84% accuracy, 0.83 F1 macro) runs on GPU (fp16, ~350 MB VRAM) deciding objections in ~270-400 ms with per-class confidence thresholds. **MiniLM embeddings** detect contradictions in ~20 ms on CPU, and **regex-based guardrails** scrub PII in <1 ms. The architecture demonstrates that a quantized 4B model paired with dedicated task-specific components can run local LLM and classifier inference on consumer hardware (with optional cloud APIs used only for streaming STT/TTS).

---

## Architecture

Three AI agents — **Witness**, **Opposing Counsel**, and **Mentor** — are orchestrated by a LangGraph state graph with 10 nodes. The user asks questions via REST or WebSocket; the graph retrieves documents, checks for objections, generates witness responses, tracks consistency, and delivers structured feedback.

```mermaid
graph TB
    %% ── User Layer ──────────────────────────────────────
    User["👤 User<br/>(voice or text)"]

    subgraph API["FastAPI Gateway :8080"]
        REST["REST Endpoints<br/>/session/start · /turn · /end · /status"]
        WS["WebSocket<br/>/session/{id}/voice"]
    end

    User -->|"HTTP / WS"| API

    %% ── Voice Pipeline (Cloud APIs) ─────────────────────
    subgraph Voice["Voice Pipeline ☁️"]
        direction LR
        STT["Deepgram Nova-2<br/>STT (streaming)"]
        TTS["ElevenLabs Turbo v2<br/>TTS (3 named voices)"]
    end

    WS -->|"base64 audio"| STT
    TTS -->|"base64 audio"| WS

    %% ── Guardrails ──────────────────────────────────────
    subgraph Guards["Guardrails (CPU, &lt;1ms)"]
        direction LR
        PII["PII Scrubber<br/>(regex)"]
        CF["Content Filter<br/>(keyword)"]
    end

    %% ── LangGraph State Machine ─────────────────────────
    subgraph Graph["LangGraph Engine"]
        direction TB
        setup["setup_session"]
        start["start_deposition"]
        user_input["user_input<br/>(process_user_speech)"]
        retrieve["retrieve_context"]
        objcheck["objection_check"]
        witness["witness_respond"]
        consist["consistency_check"]
        update["update_transcript"]
        mentor["run_mentor"]
        save["save_session"]

        setup --> start --> user_input
        user_input --> retrieve --> objcheck

        objcheck -->|"sustained"| update
        objcheck -->|"overruled / none"| witness
        witness --> consist --> update

        update -->|"continue"| user_input
        update -->|"complete"| mentor
        mentor --> save
    end

    REST --> Graph
    STT -->|"transcript text"| Graph
    Graph -->|"response text"| TTS

    %% ── Guardrails wiring ───────────────────────────────
    Guards -.->|"scrub input"| user_input
    Guards -.->|"filter output"| witness

    %% ── DeBERTa Classifier (GPU fp16) ───────────────────
    DeBERTa["Fine-tuned DeBERTa-v3<br/>Objection Classifier<br/>(GPU fp16, ~350MB, 7 classes)"]
    objcheck -->|"classify question"| DeBERTa
    DeBERTa -->|"objection type + confidence"| objcheck

    %% ── RAG Pipeline (CPU) ──────────────────────────────
    subgraph RAG["RAG Pipeline (CPU)"]
        direction LR
        Embedder["all-MiniLM-L6-v2<br/>(384-dim embeddings)"]
        Weaviate["Weaviate :8090<br/>(vector store)"]
    end

    retrieve -->|"embed query"| Embedder
    Embedder -->|"search top-2"| Weaviate
    Weaviate -->|"doc chunks"| retrieve

    %% ── Consistency Checker (CPU) ────────────────────────
    ConsCheck["Consistency Checker<br/>MiniLM embeddings<br/>(CPU, ~20ms)"]
    consist -->|"compare statements"| ConsCheck

    %% ── LLM Server (GPU) ────────────────────────────────
    LLM["Qwen 3.5-4B<br/>llama-server :8000<br/>(Q4_K_M GGUF, ~2.7GB VRAM)<br/>GTX 1650"]

    witness -->|"generate response<br/>temp=0.7, max=200"| LLM
    objcheck -->|"generate objection speech<br/>temp=0.2, max=60"| LLM
    mentor -->|"generate feedback<br/>temp=0.3, max=512"| LLM

    %% ── MCP Servers ─────────────────────────────────────
    subgraph MCP["MCP Server Layer (CPU)"]
        direction TB
        MCP1["document-repo :8100<br/>search_documents · get_exhibit"]
        MCP2["rules-of-evidence :8101<br/>lookup_rule · classify_objection"]
        MCP3["persona-config :8102<br/>load_persona · get_knowledge_boundary"]
        MCP4["scoring-rubric :8103<br/>get_rubric · compute_score"]
        MCP5["transcript-store :8104<br/>save_transcript · get_history"]
    end

    Graph -.->|"tool calls"| MCP

    %% ── MLOps Layer ─────────────────────────────────────
    subgraph MLOps["MLOps Layer"]
        direction LR
        MLflow["MLflow<br/>(local file store)"]
        DVC["DVC<br/>(local remote)"]
        Evidently["Evidently AI<br/>(drift monitoring)"]
        LoRA["PEFT LoRA Adapter<br/>(rank=8, 3 personas, 40.5MB)"]
    end

    save -.->|"log metrics"| MLflow
    LoRA -.->|"adapter"| LLM

    %% ── Styling ─────────────────────────────────────────
    classDef gpu fill:#ff6b6b,stroke:#c92a2a,color:#fff
    classDef cpu fill:#74c0fc,stroke:#1971c2,color:#fff
    classDef cloud fill:#b2f2bb,stroke:#2b8a3e,color:#000
    classDef gnode fill:#ffd43b,stroke:#e67700,color:#000
    classDef guard fill:#d0bfff,stroke:#7048e8,color:#000

    class LLM,LoRA gpu
    class DeBERTa,Embedder,Weaviate,ConsCheck,MCP1,MCP2,MCP3,MCP4,MCP5 cpu
    class STT,TTS cloud
    class setup,start,user_input,retrieve,objcheck,witness,consist,update,mentor,save gnode
    class PII,CF guard
```

See [docs/architecture-diagram.mermaid](docs/architecture-diagram.mermaid) for the source file.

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
- **Fine-tuned DeBERTa objection classifier** (GPU fp16, ~270-400 ms) — 7-class text-classification model trained on 539 labeled examples (4 real depositions + 390 synthetic), per-class confidence thresholds to balance precision vs. recall per objection type; the LLM never decides objections
- **RAG with Weaviate + MiniLM embeddings** — all-MiniLM-L6-v2 (384-dim, CPU), top-2 chunks, 500-token context budget
- **5 MCP servers** — document-repo, rules-of-evidence, persona-config, scoring-rubric, transcript-store
- **Voice pipeline** — Deepgram Nova-2 STT + ElevenLabs Turbo v2 TTS + WebSocket duplex with transcript-based barge-in, energy gate noise filtering, Deepgram keepalive during silence, and keyword boosting for 13 legal domain terms
- **3 named voices** — Eric (witness, neutral), Adam (counsel, sharp), George (mentor, calm) via ElevenLabs per-role voice switching
- **3 witness personas** — hostile CFO, cooperative engineer, evasive executive — each with personality traits, knowledge boundaries, few-shot examples, and 300-token prompt budgets
- **Embedding-based consistency checker** (~20 ms CPU) — cosine similarity threshold 0.80 catches contradictions across turns
- **MLOps** — MLflow experiment tracking, DVC data versioning, Evidently AI drift monitoring
- **LoRA fine-tuning pipeline** — PEFT + bitsandbytes (rank=8, bf16) trained on 4,491 synthetic examples across 3 personas; 0% fabrication-marker hits (9-phrase heuristic check), 97.3% short responses (<=2 sentences)
- **Safety guardrails** — PII scrubber (regex: SSN, email, phone, case numbers, addresses), content filter (legal advice prevention, harmful content blocking), character-break detection on LLM output

---

## Tech Stack

| Component | Technology | Runs On |
|-----------|-----------|---------|
| LLM | Qwen 3.5-4B (Q4_K_M GGUF) via llama.cpp | GPU (GTX 1650, ~2.7 GB VRAM) |
| Orchestration | LangGraph + FastAPI | CPU |
| Objection classifier | Fine-tuned DeBERTa-v3-base (7-class, 84% acc, 0.83 F1) | GPU fp16 (~350 MB, ~270-400 ms) |
| Embeddings | all-MiniLM-L6-v2 (384-dim) | CPU |
| Vector store | Weaviate | CPU |
| STT | Deepgram Nova-2 (streaming WebSocket) | Cloud API |
| TTS | ElevenLabs Turbo v2 (3 named voice profiles) | Cloud API |
| Tools | 5 MCP servers (Python MCP SDK) | CPU |
| ML tracking | MLflow (local file store) | CPU |
| Data versioning | DVC (local remote) | CPU |
| Drift monitoring | Evidently AI | CPU |
| Fine-tuning | PEFT + bitsandbytes + trl (rank=8, bf16, 3 personas) | Colab A100 (23 min) |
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
# Unit tests only (no GPU, no external services) — 158 tests
pytest tests/ -m "not gpu" -v

# All 177 tests (requires GPU + running services)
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
| 8101 | MCP: rules-of-evidence | FRE lookup |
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
│   ├── classifier/             # GPU ML models
│   │   ├── config.py           # Per-class confidence thresholds
│   │   ├── objection_model.py  # Fine-tuned DeBERTa 7-class classifier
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
│   │   ├── stt_client.py       # Deepgram Nova-2 streaming + keepalive
│   │   ├── tts_client.py       # ElevenLabs Turbo v2 (3 named voices)
│   │   ├── pipeline.py         # Voice session orchestrator + barge-in
│   │   └── websocket_handler.py # WS message dispatch + keepalive
│   └── guardrails/             # Safety layer
│       ├── pii_scrubber.py     # Regex PII detection + redaction
│       └── content_filter.py   # Legal advice + harmful content blocking
├── ml/                         # MLOps layer
│   ├── models/
│   │   ├── objection-classifier/  # Fine-tuned DeBERTa weights + tokenizer
│   │   └── lora/
│   │       ├── witness/           # PEFT adapter (safetensors, 41.5 MB)
│   │       └── witness.gguf       # GGUF LoRA for llama-server (40.5 MB)
│   ├── data/
│   │   ├── training/              # Per-persona + merged JSONL (DVC-tracked)
│   │   └── eval/                  # Golden test sets (50 per persona)
│   ├── tracking.py             # MLflow DepositionTracker
│   ├── monitoring.py           # Evidently DriftMonitor
│   ├── training/               # PEFT + bitsandbytes + trl pipeline
│   └── dvc/                    # DVC data versioning configs
├── serving/                    # llama.cpp server configs
├── infra/                      # Docker + CI/CD
│   ├── docker-compose.yml      # API container (LLM runs on host)
│   └── Dockerfile.api          # FastAPI image
├── scripts/                    # Utility + demo scripts
│   ├── demo.py                 # Full demo (requires llama-server)
│   ├── demo_no_llm.py          # Mock demo (no GPU needed)
│   ├── mic_test.py             # Live mic test client (voice E2E)
│   ├── smoke_test_voice.py     # STT/TTS smoke test (round-trip)
│   ├── generate_witness_data.py # Multi-persona training data via OpenRouter
│   ├── merge_persona_data.py   # Merge per-persona datasets (shuffled)
│   ├── convert_lora_gguf.py    # PEFT → GGUF conversion wrapper
│   └── eval_lora.py            # Adapter evaluation via llama-server API
├── tests/                      # 177 tests (158 unit + 19 integration)
│   ├── test_phase1.py          # Graph, LLM client, API (20 tests)
│   ├── test_phase2.py          # RAG, MCP servers (23 tests)
│   ├── test_phase3.py          # Voice pipeline, barge-in, energy gate (34 tests)
│   ├── test_phase4.py          # Classifier, personas, consistency (32 tests)
│   ├── test_phase5.py          # MLOps, guardrails, mentor (37 tests)
│   ├── test_phase6.py          # CI/CD, project config, code quality (12 tests)
│   └── integration/            # E2E tests (19, @pytest.mark.gpu)
│       └── test_integration.py # Classifier, RAG, sessions, WebSocket, latency
├── mock_scenarios/             # Reproducible test data
│   └── integration_questions.yaml  # Labeled questions for E2E tests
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
{"type": "keepalive"}
```

The server responds with transcript updates, objections, audio output, and status changes. See [docs/api-reference.md](docs/api-reference.md) for the full WebSocket protocol.

### Voice Features

- **3 named voices** — Eric (witness, neutral), Adam (opposing counsel, sharp), George (mentor, calm) via ElevenLabs per-role voice switching
- **Transcript-based barge-in** — counsel objections interrupt the witness mid-sentence, but only when Deepgram detects actual speech (not background noise)
- **Energy gate** — client-side RMS amplitude filter prevents mic static from reaching the server; use `--calibrate` to find your noise floor
- **Deepgram keepalive** — automatic keepalive messages during silence prevent the STT WebSocket from timing out
- **Keyword boosting** — 13 legal domain terms (objection, hearsay, deposition, exhibit, etc.) boosted for improved recognition accuracy

---

## Objection Classifier

The objection classifier is a **fine-tuned DeBERTa-v3-base** model, not zero-shot. It was trained on 539 labeled examples:

- **4 real deposition transcripts** parsed into Q&A pairs
- **390 synthetic examples** generated with balanced class distribution
- **7 classes**: none, hearsay, leading, compound, speculation, irrelevant, asked_and_answered
- **Results**: 84% accuracy, 0.83 F1 macro (per-class: hearsay=1.0, leading=0.83, irrelevant=0.50)

Per-class confidence thresholds prevent false positives on weaker classes:

| Class | Threshold | Notes |
|-------|-----------|-------|
| hearsay | 0.60 | Strong F1 (1.0), can afford lower threshold |
| leading | 0.65 | Good F1 (0.83) |
| compound | 0.60 | |
| speculation | 0.60 | |
| asked_and_answered | 0.70 | |
| irrelevant | 0.80 | Weakest F1 (0.50), needs higher threshold |

The classifier runs on GPU fp16 (~350 MB VRAM, ~270-400 ms inference). The LLM is never asked to classify — it only generates the spoken objection text after the classifier decides.

---

## LoRA Fine-Tuning

A multi-persona LoRA adapter trains the Witness agent to produce distinct, in-character responses for all 3 personas. The adapter was trained on **4,491 examples** (1,497 per persona) generated via Gemini 3.1 Flash Lite through OpenRouter.

**Training stack**: PEFT + bitsandbytes + trl (not Unsloth — requires torch 2.10+ which has no stable CUDA build). Config: rank=8, alpha=8, bf16, 2 epochs, trained on Google Colab A100. Training time: 562 steps in 23 minutes.

**Training results**: Epoch 1 — train_loss=0.810, eval_loss=0.895. Epoch 2 — train_loss=0.593, eval_loss=0.938.

**Eval results** (150 examples via llama-server API, ~4.5 min total):

| Persona | Deflection Rate | Short (≤2 sent) | Avg Tokens | Fabrication Markers* | Avg Latency |
|---------|----------------|------------------|------------|---------------------|-------------|
| hostile_cfo | 56% | 97.3% | 19.5 | 0% | 1.8s |
| evasive_executive | 44% | 97.3% | 24.8 | 0% | 1.8s |
| cooperative_engineer | 24% | 97.3% | 26.9 | 0% | 1.8s |

*\*`Fabrication Markers` measures hits against a 9-phrase lexical heuristic list in `scripts/eval_lora.py` rather than exhaustive factual verification.*

### LoRA workflow

```bash
# 1. Generate training data for all personas
python scripts/generate_witness_data.py --persona all

# 2. Merge into combined dataset (shuffled, balanced)
python scripts/merge_persona_data.py

# 3. Train (local — slow on GTX 1650, use Colab for faster training)
python scripts/train_lora.py

# 4. Convert PEFT adapter to GGUF for llama-server
python scripts/convert_lora_gguf.py

# 5. Start server with adapter
llama-server \
  -m serving/models/Qwen3.5-4B-Q4_K_M.gguf \
  --lora ml/models/lora/witness.gguf \
  --port 8000 -ngl 999

# 6. Evaluate (requires llama-server running with --lora)
python scripts/eval_lora.py
```

For faster training, use `lora_train_colab_v2.ipynb` on Google Colab (A100/H100 — 23 min vs 13+ hours on GTX 1650).

**Adapter files**: `ml/models/lora/witness/` (PEFT safetensors, 41.5 MB) + `ml/models/lora/witness.gguf` (40.5 MB GGUF for llama-server).

---

## Testing

```bash
# Unit tests only — no GPU, no external services (158 tests)
pytest tests/ -m "not gpu" -v

# Integration tests only — requires GPU + running services (19 tests)
pytest tests/integration/ -m gpu -v

# All 177 tests
pytest tests/ -v

# Specific phase
pytest tests/test_phase3.py -v
```

**177 total tests**: 158 unit tests across 6 phase files + 19 integration tests in `tests/integration/`.

**Unit tests** mock all external services (LLM, Weaviate, Deepgram, ElevenLabs) so they run without a GPU or API keys. Run in CI with `pytest tests/ -m "not gpu"`.

**Integration tests** (`@pytest.mark.gpu`) run against real services — llama-server, Weaviate, and the fine-tuned classifier on GPU. Test scenarios are defined in `mock_scenarios/integration_questions.yaml` and cover classifier accuracy, RAG retrieval, session lifecycle, WebSocket communication, and latency budgets.

**Coverage targets**: 80% on `src/`, 100% on `src/graph/edges.py`.

---

## Demo Scripts

```bash
# Full demo — requires llama-server running on port 8000
python scripts/demo.py

# Mock demo — no GPU or model needed, shows the full pipeline with mocked LLM
python scripts/demo_no_llm.py

# Voice smoke test — validates Deepgram STT + ElevenLabs TTS round-trip
python -m scripts.smoke_test_voice

# Live mic test — full voice E2E with mic capture + speaker playback
python scripts/mic_test.py                              # mic + speakers
python scripts/mic_test.py --text                       # keyboard input
python scripts/mic_test.py --persona evasive_executive  # choose witness
python scripts/mic_test.py --calibrate                  # find noise floor
python scripts/mic_test.py --energy-threshold 350       # custom gate
python scripts/mic_test.py --list-devices               # show mic options
```

---

## Architecture Decision Records

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Objection detection | Fine-tuned DeBERTa (GPU fp16) with per-class thresholds, not LLM | Classification needs high precision; 4B LLM is unreliable for classification decisions |
| Classifier training | 539 examples (4 real + 390 synthetic), 7-class text-classification | Zero-shot was too noisy; fine-tuning on domain data gave 84% acc / 0.83 F1 |
| Barge-in trigger | Transcript-based (Deepgram output), not raw audio | Background noise and mic static caused false barge-in; real speech generates transcripts, noise doesn't |
| Embeddings | all-MiniLM-L6-v2 (CPU) | 384-dim is sufficient for legal text similarity; runs on CPU to save GPU VRAM |
| Consistency checking | Embedding cosine similarity | Deterministic, ~20 ms on CPU; LLM can't reliably detect contradictions at 4B |
| Prompt budget | 300 tokens system prompt | 4B model degrades past 2K input tokens; short prompts leave room for RAG context |
| RAG strategy | Top-2 chunks, 250 tokens each | 500-token RAG budget balances grounding quality vs. prompt length |
| Guardrails | Regex + keyword, not NeMo | <1 ms deterministic; no ML model overhead for pattern-matching tasks |
| Voice protocol | JSON-framed WebSocket | Simpler than raw binary; base64 audio with typed message routing |
| Storage | Weaviate + in-memory MCP | No SQL database needed; vector store for RAG, in-memory for session transcripts |
| Deployment | Local only | Single GPU constraint means one concurrent session; cloud deployment adds complexity without benefit |
| LLM serving | llama.cpp (not vLLM) | Lower overhead, better GGUF support, runs efficiently on consumer GPUs |
| LoRA fine-tuning | PEFT + bitsandbytes, multi-persona, bf16 on Colab | Unsloth requires torch 2.10+ (no stable CUDA build); single-persona adapter biased other personas; QLoRA not recommended for Qwen3.5; A100 trains in 23 min vs 13+ hours on GTX 1650 |

---

## License

MIT
