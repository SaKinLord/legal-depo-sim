"""Ingest sample legal documents into Weaviate for testing.

Creates fictional but realistic documents to test the RAG pipeline:
  - Corporate supply agreement (~300 words)
  - Deposition transcript excerpt (~200 words)
  - Internal quality-control memo (~200 words)

All three documents form a coherent case narrative about a supply
contract dispute between Meridian Technologies and Consolidated
Widget Manufacturing.

Usage:
    docker compose -f serving/docker-compose.weaviate.yml up -d
    python scripts/ingest_sample_docs.py
"""

from __future__ import annotations

import asyncio

import structlog

from src.mcp_servers.document_repo.config import (
    COLLECTION_NAME,
    WEAVIATE_GRPC_PORT,
    WEAVIATE_HOST,
    WEAVIATE_HTTP_PORT,
)
from src.rag.chunker import chunk_document
from src.rag.embedder import embed_chunks, get_embedder
from src.rag.vector_store import VectorStore

logger = structlog.get_logger()

# ---------------------------------------------------------------------------
# Sample documents — fictional but realistic for deposition testing
# ---------------------------------------------------------------------------

SAMPLE_DOCS = [
    {
        "source_doc": "supply-agreement-2024.pdf",
        "exhibit_id": "EX-001",
        "text": """\
SUPPLY AGREEMENT

This Supply Agreement ("Agreement") is entered into as of January 15, \
2024, by and between Meridian Technologies Inc. ("Buyer"), a Delaware \
corporation with principal offices at 1200 Market Street, Suite 400, \
Philadelphia, PA 19107, and Consolidated Widget Manufacturing LLC \
("Supplier"), a New Jersey limited liability company with principal \
offices at 85 Industrial Parkway, Edison, NJ 08817.

ARTICLE 1 — SCOPE OF SUPPLY

1.1 Supplier agrees to manufacture and deliver to Buyer precision-grade \
electronic widget assemblies ("Products") in accordance with the \
specifications set forth in Exhibit A attached hereto.

1.2 Buyer agrees to purchase a minimum of 50,000 units per calendar \
quarter ("Minimum Order Quantity"). Failure to meet the Minimum Order \
Quantity for two consecutive quarters shall constitute a material \
breach of this Agreement.

1.3 All Products shall conform to ISO 9001:2015 quality management \
standards and shall be free from defects in materials and workmanship \
for a period of twenty-four (24) months from the date of delivery.

ARTICLE 2 — PRICING AND PAYMENT

2.1 The unit price for standard widget assemblies shall be $47.50 per \
unit for orders up to 75,000 units per quarter, and $42.25 per unit \
for orders exceeding 75,000 units per quarter.

2.2 Payment terms are Net 45 from date of invoice. Late payments shall \
accrue interest at a rate of 1.5% per month.

2.3 Supplier shall provide quarterly pricing reviews. Any price increase \
exceeding 5% shall require ninety (90) days written notice and shall \
not take effect until the following calendar quarter.

ARTICLE 3 — DELIVERY

3.1 Delivery shall be FOB Buyer's warehouse at 3400 Commerce Boulevard, \
Philadelphia, PA 19134. Supplier bears all risk of loss during transit.

3.2 Delivery schedule: standard orders within fifteen (15) business \
days of purchase order receipt. Rush orders (with 25% surcharge) within \
seven (7) business days.

3.3 Supplier shall notify Buyer within 48 hours of any anticipated \
delivery delay. Delays exceeding ten (10) business days shall entitle \
Buyer to liquidated damages of 2% of the order value per day of delay, \
capped at 20%.""",
    },
    {
        "source_doc": "morrison-deposition-2024-02-28.pdf",
        "exhibit_id": "EX-005",
        "text": """\
DEPOSITION OF JAMES MORRISON
Case No. 2024-CV-01892
Date: February 28, 2024

Q: Mr. Morrison, you were the logistics manager at Consolidated Widget \
Manufacturing during the period in question, correct?

A: Yes, that's correct. I held that position from June 2022 through \
December 2024.

Q: Can you describe the delivery schedule for the Meridian Technologies \
account?

A: We had a standard fifteen business day turnaround for their orders. \
They were our largest client, so we prioritized their shipments.

Q: Were there any delivery delays during Q3 2024?

A: Yes, there were significant delays. We had a supply chain disruption \
with our primary raw materials vendor in August. That caused a backlog \
that affected multiple shipments.

Q: How many shipments to Meridian were delayed?

A: I believe it was four shipments between August and October 2024. The \
delays ranged from twelve to twenty-two business days past the agreed \
delivery date.

Q: Did you notify Meridian of these delays within the 48-hour window \
required by the supply agreement?

A: For the first two delays, yes, we provided timely notification. For \
the third and fourth delays, I'll be honest, the notifications were \
late. We were overwhelmed with the backlog situation.

Q: Were you aware that late notification could trigger liquidated \
damages under Article 3.3 of the agreement?

A: I was aware of the contractual provisions, yes.""",
    },
    {
        "source_doc": "internal-memo-qc-2024-09-12.pdf",
        "exhibit_id": "EX-008",
        "text": """\
INTERNAL MEMORANDUM — CONFIDENTIAL

TO: Robert Harrington, CFO
FROM: Sarah Chen, Quality Assurance Director
DATE: September 12, 2024
RE: Quality Control Issues — Widget Assembly Line 3

This memo documents ongoing quality concerns with Assembly Line 3 that \
have directly impacted our deliveries to the Meridian Technologies \
account.

Between July and September 2024, Line 3 produced a defect rate of \
8.7%, significantly above our acceptable threshold of 2.0%. The \
primary issues are misaligned solder joints (62% of defects) and \
cracked ceramic substrates (31% of defects).

Root cause analysis indicates that the automated pick-and-place \
machine (Unit PNP-307) has been operating outside calibration \
tolerances since approximately July 8, 2024. Maintenance records show \
that the scheduled July calibration was postponed due to production \
pressure from the Meridian rush orders.

Impact on Meridian account:
- 3,200 units from Batch #M-2024-0847 failed final inspection
- 1,100 units from Batch #M-2024-0891 were shipped before defects \
were detected
- Estimated warranty exposure: $52,250 based on unit replacement cost

I recommend immediately taking Line 3 offline for calibration and \
conducting a full recall of Batch #M-2024-0891. The cost of the recall \
($23,000 estimated) is significantly less than our potential liability \
under the warranty provisions of the Meridian supply agreement.""",
    },
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    """Ingest all sample documents into Weaviate."""
    print("Loading embedding model...")
    get_embedder()

    store = VectorStore(
        host=WEAVIATE_HOST,
        http_port=WEAVIATE_HTTP_PORT,
        grpc_port=WEAVIATE_GRPC_PORT,
    )
    await store.connect()
    await store.create_collection(COLLECTION_NAME)

    print(f"Ingesting {len(SAMPLE_DOCS)} documents into '{COLLECTION_NAME}':")

    total_chunks = 0
    for doc in SAMPLE_DOCS:
        chunks = chunk_document(
            doc["text"],
            {"source_doc": doc["source_doc"], "exhibit_id": doc["exhibit_id"]},
        )
        embedded = embed_chunks(chunks)
        count = await store.insert_chunks(COLLECTION_NAME, embedded)
        total_chunks += count
        print(f"  {doc['source_doc']}: {count} chunks ingested")

    await store.close()
    print(f"\nDone. Total chunks: {total_chunks}")


if __name__ == "__main__":
    asyncio.run(main())
