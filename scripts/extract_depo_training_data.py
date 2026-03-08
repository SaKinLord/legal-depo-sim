"""Extract labeled training data from legal deposition transcript PDFs.

Parses court reporter format (Q./A./Objection) and outputs JSONL suitable
for fine-tuning the DeBERTa objection classifier.

Usage:
    python scripts/extract_depo_training_data.py [path/to/transcript.pdf]

Defaults to data/transcripts/DEPOSITION TRANSCRIPT OF JOSEPH NADEAU.pdf
if no argument is provided.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pdfplumber

# ---------------------------------------------------------------------------
# Label normalisation — map transcript objection types to our 6 classifier
# labels: hearsay, leading, irrelevant, speculation, compound,
# asked_and_answered.  Anything not mapped stays as objection_unspecified.
# ---------------------------------------------------------------------------
_LABEL_MAP: dict[str, str] = {
    "leading": "leading",
    "vague": "irrelevant",
    "hearsay": "hearsay",
    "speculation": "speculation",
    "speculative": "speculation",
    "compound": "compound",
    "asked and answered": "asked_and_answered",
    "irrelevant": "irrelevant",
    "foundation": "speculation",
    "argumentative": "leading",
    "assumes facts": "leading",
    "assumes facts not in evidence": "leading",
    "best evidence": "irrelevant",
    "narrative": "irrelevant",
    "calls for speculation": "speculation",
    "form": "leading",
    "to form": "leading",
    "object to form": "leading",
    "to foundation": "speculation",
    "object to foundation": "speculation",
    "nonresponsive": "irrelevant",
    "lack of foundation": "speculation",
    "outside the scope": "irrelevant",
    "misstates the testimony": "leading",
    "misstates the facts": "leading",
    "misstates the question": "leading",
}

# Regex patterns ---------------------------------------------------------
# Matches objection lines in multiple formats:
#   "MR. BRYAN: Objection. Vague. Leading."
#   "MS. BARONI: Objection."
#   "MS. SOBOTA: Object to form."
#   "MR. PHILBIN: Objection, form."
#   "MR. PHILBIN: Object."
_OBJECTION_RE = re.compile(
    r"(?:MR\.|MS\.|MRS\.)\s+[A-Z]+:\s+Objection[.,](.*)$",
    re.IGNORECASE,
)
_OBJECT_TO_RE = re.compile(
    r"(?:MR\.|MS\.|MRS\.)\s+[A-Z]+:\s+Object(?:\s+to\s+|\.)(.*)$",
    re.IGNORECASE,
)

# Matches "Q." or "Q " at the start of a turn (with optional line number prefix)
_QUESTION_RE = re.compile(r"^(?:\d+\s+)?Q\.?\s+(.*)$")

# Matches "A." or "A " at the start of a turn
_ANSWER_RE = re.compile(r"^(?:\d+\s+)?A\.?\s+")

# Matches attorney speech that is NOT an objection (e.g. "MR. PIROZZOLO: Thank you.")
_ATTORNEY_SPEECH_RE = re.compile(
    r"^(?:\d+\s+)?(?:MR\.|MS\.|MRS\.)\s+[A-Z]+:",
    re.IGNORECASE,
)

# Matches stage directions like "(Witness reading document.)"
_STAGE_DIRECTION_RE = re.compile(r"^\(.*\)$")

# Matches examination headers like "EXAMINATION" / "BY MR. PIROZZOLO:" /
# "EXAMINATION BY COUNSEL FOR THE PLAINTIFF"
_EXAM_HEADER_RE = re.compile(
    r"^(?:EXAMINATION|BY\s+(?:MR\.|MS\.|MRS\.)\s+[A-Z]+:)",
    re.IGNORECASE,
)

# Footer lines to strip
_FOOTER_RE = re.compile(
    r"(?:Vivian Dafoulas|99e5b696|CDALEDEP|\(401\)\s+885-0992"
    r"|PLANET DEPOS|888[\.\-]433[\.\-]3767|WWW\.PLANETDEPOS\.COM)",
    re.IGNORECASE,
)

# Header lines to strip (Planet Depos format: "Transcript of ..." and "Conducted on ...")
_HEADER_RE = re.compile(
    r"^(?:Transcript of\s+|Conducted on\s+)",
    re.IGNORECASE,
)


def _extract_text(pdf_path: Path) -> list[tuple[int, str]]:
    """Extract per-page text from the PDF.

    Handles two page number formats:
    - Nadeau style: page number alone on first line ("152\\n1 Q. ...")
    - Planet Depos style: "Conducted on September 6, 2017 6\\n1 ..."

    Returns:
        List of (transcript_page_number, raw_text) tuples.
    """
    # Regex for Planet Depos header: "Conducted on <date> <page_num>"
    conducted_re = re.compile(r"^Conducted on .+\s+(\d+)$")

    pages: list[tuple[int, str]] = []
    with pdfplumber.open(pdf_path) as doc:
        for page in doc.pages:
            text = page.extract_text() or ""
            if not text.strip():
                continue
            lines = text.split("\n")
            page_num = 0
            start_idx = 0

            # Try format 1: standalone page number on first line
            first = lines[0].strip()
            if first.isdigit():
                page_num = int(first)
                start_idx = 1
            else:
                # Try format 2: "Transcript of ..." header then "Conducted on ... N"
                for i, ln in enumerate(lines[:3]):
                    m = conducted_re.match(ln.strip())
                    if m:
                        page_num = int(m.group(1))
                        start_idx = i + 1
                        break

            # Strip transcript header lines from remaining content
            content_lines = []
            for ln in lines[start_idx:]:
                stripped = ln.strip()
                if _HEADER_RE.match(stripped):
                    # Extract page number if present at end
                    m = conducted_re.match(stripped)
                    if m and page_num == 0:
                        page_num = int(m.group(1))
                    continue
                content_lines.append(ln)

            pages.append((page_num, "\n".join(content_lines)))
    return pages


def _strip_line_numbers(line: str) -> str:
    """Remove leading court reporter line numbers ('1 ', '25 ', etc.)."""
    m = re.match(r"^\d{1,2}\s+", line)
    return line[m.end() :] if m else line


def _clean_lines(raw: str) -> list[str]:
    """Split text into cleaned lines (no line nums, no footers/headers)."""
    out: list[str] = []
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        if _FOOTER_RE.search(line):
            continue
        if _HEADER_RE.match(line):
            continue
        out.append(line)
    return out


def _normalise_label(raw_type: str) -> str:
    """Map a raw objection type string to our canonical label set."""
    key = raw_type.strip().lower().rstrip(".")
    if not key:
        return "objection_unspecified"

    # Direct lookup
    if key in _LABEL_MAP:
        return _LABEL_MAP[key]

    # Try prefix match: "that misstates the testimony" -> "misstates the testimony"
    key_stripped = re.sub(r"^that\s+", "", key)
    if key_stripped in _LABEL_MAP:
        return _LABEL_MAP[key_stripped]

    # Try matching the first word(s) against known labels
    for known_key in _LABEL_MAP:
        if key.startswith(known_key):
            return _LABEL_MAP[known_key]

    return "objection_unspecified"


def _parse_objection_types(tail: str) -> list[str]:
    """Parse objection type(s) from the text after 'Objection.'/'Object to'.

    Examples:
        'Vague.'                -> ['irrelevant']
        'Vague. Leading.'       -> ['irrelevant', 'leading']
        ''                      -> ['objection_unspecified']
        'Asked and answered.'   -> ['asked_and_answered']
        'form.'                 -> ['leading']
        ' That misstates the testimony.' -> ['leading']
    """
    tail = tail.strip().rstrip(".")
    if not tail:
        return ["objection_unspecified"]

    # First try the whole tail as a single label (handles "That misstates the testimony")
    whole_label = _normalise_label(tail)
    if whole_label != "objection_unspecified":
        return [whole_label]

    # Split on period-space or trailing period for multi-type objections
    labels: list[str] = []
    parts = re.split(r"\.\s*", tail)
    for part in parts:
        part = part.strip().rstrip(".")
        if not part:
            continue
        labels.append(_normalise_label(part))

    return labels if labels else ["objection_unspecified"]


def _derive_source_tag(pdf_path: Path) -> str:
    """Derive a short source tag from the filename.

    'DEPOSITION TRANSCRIPT OF JOSEPH NADEAU.pdf' -> 'nadeau_2013'
    """
    stem = pdf_path.stem.lower()
    # Try to extract last name
    name_match = re.search(r"of\s+(\w+)\s+(\w+)", stem)
    if name_match:
        surname = name_match.group(2)
    else:
        surname = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")

    # Try to extract year from file or default
    year_match = re.search(r"((?:19|20)\d{2})", stem)
    year = year_match.group(1) if year_match else ""

    tag = surname
    if year:
        tag += f"_{year}"
    return tag


def parse_transcript(
    pdf_path: Path,
) -> list[dict[str, str | int | list[str]]]:
    """Parse a deposition transcript PDF into labeled Q&A records.

    Returns:
        List of dicts with keys: text, label, labels, source, page.
    """
    pages = _extract_text(pdf_path)
    source_tag = _derive_source_tag(pdf_path)

    records: list[dict[str, str | int | list[str]]] = []

    # We accumulate all lines across pages, tagging each with its page number
    tagged_lines: list[tuple[int, str]] = []
    for page_num, raw in pages:
        for line in _clean_lines(raw):
            tagged_lines.append((page_num, line))

    # State machine
    current_question: list[str] = []
    current_page: int = 0
    objections: list[str] = []  # normalised labels for current question
    in_question = False
    pending_objection_tail: str = (
        ""  # for multi-line objections like "Asked and\nanswered."
    )

    def _flush() -> None:
        """Emit the current question record if we have one."""
        if not current_question:
            return

        q_text = " ".join(current_question)
        # Clean up double dashes (court reporter notation for interruptions)
        q_text = re.sub(r"\s*--\s*$", "", q_text)
        q_text = q_text.strip()

        if not q_text:
            return

        if objections:
            # Pick the most specific (first non-unspecified) as primary label
            primary = "objection_unspecified"
            for lbl in objections:
                if lbl != "objection_unspecified":
                    primary = lbl
                    break
            all_labels = list(dict.fromkeys(objections))  # dedupe, keep order
        else:
            primary = "none"
            all_labels = ["none"]

        records.append(
            {
                "text": q_text,
                "label": primary,
                "labels": all_labels,
                "source": source_tag,
                "page": current_page,
            }
        )

    for page_num, raw_line in tagged_lines:
        line = _strip_line_numbers(raw_line)

        # Handle multi-line objection continuations (e.g. "Asked and\nanswered.")
        if pending_objection_tail:
            # Check if this line is a plain continuation word (no Q./A./speaker prefix)
            if (
                not _QUESTION_RE.match(raw_line)
                and not _ANSWER_RE.match(raw_line)
                and not _ATTORNEY_SPEECH_RE.match(raw_line)
            ):
                combined = pending_objection_tail + " " + line
                obj_labels = _parse_objection_types(combined)
                objections.extend(obj_labels)
                pending_objection_tail = ""
                continue
            # Not a continuation — flush the incomplete tail as-is
            obj_labels = _parse_objection_types(pending_objection_tail)
            objections.extend(obj_labels)
            pending_objection_tail = ""

        # Skip headers, stage directions, exam markers
        if _STAGE_DIRECTION_RE.match(line):
            continue
        if _EXAM_HEADER_RE.match(line):
            continue

        # Check for question start
        q_match = _QUESTION_RE.match(raw_line)
        if q_match:
            # Flush previous question
            _flush()
            # Start new question
            current_question = [q_match.group(1)]
            current_page = page_num
            objections = []
            in_question = True
            continue

        # Check for objection — two patterns:
        #   "Objection. Vague." / "Objection, form."
        #   "Object to form." / "Object."
        obj_match = _OBJECTION_RE.match(line)
        obj_to_match = _OBJECT_TO_RE.match(line) if not obj_match else None
        if obj_match or obj_to_match:
            tail = (obj_match or obj_to_match).group(1).strip()
            # Check if the tail ends mid-phrase (e.g. "Asked and" without period)
            if tail and not tail.rstrip().endswith("."):
                pending_objection_tail = tail
            else:
                obj_labels = _parse_objection_types(tail)
                objections.extend(obj_labels)
            in_question = False  # objection interrupts question continuation
            continue

        # Check for answer start — ends question accumulation
        if _ANSWER_RE.match(raw_line):
            in_question = False
            continue

        # Check for non-objection attorney speech — ends question
        if _ATTORNEY_SPEECH_RE.match(raw_line):
            in_question = False
            continue

        # Continuation line — append to question if we're in one
        if in_question and current_question:
            current_question.append(line)

    # Flush last question
    _flush()

    return records


def write_jsonl(
    records: list[dict[str, str | int | list[str]]],
    output_path: Path,
) -> None:
    """Write records to a JSONL file (one JSON object per line)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in records:
            # Write flat record (labels list kept for analysis, primary label
            # is the main training target)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def print_summary(records: list[dict[str, str | int | list[str]]]) -> None:
    """Print extraction summary with label distribution and samples."""
    print(f"\n{'=' * 60}")
    print("  EXTRACTION SUMMARY")
    print(f"{'=' * 60}")
    print(f"\n  Total questions extracted: {len(records)}")

    # Label distribution
    label_counts = Counter(r["label"] for r in records)
    print("\n  Label distribution (primary):")
    for label, count in label_counts.most_common():
        pct = 100 * count / len(records)
        print(f"    {label:<25s} {count:>4d}  ({pct:5.1f}%)")

    # Multi-label breakdown
    multi = [r for r in records if len(r["labels"]) > 1]
    if multi:
        print(f"\n  Questions with multiple objection types: {len(multi)}")

    # Objected vs clean
    objected = [r for r in records if r["label"] != "none"]
    print(f"\n  Questions with objections:  {len(objected)}")
    print(f"  Clean questions (no obj):  {len(records) - len(objected)}")

    # Page range
    pages = [r["page"] for r in records if r["page"] > 0]
    if pages:
        print(f"  Page range: {min(pages)} – {max(pages)}")

    # Sample entries
    print(f"\n  {'─' * 56}")
    print("  Sample entries:")
    print(f"  {'─' * 56}")

    # Show up to 3 objected and 2 clean
    shown = 0
    for rec in records:
        if rec["label"] != "none" and shown < 3:
            _print_sample(rec)
            shown += 1
    shown = 0
    for rec in records:
        if rec["label"] == "none" and shown < 2:
            _print_sample(rec)
            shown += 1

    print()


def _print_sample(rec: dict) -> None:
    """Print a single sample record."""
    text = rec["text"]
    if len(text) > 80:
        text = text[:77] + "..."
    print(f"\n    label:  {rec['label']}")
    if len(rec["labels"]) > 1:
        print(f"    all:    {rec['labels']}")
    print(f"    page:   {rec['page']}")
    print(f"    text:   {text}")


def main() -> None:
    """Parse CLI args, extract data, write JSONL, print summary."""
    parser = argparse.ArgumentParser(
        description="Extract DeBERTa training data from deposition transcripts.",
    )
    parser.add_argument(
        "pdf_path",
        nargs="?",
        default=str(
            Path(__file__).resolve().parent.parent
            / "data"
            / "transcripts"
            / "DEPOSITION TRANSCRIPT OF JOSEPH NADEAU.pdf"
        ),
        help="Path to the deposition transcript PDF.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(
            Path(__file__).resolve().parent.parent
            / "data"
            / "training"
            / "depo_objections.jsonl"
        ),
        help="Output JSONL path (default: data/training/depo_objections.jsonl).",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf_path)
    output_path = Path(args.output)

    if not pdf_path.exists():
        print(f"[ERROR] PDF not found: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    print(f"  Input:  {pdf_path}")
    print(f"  Output: {output_path}")

    records = parse_transcript(pdf_path)
    write_jsonl(records, output_path)
    print_summary(records)

    print(f"  Wrote {len(records)} records to {output_path}")


if __name__ == "__main__":
    main()
