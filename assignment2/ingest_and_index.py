import argparse
import json
import os
import re
import time
from pathlib import Path

import faiss
import numpy as np
import pymupdf
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
PAPERS_DIR = ROOT / "papers"
INDEX_ROOT = ROOT / "assignment2" / "index"

PAPER_SPECS = [
    ("Pair1A.pdf", "dahal-pair1", "A", "Growth in a Time of Debt"),
    (
        "Pair1B.pdf",
        "dahal-pair1",
        "B",
        "Does high public debt consistently stifle economic growth? A critique of Reinhart and Rogoff",
    ),
    ("Pair2A.pdf", "dahal-pair2", "A", "A galaxy lacking dark matter"),
    (
        "Pair2B.pdf",
        "dahal-pair2",
        "B",
        "A distance of 13 Mpc resolves the claimed anomalies of the galaxy lacking dark matter",
    ),
    (
        "Pair3A.pdf",
        "dahal-pair3",
        "A",
        "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift",
    ),
    (
        "Pair3B.pdf",
        "dahal-pair3",
        "B",
        "How Does Batch Normalization Help Optimization?",
    ),
]

NAMED_HEADING_RE = re.compile(
    r"^(abstract|introduction|background|related work|methods|methodology|"
    r"materials and methods|data(?: and methods)?|empirical (?:results|analysis)|"
    r"results|discussion|conclusions?|summary|acknowledg(?:e)?ments|"
    r"references|bibliography|appendix(?: [A-Z0-9])?|extended data.*)$",
    re.IGNORECASE,
)
ROMAN_HEADING_RE = re.compile(r"^[IVX]{1,4}\.\s+[A-Z][A-Za-z0-9\s\-:,()/]+$")
ARABIC_HEADING_RE = re.compile(
    r"^(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-Z][A-Za-z0-9\s\-:,()/]+)$"
)
UNIT_WORDS = {
    "mpc", "kpc", "pc", "ghz", "mhz", "km", "cm", "mm", "myr", "gyr",
    "yr", "years", "year", "per", "percent", "solar", "iu", "mg",
}
CLAUSE_WORDS = {
    "was", "were", "been", "had", "already", "executed", "catalogued",
    "because", "however", "therefore", "although", "respectively",
}
DANGLING_END_WORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for",
    "by", "with", "from", "and", "or", "as", "that", "which",
}
TABLE_FIG_RE = re.compile(
    r"\b((?:Extended Data )?(?:Table|Figure|Fig\.)\s+\d+[a-zA-Z]?)\b"
)


def load_env_key() -> None:
    env_file = ROOT / ".env"
    if not os.getenv("GEMINI_API_KEY") and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                os.environ["GEMINI_API_KEY"] = (
                    line.split("=", 1)[1].strip().strip('"').strip("'")
                )


def is_section_heading(line: str) -> bool:
    if len(line) < 3 or len(line) > 85:
        return False
    if line.endswith((".", ",", ";", ":")) or re.search(r"[=<>±×%]", line):
        return False
    words = line.split()
    if len(words) > 10:
        return False
    if NAMED_HEADING_RE.match(line):
        return line[0].isupper()
    if ROMAN_HEADING_RE.match(line):
        return True
    m = ARABIC_HEADING_RE.match(line)
    if m:
        if len(words) > 8:
            return False
        lower_words = [w.strip(".,:;()").lower() for w in words[1:]]
        if any(w in CLAUSE_WORDS for w in lower_words):
            return False
        if lower_words and lower_words[-1] in DANGLING_END_WORDS:
            return False
        top_num = int(m.group(1).split(".")[0])
        first_word = m.group(2).split()[0].lower().strip(":,()")
        if 1 <= top_num <= 15 and first_word not in UNIT_WORDS:
            return True
    return False


def is_references_section(section: str) -> bool:
    s = section.strip().lower()
    return s.startswith("references") or s.startswith("bibliography")


def clean_text(text: str) -> str:
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_elements(text: str) -> list[str]:
    seen: list[str] = []
    for match in TABLE_FIG_RE.findall(text):
        norm = match.replace("Fig.", "Figure")
        norm = re.sub(r"\s+", " ", norm).strip()
        if norm not in seen:
            seen.append(norm)
        if len(seen) >= 8:
            break
    return seen


def extract_sections(pdf_path: Path) -> list[dict]:
    doc = pymupdf.open(pdf_path)
    sections: list[dict] = []
    current_section = "Title / Front Matter"
    current_lines: list[tuple[int, str]] = []

    def flush() -> None:
        if not current_lines or is_references_section(current_section):
            return
        pages = [p for p, _ in current_lines if p > 0]
        raw = "\n".join(line for _, line in current_lines)
        cleaned = clean_text(raw)
        if cleaned:
            sections.append(
                {
                    "section": current_section,
                    "page_start": min(pages) if pages else 1,
                    "page_end": max(pages) if pages else 1,
                    "text": cleaned,
                }
            )

    for page_idx, page in enumerate(doc, start=1):
        page_lines = page.get_text("text").splitlines()
        i = 0
        while i < len(page_lines):
            line = page_lines[i].strip()
            if not line:
                if current_lines and current_lines[-1][1] != "":
                    current_lines.append((page_idx, ""))
                i += 1
                continue
            if is_section_heading(line):
                heading = line
                last_word = heading.split()[-1].strip(".,:;()").lower()
                if last_word in DANGLING_END_WORDS and i + 1 < len(page_lines):
                    nxt = page_lines[i + 1].strip()
                    if (
                        nxt
                        and len(nxt.split()) <= 8
                        and nxt[0].isupper()
                        and not nxt.endswith((".", ",", ";", ":"))
                        and not is_section_heading(nxt)
                    ):
                        heading = f"{heading} {nxt}"
                        i += 1
                flush()
                current_section = re.sub(r"\s+", " ", heading).strip()
                current_lines = []
            else:
                current_lines.append((page_idx, line))
            i += 1

    flush()
    doc.close()
    return sections


def split_text_window(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= chunk_size:
        return [text] if text else []
    chunks = []
    start = 0
    step = max(chunk_size - overlap, 1)
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + int(chunk_size * 0.6), end)
            if boundary != -1:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        next_start = end - overlap
        start = next_start if next_start > start else start + step
    return chunks


def build_chunks_for_paper(
    spec: tuple[str, str, str, str],
    mode: str,
    chunk_size: int,
    overlap: int,
) -> tuple[list[dict], list[str]]:
    filename, pair_id, paper_label, title = spec
    pdf_path = PAPERS_DIR / filename
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")

    sections = extract_sections(pdf_path)
    section_names = [s["section"] for s in sections]
    chunks: list[dict] = []

    if mode == "section":
        for sec in sections:
            for piece in split_text_window(sec["text"], chunk_size, overlap):
                if len(piece) < 80:
                    continue
                chunks.append(
                    {
                        "pair_id": pair_id,
                        "paper": paper_label,
                        "title": title,
                        "source_file": filename,
                        "section": sec["section"],
                        "page_start": sec["page_start"],
                        "page_end": sec["page_end"],
                        "elements": extract_elements(piece),
                        "text": piece,
                    }
                )
    else:
        full_parts: list[str] = []
        spans: list[tuple[int, int, str, int, int]] = []
        cursor = 0
        for sec in sections:
            block = re.sub(r"\s+", " ", sec["text"]).strip()
            if not block:
                continue
            spans.append(
                (cursor, cursor + len(block), sec["section"], sec["page_start"], sec["page_end"])
            )
            full_parts.append(block)
            cursor += len(block) + 1
        full_text = " ".join(full_parts)

        start = 0
        while start < len(full_text):
            end = min(start + chunk_size, len(full_text))
            if end < len(full_text):
                boundary = full_text.rfind(" ", start + int(chunk_size * 0.6), end)
                if boundary != -1:
                    end = boundary
            piece = full_text[start:end].strip()
            if len(piece) >= 80:
                mid = (start + end) // 2
                sec_name, p_start, p_end = "Body", 1, 1
                for s0, s1, name, ps, pe in spans:
                    if s0 <= mid <= s1:
                        sec_name, p_start, p_end = name, ps, pe
                        break
                chunks.append(
                    {
                        "pair_id": pair_id,
                        "paper": paper_label,
                        "title": title,
                        "source_file": filename,
                        "section": sec_name,
                        "page_start": p_start,
                        "page_end": p_end,
                        "elements": extract_elements(piece),
                        "text": piece,
                    }
                )
            if end >= len(full_text):
                break
            start = max(end - overlap, start + 1)

    return chunks, section_names


def embed_texts(
    client: genai.Client,
    texts: list[str],
    embed_model: str,
    batch_size: int = 80,
) -> np.ndarray:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(6):
            try:
                response = client.models.embed_content(
                    model=embed_model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
                )
                break
            except Exception as err:
                msg = str(err)
                if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
                    raise
                if attempt == 5:
                    raise
                match = re.search(r"retry in\s+([\d.]+)s", msg, re.IGNORECASE)
                wait_s = max(float(match.group(1)) + 5.0, 15.0) if match else 65.0
                print(f"  Rate limit hit (429). Waiting {wait_s:.0f}s before retrying...")
                time.sleep(wait_s)

        for emb in response.embeddings:
            vectors.append(emb.values)
        done = min(i + batch_size, len(texts))
        print(f"  Embedded {done}/{len(texts)} chunks...")
        if done < len(texts):
            print("  Waiting 65s to stay under the 100 requests/min Free Tier limit...")
            time.sleep(65.0)

    matrix = np.array(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    return matrix


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest, chunk, embed, and index all 6 PDFs."
    )
    parser.add_argument(
        "--mode",
        choices=["fixed", "section"],
        default="fixed",
        help="Chunking strategy: 'fixed' (baseline) or 'section' (section-aware).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1200,
        help="Max chunk size in characters (default: 1200).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=200,
        help="Character overlap between adjacent chunks (default: 200).",
    )
    parser.add_argument(
        "--embed-model",
        default=os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
        help="Gemini embedding model name (default: gemini-embedding-001).",
    )
    args = parser.parse_args()

    load_env_key()
    if not os.getenv("GEMINI_API_KEY"):
        raise EnvironmentError("GEMINI_API_KEY is not set in environment or .env.")

    all_chunks: list[dict] = []
    print(
        f"Extracting and chunking PDFs (mode={args.mode}, size={args.chunk_size}, overlap={args.overlap}):"
    )
    for spec in PAPER_SPECS:
        chunks, sec_names = build_chunks_for_paper(
            spec, args.mode, args.chunk_size, args.overlap
        )
        all_chunks.extend(chunks)
        preview = ", ".join(sec_names[:5]) + (" ..." if len(sec_names) > 5 else "")
        print(
            f"  [OK] {spec[0]} -> {len(chunks)} chunks | sections ({len(sec_names)}): {preview}"
        )

    print(f"\nTotal chunks to embed: {len(all_chunks)} using {args.embed_model}")
    client = genai.Client()
    matrix = embed_texts(client, [c["text"] for c in all_chunks], args.embed_model)

    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)

    out_dir = INDEX_ROOT / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "chunks.index"))

    meta_payload = {
        "mode": args.mode,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "embed_model": args.embed_model,
        "total_chunks": len(all_chunks),
        "chunks": all_chunks,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(meta_payload, indent=2), encoding="utf-8"
    )
    print(f"\nSaved FAISS index and metadata to {out_dir}")


if __name__ == "__main__":
    main()