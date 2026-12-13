"""
STAGE 1 — LOADING
=================

Goal: turn every source (PDFs and CSVs) into a list of LangChain
`Document` objects.

What is a Document?
    A tiny object with two parts:
      • page_content – the text we will search and show to the LLM
      • metadata     – a dict of facts ABOUT the text, e.g.
                       {"source": "ireland4.pdf", "page": 12}

WHY Documents instead of one long string (the old data_loader.py)?
    1. Every later LangChain block (splitters, vector stores, retrievers)
       takes and returns Documents, so the stages plug together.
    2. Metadata travels with the text through every stage, so the app
       can later say "this answer came from ireland4.pdf, page 12".
    3. Each file stays separate, so we can clean each kind differently.

WHY we use pdfplumber + pandas directly instead of LangChain's
PDFPlumberLoader / CSVLoader:
    Those loaders live in `langchain-community`, which LangChain has
    announced it is winding down. Building the Documents ourselves takes
    only a few lines, uses the stable `langchain-core` package, and shows
    you exactly what a loader does.

Run this file on its own to check the loading:
    python -m langchain_rag.loaders
"""
import re

import pandas as pd
import pdfplumber
from langchain_core.documents import Document

from langchain_rag.config import ATTRACTIONS_CSV, DATA_DIR, EVENTS_CSV, PDF_FILES


# ── Cleaning ─────────────────────────────────────────────────────
# Same idea as your old regex cleaning, applied to ONE page at a time.
def clean_text(text: str) -> str:
    text = re.sub(r"Ireland\s*–\s*Travel guide at Wikivoyage", " ", text)  # page header
    text = re.sub(r"\d{1,2}/\d{1,2}/\d{2,4},? \d{1,2}:\d{2}( [AP]M)?", " ", text)  # browser print date
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # links
    # Saved web page (ireland5.pdf): drop its repeated title and menu lines.
    text = re.sub(r".*- Independent\.ie.*\n?", " ", text)
    text = re.sub(r".*News Opinion Bu.*\n?", " ", text)
    text = re.sub(r"\[edit\]", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\d+\]", " ", text)            # footnote numbers like [3]
    # Collapse spaces/tabs but KEEP line breaks. WHY: line breaks show where
    # headings and paragraphs end, which helps the splitter in Stage 2.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


# ── PDFs: one Document per page ──────────────────────────────────
def load_pdf_pages(file_name: str, doc_type: str) -> list[Document]:
    docs = []
    with pdfplumber.open(DATA_DIR / file_name) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            # dedupe_chars(): some PDFs draw bold text twice, which reads as
            # "WWEE WWAANNTT". This removes the duplicate letters.
            text = clean_text(page.dedupe_chars().extract_text() or "")
            # Skip near-empty pages (e.g. slides that are only a picture).
            if len(text) < 30:
                continue
            docs.append(Document(
                page_content=text,
                metadata={"source": file_name, "page": page_number, "doc_type": doc_type},
            ))
    return docs


# ── The hotel register PDF: one Document per hotel ───────────────
# WHY: ireland3.pdf is a TABLE. As plain text its columns run together.
# pdfplumber can read the table cells instead, so each hotel becomes one
# clear sentence-like record, e.g.
#   "Hotel: Seven Oaks Hotel. Rating: 4 Star. Address: Athy Road, Carlow, ..."
def load_hotel_register(file_name: str, doc_type: str) -> list[Document]:
    docs = []
    with pdfplumber.open(DATA_DIR / file_name) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables():
                for row in table:
                    cells = [(c or "").replace("\n", " ").strip() for c in row]
                    if len(cells) < 12 or cells[0] == "Sector" or not cells[2]:
                        continue  # header row or broken row
                    sector, _reg, name, rating, addr1, addr2, town, eircode, county, _owner, rooms, _desc = cells[:12]
                    address = ", ".join(p for p in [addr1, addr2, town, eircode, county] if p)
                    text = (f"{sector}: {name}. Rating: {rating}. Address: {address}. "
                            f"Bedrooms: {rooms}.")
                    docs.append(Document(
                        page_content=text,
                        metadata={"source": file_name, "page": page_number, "doc_type": doc_type,
                                  "name": name, "county": county.replace("Co. ", "")},
                    ))
    return docs


def load_pdfs() -> list[Document]:
    docs = []
    for file_name, doc_type in PDF_FILES.items():
        path = DATA_DIR / file_name
        if not path.exists():
            print(f"⚠️  Missing {path} — skipped")
            continue
        if doc_type == "hotel_register":
            file_docs = load_hotel_register(file_name, doc_type)
        else:
            file_docs = load_pdf_pages(file_name, doc_type)
        print(f"   {file_name:<24} → {len(file_docs):>4} documents")
        docs.extend(file_docs)
    return docs


# ── CSVs: one Document per row ───────────────────────────────────
# WHY we write the text ourselves: the old code kept only the name and
# county/type. Here we keep the useful columns (tags, address, event
# description, dates, price) so questions like "free events in Cork" can
# be answered. Columns we filter on later go into metadata.
def _val(row, col) -> str:
    v = row.get(col)
    return "" if pd.isna(v) else str(v).strip()


def load_attractions() -> list[Document]:
    df = pd.read_csv(ATTRACTIONS_CSV, encoding="utf-8-sig")
    docs = []
    for _, row in df.iterrows():
        name = _val(row, "Name")
        if not name:
            continue
        parts = [f"Attraction: {name}."]
        if _val(row, "Tags"):
            parts.append(f"Type: {_val(row, 'Tags')}.")
        if _val(row, "Address") or _val(row, "County"):
            parts.append(f"Location: {_val(row, 'Address')} County {_val(row, 'County')}.")
        if _val(row, "Url"):
            parts.append(f"Website: {_val(row, 'Url')}")
        docs.append(Document(
            page_content=" ".join(parts),
            metadata={"source": "Attractions.csv", "doc_type": "attraction",
                      "name": name, "county": _val(row, "County")},
        ))
    return docs


def load_events() -> list[Document]:
    df = pd.read_csv(EVENTS_CSV, encoding="utf-8-sig")
    docs = []
    for _, row in df.iterrows():
        name = _val(row, "Name")
        if not name:
            continue
        free = _val(row, "Is Free To Visit") == "Yes"
        price = "Free" if free else (f"€{_val(row, 'Price')}" if _val(row, "Price") else "Paid")
        dates = _val(row, "Start Date")
        if _val(row, "End Date") and _val(row, "End Date") != dates:
            dates += f" to {_val(row, 'End Date')}"
        description = re.sub(r"\s+", " ", _val(row, "Description"))
        description = description.replace(
            "Readers are advised to check with the organiser before relying on the details published here.", "").strip()
        text = (f"Event: {name}. Type: {_val(row, 'Event Type')}. "
                f"Venue: {_val(row, 'Venue Name')}, {_val(row, 'Address')}, County {_val(row, 'County')}. "
                f"Dates: {dates}. Price: {price}. {description}")
        docs.append(Document(
            page_content=text,
            metadata={"source": "Events.csv", "doc_type": "event", "name": name,
                      "county": _val(row, "County"), "is_free": free,
                      "start_date": _val(row, "Start Date")},
        ))
    return docs


# ── Everything ───────────────────────────────────────────────────
def load_all_documents() -> list[Document]:
    print("⏳ Loading PDFs...")
    docs = load_pdfs()
    print("⏳ Loading CSVs...")
    attractions = load_attractions()
    events = load_events()
    print(f"   Attractions.csv          → {len(attractions):>4} documents")
    print(f"   Events.csv               → {len(events):>4} documents")
    docs += attractions + events
    print(f"✅ Total documents: {len(docs)}")
    return docs


if __name__ == "__main__":
    all_docs = load_all_documents()
    # Show one example of each kind so you can see text + metadata.
    seen = set()
    for d in all_docs:
        if d.metadata["doc_type"] in seen:
            continue
        seen.add(d.metadata["doc_type"])
        print("\n────", d.metadata)
        print(d.page_content[:300])
