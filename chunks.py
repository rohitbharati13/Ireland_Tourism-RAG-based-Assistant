import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize
from data_loader import load_all_data, load_pdf


nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Section names from Wikivoyage PDF
SECTION_HEADERS = [                            # This is a list of section headers that are used to identify different sections in the Wikivoyage PDF for Ireland. Each header represents a specific topic or category related to tourism in Ireland. The headers are used to split the PDF text into meaningful sections, which can then be further processed into smaller chunks for analysis or retrieval.
    "Understand", "History", "Climate", "Get in",
    "Get around", "See", "Do", "Food", "Drinks", "Sleep"
]

# ── Split PDF text into sections ───
def split_into_sections(text):
    import re
    pattern = r"(" + "|".join(re.escape(h) for h in SECTION_HEADERS) + r")"      # This line of code is creating a regular expression pattern that matches any of the section headers defined in the SECTION_HEADERS list. The re.escape() function is used to escape any special characters in the headers, ensuring that they are treated as literal strings in the regex pattern. The resulting pattern is a string that can be used to split the PDF text into sections based on these headers.
    parts = re.split(pattern, text)

    sections = {}
    current = "Introduction"
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if part in SECTION_HEADERS:
            current = part
        else:
            sections[current] = sections.get(current, "") + " " + part
    return sections

# ── Split each section into small chunks ─────────────────────────
def make_chunks(sections, max_words=140):
    rows = []
    for section, text in sections.items():
        sentences = sent_tokenize(text)
        current = []
        word_count = 0

        for sentence in sentences:
            words = len(sentence.split())
            if word_count + words > max_words and current:
                rows.append({"section": section, "text": " ".join(current)})
                current = [sentence]
                word_count = words
            else:
                current.append(sentence)
                word_count += words

        if current:
            rows.append({"section": section, "text": " ".join(current)})

    return pd.DataFrame(rows)

# ── Convert CSV rows to text ──────────────────────────────────────
def build_all_chunks():
    attractions, events, stops, routes, niah = load_all_data()
    pdf_text = load_pdf()
    sections = split_into_sections(pdf_text)

    # Wiki chunks
    wiki_df = make_chunks(sections)
    wiki_df["source"] = "WikiVoyage"
    wiki_df["doc_id"] = [f"wiki_{i}" for i in range(len(wiki_df))]

    # Attraction chunks
    att_df = pd.DataFrame({
        "doc_id":  [f"attraction_{i}" for i in range(len(attractions))],
        "section": "See",
        "source":  "Attractions",
        "text":    attractions.apply(lambda r: f"Attraction: {r.get('Name','')} | County: {r.get('County','')}", axis=1)
    })

    # Event chunks
    evt_df = pd.DataFrame({
        "doc_id":  [f"event_{i}" for i in range(len(events))],
        "section": "Do",
        "source":  "Events",
        "text":    events.apply(lambda r: f"Event: {r.get('Name','')} | Type: {r.get('Event Type','')}", axis=1)
    })

    # Combine everything
    combined = pd.concat(
        [wiki_df[["doc_id","section","source","text"]],
         att_df, evt_df],
        ignore_index=True
    )
    combined = combined.dropna(subset=["text"]).drop_duplicates(subset=["text"])

    print(f"✅ Total chunks built: {len(combined)}")
    return combined

