"""
Settings for the LangChain version of the Ireland tourism assistant.

Everything that is a path or a model name lives here, so the other files
never hard-code them. Change a value here and every stage picks it up.
"""
from pathlib import Path

# The repository root (one folder above this file).
REPO_ROOT = Path(__file__).resolve().parent.parent

# ── Where the data lives ─────────────────────────────────────────
# Put ALL the PDFs in <repo>/data/ (they are not committed to Git).
DATA_DIR = REPO_ROOT / "data"

# Each PDF gets a "doc_type". WHY: the files are very different (an
# article, a slide deck, a brochure, a hotel table, a saved web page),
# so later stages can treat each type the way that suits it.
PDF_FILES = {
    "Wikivoyage_Ireland.pdf": "wikivoyage_article",
    "ireland1.pdf": "slide_deck",
    "ireland2.pdf": "tour_brochure",
    "ireland3.pdf": "hotel_register",   # a table: one row per hotel
    "ireland4.pdf": "city_guide",
    "ireland5.pdf": "hotel_reviews_webpage",
}

ATTRACTIONS_CSV = REPO_ROOT / "Attractions.csv"
EVENTS_CSV = REPO_ROOT / "Events.csv"
