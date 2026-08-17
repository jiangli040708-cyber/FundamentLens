from pathlib import Path
from typing import List

from .base import FilingLoader
from ..models import Document


class LocalTextLoader(FilingLoader):
    """Read every .txt/.md file in a directory. Zero-dependency, for the first smoke test."""
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)

    def load(self, source: str = "") -> List[Document]:
        docs = []
        files = sorted(self.data_dir.glob("*.txt"))
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                docs.append(Document(
                    text=text,
                    meta={"id": path.stem, "source_file": str(path)},
                ))
        return docs


class SecEdgarLoader(FilingLoader):
    """(Optional) Download a ticker's latest 10-K via edgartools.

    NOTE: not verified against your installed version — check the edgartools
    docs for the exact call. For a dependency-free start, use LocalTextLoader
    + scripts/download_10k.py instead.
    """
    def __init__(self, user_agent_email: str = ""):
        self.email = user_agent_email

    def load(self, ticker: str) -> List[Document]:
        from edgar import Company
        if self.email:
            from edgar import set_identity
            set_identity(self.email)
        filing = Company(ticker).get_filings(form="10-K").latest(1)
        text = filing.text()
        return [Document(text=text, meta={"id": ticker, "ticker": ticker, "form": "10-K"})]
