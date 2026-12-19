"""Our search system as an eval.core.SearchResult source. Runs on a private copy of the database."""
import os
import sqlite3
import tempfile

from app.search import Engine
from eval.core import SearchResult


class OursSearch:
    name = "ours"

    def __init__(self, db_path):
        self.tmp = tempfile.mkdtemp(prefix="evaldb-")
        self.path = os.path.join(self.tmp, "app.db")
        src, dst = sqlite3.connect(db_path), sqlite3.connect(self.path)
        src.backup(dst)
        src.close()
        dst.close()
        self.engine = Engine(self.path)

    def search(self, text) -> SearchResult:
        r = self.engine.search(text, trace_on=False)
        if r["no_match"] or r["clarify"] or not r["results"]:
            return SearchResult.none()
        return SearchResult([c["product_id"] for c in r["results"]])
