"""Simple CSV/JSON experiment logger."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

from utils.io import ensure_dir


class CSVLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        ensure_dir(self.path.parent)
        self._header_written = self.path.exists() and self.path.stat().st_size > 0

    def log(self, row: Dict) -> None:
        with open(self.path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._header_written:
                writer.writeheader()
                self._header_written = True
            writer.writerow(row)
