"""Append-only RSI experiment ledger and atomic best_known_config.json keep/rollback store."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any


class RsiLedger:
    def __init__(self, ledger_path: Path, best_config_path: Path) -> None:
        self.ledger_path = Path(ledger_path)
        self.best_config_path = Path(best_config_path)

    def read_history(self) -> list[dict[str, Any]]:
        if not self.ledger_path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entries.append(json.loads(line))
        return entries

    def append(self, record: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(), **record}
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def load_best_config(self) -> dict[str, Any]:
        if not self.best_config_path.is_file():
            return {}
        return json.loads(self.best_config_path.read_text(encoding="utf-8"))

    def save_best_config(self, config: dict[str, Any]) -> None:
        self.best_config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.best_config_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.best_config_path)

    def rollback_to_previous_best(self) -> dict[str, Any]:
        """Restores the last committed config from ledger history (or current best)."""
        history = self.read_history()
        for rec in reversed(history):
            if rec.get("decision") == "improved" and isinstance(rec.get("previous_config"), dict):
                self.save_best_config(rec["previous_config"])
                self.append({"action": "rollback", "restored_config": rec["previous_config"]})
                return rec["previous_config"]
        current = self.load_best_config()
        self.append({"action": "rollback", "restored_config": current})
        return current
