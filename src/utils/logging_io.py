"""Structured JSONL experiment logger, CSV export, and atomic file I/O."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _validate_no_nan(obj: Any, path: str = "root") -> None:
    """Recursively verify that no float value is NaN or Inf before logging."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise ValueError(f"Non-finite numeric value ({obj}) at '{path}' cannot be logged.")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _validate_no_nan(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _validate_no_nan(v, f"{path}[{i}]")


def _to_json_safe(obj: Any) -> Any:
    """Convert numpy/torch scalars and Path objects to JSON-serializable Python types."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    # Handle numpy scalars without importing numpy at module level unless needed
    if hasattr(obj, "item") and callable(obj.item):
        try:
            return obj.item()
        except Exception:
            pass
    return obj


def atomic_write_text(path: Path | str, content: str, encoding: str = "utf-8") -> None:
    """Write text to path atomically via a temporary file in the same directory."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_", suffix=target.suffix)
    try:
        with os.fdopen(fd, "w", encoding=encoding) as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def atomic_write_json(path: Path | str, data: Any, indent: int = 2) -> None:
    """Validate and atomically write JSON."""
    safe = _to_json_safe(data)
    _validate_no_nan(safe)
    atomic_write_text(path, json.dumps(safe, indent=indent, sort_keys=True) + "\n")


def load_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    """Read all records from a JSONL file (returns empty list if missing)."""
    p = Path(path)
    if not p.exists():
        return []
    records: List[Dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def write_summary_csv(path: Path | str, records: Sequence[Dict[str, Any]]) -> None:
    """Flatten scalar fields from JSONL records and write summary CSV atomically."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        atomic_write_text(target, "")
        return

    flat_rows: List[Dict[str, Any]] = []
    fieldnames: List[str] = []
    seen: set[str] = set()

    for rec in records:
        flat: Dict[str, Any] = {}
        for k, v in rec.items():
            if isinstance(v, dict):
                for sk, sv in v.items():
                    if not isinstance(sv, (dict, list)):
                        col = f"{k}.{sk}"
                        flat[col] = sv
                        if col not in seen:
                            seen.add(col)
                            fieldnames.append(col)
            elif not isinstance(v, list):
                flat[k] = v
                if k not in seen:
                    seen.add(k)
                    fieldnames.append(k)
        flat_rows.append(flat)

    fd, tmp_path = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_", suffix=".csv")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in flat_rows:
                writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


class JSONLLogger:
    """Append-only structured JSONL logger with NaN validation and resume-key lookup."""

    def __init__(self, output_dir: Path | str, filename: str = "metrics.jsonl") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.output_dir / filename

    def log(self, record: Dict[str, Any]) -> None:
        safe = _to_json_safe(record)
        _validate_no_nan(safe)
        if "timestamp_utc" not in safe:
            safe["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        line = json.dumps(safe, sort_keys=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def load_all(self) -> List[Dict[str, Any]]:
        return load_jsonl(self.path)

    def completed_keys(self, key_fields: Iterable[str]) -> set[tuple]:
        """Return set of tuples of key_fields already logged for resume support."""
        fields = list(key_fields)
        done: set[tuple] = set()
        for rec in self.load_all():
            done.add(tuple(rec.get(k) for k in fields))
        return done

    def export_summary_csv(self, filename: str = "summary.csv") -> Path:
        records = self.load_all()
        csv_path = self.output_dir / filename
        write_summary_csv(csv_path, records)
        return csv_path
