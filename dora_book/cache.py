from __future__ import annotations

import hashlib
import json
from pathlib import Path


class FileCache:
    def __init__(self, base_dir: str | Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, namespace: str, key: str, suffix: str) -> Path:
        digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
        directory = self.base_dir / namespace
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{digest}{suffix}"

    def read_text(self, namespace: str, key: str) -> tuple[str | None, Path]:
        path = self._path(namespace, key, ".txt")
        if path.exists():
            return path.read_text(encoding="utf-8"), path
        return None, path

    def write_text(self, namespace: str, key: str, value: str) -> Path:
        path = self._path(namespace, key, ".txt")
        path.write_text(value, encoding="utf-8")
        return path

    def read_json(self, namespace: str, key: str) -> tuple[dict | list | None, Path]:
        path = self._path(namespace, key, ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")), path
        return None, path

    def write_json(self, namespace: str, key: str, value: dict | list) -> Path:
        path = self._path(namespace, key, ".json")
        path.write_text(
            json.dumps(value, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path
