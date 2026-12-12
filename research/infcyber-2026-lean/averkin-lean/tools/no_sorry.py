#!/usr/bin/env python3
"""Запрет незавершённых доказательств.

Любой `sorry`, `admit`, локальный `axiom` или `@[implemented_by]` в исходниках
означает, что утверждение статьи НЕ проверено. Скрипт завершается с кодом 1.

Исключения задаются в ALLOWED (имя файла -> список номеров строк) только
осознанно и с комментарием.
"""
from __future__ import annotations

import sys as _sys
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED: dict[str, set[int]] = {}
SKIP_DIRS = {".lake", ".git", "build", ".verify"}

PATTERNS = [
    (re.compile(r"\bsorry\b"), "sorry"),
    (re.compile(r"\badmit\b"), "admit"),
    (re.compile(r"^\s*axiom\b", re.MULTILINE), "axiom"),
    (re.compile(r"@\[implemented_by"), "implemented_by"),
]


def lean_files() -> list[Path]:
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if name.endswith(".lean"):
                found.append(Path(dirpath) / name)
    return sorted(found)


def main() -> int:
    problems: list[str] = []
    files = lean_files()
    for path in files:
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if stripped.startswith("--"):
                continue
            for pattern, name in PATTERNS:
                if pattern.search(line):
                    if lineno in ALLOWED.get(path.name, set()):
                        continue
                    problems.append(f"{path.relative_to(ROOT)}:{lineno}: найден `{name}`")
    if problems:
        print("НЕПРОВЕРЕННЫЕ ДОКАЗАТЕЛЬСТВА:")
        for p in problems:
            print("  " + p)
        print(f"\nИтого: {len(problems)}. Статья не может быть собрана.")
        return 1
    print(f"OK: {len(files)} файлов Lean, ни одного sorry/admit/axiom.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
