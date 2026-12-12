#!/usr/bin/env python3
"""Гигиена рукописи: незакрытые заготовки и «мягкие» формулировки."""
from __future__ import annotations

import sys as _sys
if hasattr(_sys.stdout, 'reconfigure'):
    _sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEX_DIR = ROOT / "paper"

BLOCKERS = [
    (re.compile(r"\\todo\b"), "\\todo"),
    (re.compile(r"\bTODO\b"), "TODO"),
    (re.compile(r"\bFIXME\b"), "FIXME"),
    (re.compile(r"\\placeholder\b"), "\\placeholder"),
]


def main() -> int:
    problems: list[str] = []
    files = sorted(TEX_DIR.glob("**/*.tex"))
    if not files:
        print("Нет .tex файлов — пропуск.")
        return 0
    for path in files:
        lines = path.read_text(encoding="utf-8").splitlines()
        for lineno, line in enumerate(lines, start=1):
            if line.lstrip().startswith("%"):
                continue
            for pattern, name in BLOCKERS:
                if pattern.search(line):
                    problems.append(f"{path.relative_to(ROOT)}:{lineno}: {name}")
    if problems:
        print("НЕЗАКРЫТЫЕ ЗАГОТОВКИ В СТАТЬЕ:")
        for p in problems:
            print("  " + p)
        return 1
    print(f"OK: {len(files)} .tex файлов без TODO/FIXME-заготовок.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
