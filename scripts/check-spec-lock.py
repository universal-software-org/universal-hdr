#!/usr/bin/env python3
"""Canonical guardrail checker for formal verification specs and proofs.

Supports both:
  1. SHA-256 spec-lock verification & updates (CI-enforced, works in clean checkouts)
  2. Proof-bypass token scanning (sorry, admit, Admitted, axiom, no_check, assume)
  3. Optional git dirty-tree check (--locked) for local pre-commit workflows

Usage:
  # Verify committed SHA-256 spec.lock + scan locked spec files for bypass tokens:
  python3 check_spec.py --lock-file formal/spec.lock

  # Also require the lock to list an exact set of files:
  python3 check_spec.py --lock-file formal/spec.lock --expect formal/a.qnt --expect formal/SPEC.md

  # Update spec.lock after human review (refuses to lock files with bypass tokens):
  python3 check_spec.py --lock-file formal/spec.lock --update formal/SPEC.md formal/a.qnt

  # Standalone scan of arbitrary proof/spec files (+ optional git dirty check):
  python3 check_spec.py formal/a.qnt formal/lean/Proof.lean --locked formal/a.qnt
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

BYPASS_PATTERN = re.compile(r"\b(sorry|admit|Admitted|axiom|no_check|assume)\b")

# File extensions that are prose/config (hashed in spec.lock, not scanned for proof bypasses).
NON_CODE_EXTENSIONS = {".md", ".txt", ".json", ".lock", ".cfg", ".toml", ".yaml", ".yml"}

# Block comment patterns (non-greedy, multiline).
BLOCK_COMMENT_PATTERNS = (
    re.compile(r"\(\*.*?\*\)", re.DOTALL),  # TLA+, Coq
    re.compile(r"/-.*?-/", re.DOTALL),      # Lean 4
    re.compile(r"/\*.*?\*/", re.DOTALL),    # Rust, Dafny, C-like
)

LINE_COMMENT_MARKERS = ("//", "--", r"\*", "#")


def _strip_comments_preserving_lines(content: str) -> list[str]:
    """Strip block and line comments while preserving 1-based line numbers."""
    text = content
    for pat in BLOCK_COMMENT_PATTERNS:
        text = pat.sub(lambda m: "\n" * m.group(0).count("\n"), text)

    cleaned: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line
        earliest = len(line)
        for marker in LINE_COMMENT_MARKERS:
            idx = line.find(marker)
            if idx != -1 and idx < earliest:
                earliest = idx
        cleaned.append(line[:earliest])
    return cleaned


def scan_content(filename: str, content: str) -> list[str]:
    """Return human-readable findings for proof-bypass tokens in content."""
    if Path(filename).suffix.lower() in NON_CODE_EXTENSIONS:
        return []
    findings: list[str] = []
    for lineno, line in enumerate(_strip_comments_preserving_lines(content), start=1):
        if not line.strip():
            continue
        for match in BYPASS_PATTERN.finditer(line):
            findings.append(f"{filename}:{lineno}: forbidden token '{match.group(1)}'")
    return findings


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_locked_paths(locked: list[str]) -> list[str]:
    """Return findings if any locked spec path has uncommitted git changes."""
    if not locked:
        return []
    res = subprocess.run(
        ["git", "status", "--porcelain", "--", *locked],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return [f"git status failed: {res.stderr.strip()}"]
    findings: list[str] = []
    for line in res.stdout.splitlines():
        if line.strip():
            findings.append(f"locked spec modified: {line.strip()}")
    return findings


def update_lock_file(root: Path, lock_path: Path, rel_paths: list[str]) -> list[str]:
    """Validate and write SHA-256 digests for rel_paths into lock_path."""
    if not rel_paths:
        return ["--update requires at least one spec file path"]
    normalized = sorted(dict.fromkeys(Path(p).as_posix() for p in rel_paths))
    findings: list[str] = []
    lines: list[str] = []
    for rel in normalized:
        full = root / rel
        if not full.is_file():
            findings.append(f"missing spec file: {rel}")
            continue
        findings.extend(scan_content(rel, full.read_text(encoding="utf-8")))
        lines.append(f"{sha256_file(full)}  {rel}\n")
    if findings:
        return findings
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text("".join(lines), encoding="utf-8")
    return []


def verify_lock_file(root: Path, lock_path: Path, expected: list[str]) -> list[str]:
    """Verify every SHA-256 entry in lock_path and scan locked spec files for bypasses."""
    findings: list[str] = []
    try:
        raw_lines = [ln for ln in lock_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except OSError as err:
        return [f"cannot read lock file {lock_path}: {err}"]

    if not raw_lines:
        return [f"lock file is empty: {lock_path}"]

    entries: list[tuple[str, str]] = []
    for lineno, line in enumerate(raw_lines, start=1):
        parts = line.split("  ", 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            findings.append(f"{lock_path}:{lineno}: malformed lock entry '{line}'")
            continue
        entries.append((parts[0], parts[1]))

    paths_in_lock = [p for _, p in entries]
    if len(paths_in_lock) != len(set(paths_in_lock)):
        findings.append(f"{lock_path}: contains duplicate file entries")

    if expected:
        norm_expected = sorted(dict.fromkeys(Path(p).as_posix() for p in expected))
        if sorted(paths_in_lock) != norm_expected:
            findings.append(
                f"{lock_path}: locked file list {sorted(paths_in_lock)} does not match expected {norm_expected}"
            )

    for digest, rel in entries:
        full = root / rel
        if not full.is_file():
            findings.append(f"missing locked spec file: {rel}")
            continue
        actual = sha256_file(full)
        if actual != digest:
            findings.append(
                f"locked spec changed since review: {rel} (expected {digest[:12]}..., got {actual[:12]}...)"
            )
        findings.extend(scan_content(rel, full.read_text(encoding="utf-8")))

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Spec/proof files to scan (or lock with --update)")
    parser.add_argument("--root", default=".", help="Repository root for resolving paths in --lock-file")
    parser.add_argument("--lock-file", help="Path to SHA-256 spec.lock file (relative to --root or absolute)")
    parser.add_argument(
        "--expect",
        action="append",
        default=[],
        help="Require --lock-file to list exactly these relative paths (repeatable)",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Record SHA-256 hashes of positional paths into --lock-file (human-approved only)",
    )
    parser.add_argument(
        "--locked",
        action="append",
        default=[],
        help="Spec file/dir that must not be modified in git working tree",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    all_findings: list[str] = []

    if args.lock_file:
        lock_path = Path(args.lock_file)
        if not lock_path.is_absolute():
            lock_path = root / lock_path
        if args.update:
            all_findings.extend(update_lock_file(root, lock_path, args.paths))
            if not all_findings:
                print(f"OK: locked {len(args.paths)} spec file(s) in {lock_path.relative_to(root)}")
                return 0
        else:
            all_findings.extend(verify_lock_file(root, lock_path, args.expect))
    elif args.update:
        all_findings.append("--update requires --lock-file")

    if not args.update:
        for raw_path in args.paths:
            path = Path(raw_path)
            if not path.is_absolute():
                path = root / path
            if path.is_file():
                all_findings.extend(scan_content(raw_path, path.read_text(encoding="utf-8")))
            else:
                all_findings.append(f"file not found: {raw_path}")

    all_findings.extend(check_locked_paths(args.locked))

    if all_findings:
        for item in all_findings:
            print(f"FAIL: {item}", file=sys.stderr)
        if args.lock_file and not args.update:
            print(
                "Report spec drift as a finding; never edit a locked spec to pass. "
                "After human review, update the lock with --update.",
                file=sys.stderr,
            )
        return 1

    print("OK: spec lock and proof-bypass checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
