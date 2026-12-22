"""Integrity + syntax check for the Dual-Task code_release snapshot.

Usage (any Python >= 3.8):  python check_package.py
 1. byte-compiles every *.py in the package (syntax only; nothing is executed),
 2. verifies SHA256SUMS.txt (frozen validation CSVs, Allen provenance, caches, scripts).
Exit code 0 = all good.
"""
import hashlib
import py_compile
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
bad = 0

print("== syntax check ==")
tmp = Path(tempfile.mkdtemp())
pys = sorted(p for p in ROOT.rglob("*.py") if "__pycache__" not in p.parts)
for i, p in enumerate(pys):
    try:
        py_compile.compile(str(p), cfile=str(tmp / f"{i}.pyc"), doraise=True)
    except py_compile.PyCompileError as e:
        bad += 1
        print("FAIL", p.relative_to(ROOT), e.msg)
print(f"{len(pys) - bad}/{len(pys)} scripts compile")

print("== sha256 check ==")
sums = ROOT / "SHA256SUMS.txt"
n = ok = 0
for line in sums.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    h, rel = line.split("  ", 1)
    n += 1
    f = ROOT / rel
    if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == h:
        ok += 1
    else:
        bad += 1
        print("MISMATCH/MISSING", rel)
print(f"{ok}/{n} files match SHA256SUMS.txt")
sys.exit(1 if bad else 0)
