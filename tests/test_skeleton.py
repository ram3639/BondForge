"""Skeleton verification tests for Phase P0."""

import ast
import importlib
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src" / "bond_engine"

CORE_MODULES = [
    "models",
    "daycount",
    "calendar",
    "schedule",
    "pricing",
    "yield_solver",
    "risk",
    "curve",
    "batch",
    "elasticity",
    "demo",
]

ALL_MODULES = [*CORE_MODULES, "api"]


def test_all_modules_importable() -> None:
    """Every planned module in bond_engine should import without errors."""
    for mod_name in ALL_MODULES:
        module = importlib.import_module(f"bond_engine.{mod_name}")
        assert module is not None


def test_core_modules_do_not_import_fastapi() -> None:
    """Core modules must never import FastAPI or Starlette."""
    forbidden = {"fastapi", "starlette"}
    for mod_name in CORE_MODULES:
        path = SRC_DIR / f"{mod_name}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in forbidden, f"{mod_name}.py imports {top_pkg}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                assert top_pkg not in forbidden, f"{mod_name}.py imports {top_pkg}"


def test_requirements_pinned_strictly() -> None:
    """Every dependency line in requirements.txt must be pinned with ==."""
    req_path = ROOT_DIR / "requirements.txt"
    lines = [
        line.strip()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(lines) > 0
    for line in lines:
        assert "==" in line, f"Unpinned dependency: {line}"


def test_required_repo_files_exist() -> None:
    """Required top-level repository files from PRD Section 7 should exist."""
    expected = [
        "README.md",
        "SUBMISSION.md",
        "Dockerfile",
        "Makefile",
        "requirements.txt",
        "data/sample_bonds.json",
        "benchmarks/bench_batch.py",
    ]
    for rel_path in expected:
        assert (ROOT_DIR / rel_path).exists(), f"Missing expected file: {rel_path}"
