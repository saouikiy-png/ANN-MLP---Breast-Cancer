"""Tests du garde-fou SHA-256 de la Phase 8 (sans jamais charger le vrai jeu de test)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.exp_part_f import run_part_f, verify_test_guard


def test_guard_blocks_on_modified_declaration(tmp_path: Path) -> None:
    decl = tmp_path / "decl.json"
    decl_sha = tmp_path / "decl.sha256"
    access_log = tmp_path / "access_log.json"

    decl.write_text('{"version": "1.1", "file_sha256": {}}', encoding="utf-8")
    decl_sha.write_text(hashlib.sha256(decl.read_bytes()).hexdigest(), encoding="utf-8")

    # Modification non autorisée de la déclaration
    decl.write_text('{"version": "1.2", "file_sha256": {}}', encoding="utf-8")

    with pytest.raises(RuntimeError, match="hash de decl.json modifié"):
        verify_test_guard(
            allow_rerun=False,
            decl_path=decl,
            decl_sha_path=decl_sha,
            access_log_path=access_log,
            project_root=tmp_path,
        )


def test_guard_blocks_on_modified_watched_file(tmp_path: Path) -> None:
    src_file = tmp_path / "dummy.py"
    src_file.write_text("x = 1\n", encoding="utf-8")
    h = hashlib.sha256(src_file.read_bytes()).hexdigest()

    decl = tmp_path / "decl.json"
    decl.write_text(json.dumps({"file_sha256": {"dummy.py": h}}), encoding="utf-8")
    decl_sha = tmp_path / "decl.sha256"
    decl_sha.write_text(hashlib.sha256(decl.read_bytes()).hexdigest(), encoding="utf-8")
    access_log = tmp_path / "access_log.json"

    # Modification d'un fichier surveillé
    src_file.write_text("x = 2\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="dummy.py modifié"):
        verify_test_guard(
            allow_rerun=False,
            decl_path=decl,
            decl_sha_path=decl_sha,
            access_log_path=access_log,
            project_root=tmp_path,
        )


def test_guard_refuses_second_run_without_allow_rerun(tmp_path: Path) -> None:
    decl = tmp_path / "decl.json"
    decl.write_text('{"file_sha256": {}}', encoding="utf-8")
    decl_sha = tmp_path / "decl.sha256"
    decl_sha.write_text(hashlib.sha256(decl.read_bytes()).hexdigest(), encoding="utf-8")
    access_log = tmp_path / "access_log.json"
    access_log.write_text('{"split": "test"}', encoding="utf-8")

    with pytest.raises(RuntimeError, match="existe déjà"):
        verify_test_guard(
            allow_rerun=False,
            decl_path=decl,
            decl_sha_path=decl_sha,
            access_log_path=access_log,
            project_root=tmp_path,
        )

    # Avec allow_rerun=True, le garde-fou passe
    sha = verify_test_guard(
        allow_rerun=True,
        decl_path=decl,
        decl_sha_path=decl_sha,
        access_log_path=access_log,
        project_root=tmp_path,
    )
    assert len(sha) == 64


def test_run_part_f_aborts_before_loading_data_on_guard_failure(monkeypatch, tmp_path: Path) -> None:
    called = False

    def _forbidden_loader():
        nonlocal called
        called = True
        raise AssertionError("Le chargeur de données ne doit pas être appelé si le garde-fou échoue.")

    monkeypatch.setattr("src.exp_part_f.DECL_PATH", tmp_path / "missing.json")
    with pytest.raises(RuntimeError):
        run_part_f(split="test", data_loader=_forbidden_loader)
    assert called is False
