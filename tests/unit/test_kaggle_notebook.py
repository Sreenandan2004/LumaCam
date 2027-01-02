"""
Kaggle Training Notebook Tests
==============================
1. Checkpoint discovery for chained sessions (find_resume_checkpoint).
2. Every code cell is valid Python, so a typo cannot waste a queued GPU session.
"""

import json
from pathlib import Path

import pytest

from model.train import find_resume_checkpoint

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "train_lumacam_kaggle.ipynb"


def _touch(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).touch()


def test_fresh_start_when_nothing_to_resume(tmp_path):
    assert find_resume_checkpoint([tmp_path, tmp_path / "missing"]) is None


def test_first_directory_wins(tmp_path):
    _touch(tmp_path / "local", "lumacam_latest.pt", "lumacam_best.pt")
    _touch(tmp_path / "input" / "prev", "lumacam_latest.pt", "lumacam_best.pt")
    found = find_resume_checkpoint([tmp_path / "local", tmp_path / "input"])
    assert found == tmp_path / "local" / "lumacam_latest.pt"


def test_missing_best_checkpoint_is_an_error(tmp_path):
    _touch(tmp_path, "lumacam_latest.pt")
    with pytest.raises(FileNotFoundError, match="lumacam_best.pt"):
        find_resume_checkpoint([tmp_path])


def test_ambiguous_checkpoints_are_an_error(tmp_path):
    for name in ("a", "b"):
        _touch(tmp_path / name, "lumacam_latest.pt", "lumacam_best.pt")
    with pytest.raises(ValueError, match="only one"):
        find_resume_checkpoint([tmp_path])


def test_notebook_code_cells_compile():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    for index, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            # Shell lines ("!git ...") are notebook syntax, not Python
            lines = [
                line[: len(line) - len(line.lstrip())] + "pass\n" if line.lstrip().startswith("!") else line
                for line in cell["source"]
            ]
            compile("".join(lines), f"cell {index}", "exec")
