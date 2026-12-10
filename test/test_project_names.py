"""Project names that DeepLabCut's PyTorch trainer can handle."""

from __future__ import annotations

from pathlib import Path

import pytest

from skellyclicker.services import dlc_paths
from skellyclicker.services.project_names import (
	loaded_project_name_issue,
	new_project_name_error,
	rename_project_task,
	suggest_safe_name,
	training_name_error,
)

CONFIG = """# Project definitions (do not edit)
Task: {task}
scorer: {scorer}
date: ''
multianimalproject: false
iteration: 3
"""


def _config(tmp_path: Path, task="Ryan_Test_1.1", scorer="human") -> Path:
	path = tmp_path / "config.yaml"
	path.write_text(CONFIG.format(task=task, scorer=scorer))
	return path


def test_why_dots_break_dlc_training():
	# The exact call DeepLabCut's DLCLoader makes to find its .mat file.
	stem = Path("/p/training-datasets/iteration-3/Ryan_Test_1.1_human95shuffle1")
	assert stem.with_suffix(".mat").name == "Ryan_Test_1.mat"
	assert suggest_safe_name("Ryan_Test_1.1") == "Ryan_Test_1_1"
	fixed = Path(f"/p/{suggest_safe_name('Ryan_Test_1.1')}_human95shuffle1")
	assert fixed.with_suffix(".mat").name == "Ryan_Test_1_1_human95shuffle1.mat"


@pytest.mark.parametrize(
	("name", "suggestion"),
	[("Ryan_Test_1.1", "Ryan_Test_1_1"), ("my project", "my_project"), ("a/b", "a_b"), ("..", "project")],
)
def test_new_project_names_refused_with_suggestion(name, suggestion):
	error = new_project_name_error(name)
	assert error is not None and f"Try: {suggestion}" in error


@pytest.mark.parametrize("name", ["Ryan_Test_1_1", "ferret-041", "E12"])
def test_safe_new_project_names_allowed(name):
	assert new_project_name_error(name) is None


def test_loaded_dotted_task_flagged_with_fix(tmp_path):
	issue, suggestion = loaded_project_name_issue(_config(tmp_path))
	assert "contains a dot" in issue
	assert suggestion == "Ryan_Test_1_1"
	assert training_name_error(tmp_path / "config.yaml") == issue


def test_dotted_scorer_flagged_without_auto_fix(tmp_path):
	issue, suggestion = loaded_project_name_issue(_config(tmp_path, task="ok", scorer="dr.who"))
	assert "Scorer" in issue
	assert suggestion is None


def test_clean_project_not_flagged(tmp_path):
	assert loaded_project_name_issue(_config(tmp_path, task="Ryan_Test_1_1")) == (None, None)


def test_rename_changes_only_task_line_and_backs_up(tmp_path):
	path = _config(tmp_path)
	before = path.read_text()
	backup = rename_project_task(path, "Ryan_Test_1_1")
	assert backup.read_text() == before
	after = path.read_text()
	assert "Task: Ryan_Test_1_1\n" in after
	assert after.replace("Task: Ryan_Test_1_1", "Task: Ryan_Test_1.1") == before


def test_rename_refuses_unsafe_name(tmp_path):
	with pytest.raises(ValueError):
		rename_project_task(_config(tmp_path), "still.dotted")


def test_analyze_error_says_training_never_saved_weights(tmp_path):
	train = tmp_path / "dlc-models-pytorch" / "iteration-3" / "X-trainset95shuffle1" / "train"
	train.mkdir(parents=True)
	(train / "pytorch_config.yaml").write_text("x: 1\n")
	with pytest.raises(FileNotFoundError, match="never saved a snapshot"):
		dlc_paths.resolve_analyze_iteration(tmp_path, {"iteration": 3})
	(train / "snapshot-020.pt").write_bytes(b"")
	assert dlc_paths.resolve_analyze_iteration(tmp_path, {"iteration": 3}) == 3
