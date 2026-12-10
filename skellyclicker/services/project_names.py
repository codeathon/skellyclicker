"""Safe DeepLabCut project names.

DeepLabCut's PyTorch trainer finds its training file with ``Path.with_suffix``,
so a dot in the project name (``Task`` in config.yaml) or the scorer is read as
a file extension and cut off: ``Ryan_Test_1.1_human95shuffle1`` becomes
``Ryan_Test_1.mat``, which does not exist, and training fails before epoch 1.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import yaml

SAFE_NAME_RULE = "letters, numbers, _ and - only (no dots or spaces)"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_TASK_LINE = re.compile(r"^Task:.*$", re.MULTILINE)


def is_safe_project_name(name: str) -> bool:
	return bool(_SAFE_NAME.match(name or ""))


def suggest_safe_name(name: str) -> str:
	"""``Ryan Test 1.1`` -> ``Ryan_Test_1_1``."""
	cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "").strip()).strip("_-")
	return cleaned or "project"


def new_project_name_error(name: str) -> str | None:
	"""Reason a name for a new project is refused, or None when it is fine."""
	if is_safe_project_name(name):
		return None
	return (
		f'Project name "{name}" can\'t be used: use {SAFE_NAME_RULE}. '
		f"Try: {suggest_safe_name(name)}"
	)


def read_task_and_scorer(config_path: str | Path) -> tuple[str, str]:
	cfg = yaml.safe_load(Path(config_path).read_text()) or {}
	return str(cfg.get("Task") or ""), str(cfg.get("scorer") or "")


def loaded_project_name_issue(config_path: str | Path) -> tuple[str | None, str | None]:
	"""(problem, suggested Task) for a project on disk; (None, None) when fine.

	Only dots are flagged: they are what breaks training. A dotted scorer has no
	suggested fix, because renaming it would orphan CollectedData_<scorer> files.
	"""
	try:
		task, scorer = read_task_and_scorer(config_path)
	except (OSError, yaml.YAMLError):
		return None, None
	if "." in task:
		fixed = suggest_safe_name(task)
		return (
			f'Project name "{task}" contains a dot, which makes DeepLabCut training '
			f'fail. Rename it to "{fixed}" (only the Task line in config.yaml changes; '
			"labels are kept).",
			fixed,
		)
	if "." in scorer:
		return (
			f'Scorer "{scorer}" in config.yaml contains a dot, which makes '
			"DeepLabCut training fail. Change it by hand, and rename the "
			"CollectedData_<scorer> files in labeled-data to match.",
			None,
		)
	return None, None


def training_name_error(config_path: str | Path) -> str | None:
	"""Refuse to start training a project DeepLabCut cannot train."""
	problem, _ = loaded_project_name_issue(config_path)
	return problem


def rename_project_task(config_path: str | Path, new_task: str) -> Path:
	"""Rewrite only the Task line of config.yaml; returns the backup's path."""
	if not is_safe_project_name(new_task):
		raise ValueError(f"New project name must use {SAFE_NAME_RULE}")
	path = Path(config_path)
	text = path.read_text()
	if not _TASK_LINE.search(text):
		raise ValueError(f"No Task line found in {path}")
	backup = path.with_name(f"{path.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
	backup.write_text(text)
	path.write_text(_TASK_LINE.sub(f"Task: {new_task}", text, count=1))
	return backup
