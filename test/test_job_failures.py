"""Failed DLC jobs must be visible and must not unlock the next step."""

from __future__ import annotations

import logging
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from skellyclicker.services.dlc_job_runner import DLCJobRunner
from skellyclicker.services.models import AppSession, JobStatus, WorkflowState

_CONFIG_MODULE = (
	"skellyclicker.core.deeplabcut_handler.create_deeplabcut.deelabcut_project_config"
)


@pytest.fixture(autouse=True)
def _no_deeplabcut(monkeypatch):
	"""start_train only needs DLC's config class; keep these tests DLC-free."""
	fake = SimpleNamespace(DeeplabcutTrainingConfig=lambda **kw: SimpleNamespace(**kw))
	monkeypatch.setitem(sys.modules, _CONFIG_MODULE, fake)


def _store(tmp_path, task="Ryan_Test_1_1", train=None):
	config = tmp_path / "config.yaml"
	config.write_text(f"Task: {task}\nscorer: human\niteration: 3\n")
	handler = SimpleNamespace(
		project_config_path=str(config),
		iteration=3,
		train_model=train or (lambda **_: None),
	)
	session = AppSession(
		videos=["/tmp/v.mp4"],
		human_labels_path="/tmp/labels.csv",
		dlc_project_path=str(tmp_path),
	)
	store = SimpleNamespace(
		session=session,
		dlc_handler=handler,
		jobs={},
		_reload_live_inference_after_train=lambda: None,
	)
	return store


def _wait(job, timeout=5.0):
	end = time.time() + timeout
	while job.status in (JobStatus.pending, JobStatus.running) and time.time() < end:
		time.sleep(0.01)


def test_failed_training_is_reported_and_stays_on_train(tmp_path, caplog):
	def boom(**_):
		raise FileNotFoundError("Ryan_Test_1.mat")

	store = _store(tmp_path, train=boom)
	with caplog.at_level(logging.ERROR, logger="skellyclicker.jobs"):
		job = DLCJobRunner(store).start_train()
		_wait(job)
		time.sleep(0.05)
	assert job.status == JobStatus.failed
	assert job.message == "Train Network failed: Ryan_Test_1.mat"
	assert store.session.workflow_state == WorkflowState.ready_to_train
	assert store.session.active_job_id is None
	assert "Train Network failed" in caplog.text  # printed in the server terminal


def test_successful_training_moves_to_analyze(tmp_path):
	store = _store(tmp_path)
	job = DLCJobRunner(store).start_train()
	_wait(job)
	time.sleep(0.05)
	assert job.status == JobStatus.completed
	assert store.session.workflow_state == WorkflowState.ready_to_analyze


def test_dotted_project_refused_before_training_starts(tmp_path):
	store = _store(tmp_path, task="Ryan_Test_1.1")
	with pytest.raises(ValueError, match="contains a dot"):
		DLCJobRunner(store).start_train()
	assert store.jobs == {}


def test_second_job_refused_while_one_runs(tmp_path):
	release = threading.Event()
	store = _store(tmp_path, train=lambda **_: release.wait(5))
	runner = DLCJobRunner(store)
	job = runner.start_train()
	try:
		time.sleep(0.05)
		with pytest.raises(ValueError, match="still running"):
			runner.start_analyze(["/tmp/v.mp4"], use_training_videos=True)
		with pytest.raises(ValueError, match="still running"):
			runner.start_train()
	finally:
		release.set()
		_wait(job)
