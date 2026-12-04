"""Version reporting that flags a stale page build."""

from __future__ import annotations

import json

from skellyclicker import version


def test_build_stamp_read_and_compared(tmp_path, monkeypatch):
	stamp = tmp_path / "version.json"
	monkeypatch.setattr(version, "BUILD_STAMP", stamp)
	monkeypatch.setattr(version, "server_version", lambda: "v0.1.3")

	assert version.frontend_build_version() is None
	assert version.version_info()["in_sync"] is False

	stamp.write_text(json.dumps({"version": "v0.1.3"}))
	info = version.version_info()
	assert info["frontend_build"] == "v0.1.3"
	assert info["in_sync"] is True

	stamp.write_text(json.dumps({"version": "v0.1.2"}))
	assert version.version_info()["in_sync"] is False


def test_bad_stamp_is_treated_as_missing(tmp_path, monkeypatch):
	stamp = tmp_path / "version.json"
	stamp.write_text("not json")
	monkeypatch.setattr(version, "BUILD_STAMP", stamp)
	assert version.frontend_build_version() is None


def test_server_version_is_never_empty():
	assert version.server_version()
