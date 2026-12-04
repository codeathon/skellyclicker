"""Which version of SkellyClicker is running, and which page build it serves.

The version is the git tag the release workflow adds on each merge to main
(``v0.1.4``), or ``v0.1.4-2-gabc1234`` for commits after it. The frontend
build stamps the same string into ``frontend/dist/version.json``, so the
server and the page can tell when one of them is stale.
"""

from __future__ import annotations

import json
import subprocess
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIST = REPO_ROOT / "frontend" / "dist"
BUILD_STAMP = FRONTEND_DIST / "version.json"


def _git_describe() -> str | None:
	try:
		out = subprocess.run(
			["git", "describe", "--tags", "--always"],
			cwd=REPO_ROOT,
			capture_output=True,
			text=True,
			timeout=3,
		)
	except (OSError, subprocess.SubprocessError):
		return None
	text = out.stdout.strip()
	return text if out.returncode == 0 and text else None


@lru_cache(maxsize=1)
def server_version() -> str:
	"""Version of the Python code this process loaded (fixed until restart)."""
	described = _git_describe()
	if described:
		return described
	try:
		from importlib.metadata import version

		return "v" + version("skellyclicker")
	except Exception:
		return "unknown"


def frontend_build_version() -> str | None:
	"""Version stamped into frontend/dist by the last ``npm run build``."""
	try:
		return str(json.loads(BUILD_STAMP.read_text())["version"])
	except (OSError, ValueError, KeyError, TypeError):
		return None


def version_info() -> dict:
	build = frontend_build_version()
	return {
		"server": server_version(),
		"frontend_build": build,
		"frontend_dist": str(FRONTEND_DIST),
		"in_sync": build == server_version(),
	}
