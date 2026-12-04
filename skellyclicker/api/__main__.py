"""Launch SkellyClicker web server: python -m skellyclicker.api"""

import os
import sys
import webbrowser
from pathlib import Path
from threading import Timer

# Headless matplotlib before any DLC/plot import — avoids TkAgg in worker threads.
os.environ.setdefault("MPLBACKEND", "Agg")

try:
	import uvicorn
except ModuleNotFoundError:
	sys.exit(
		"Missing Python dependencies (uvicorn).\n\n"
		"Activate the skellyclicker environment, then install the package:\n"
		"  conda activate skellyclicker\n"
		"  pip install -e .\n\n"
		"Or with a venv:\n"
		"  python -m venv .venv && source .venv/bin/activate\n"
		"  pip install -e .\n"
	)

from skellyclicker.api.app import app

DEFAULT_PORT = 8765


def _log_versions() -> None:
	from skellyclicker.version import version_info

	info = version_info()
	print(f"SkellyClicker {info['server']}")
	print(f"  page build: {info['frontend_build'] or 'none'} ({info['frontend_dist']})")
	if not info["in_sync"]:
		print(
			"  WARNING: the page build does not match this code. Run:\n"
			f"    cd {Path(info['frontend_dist']).parent} && npm install && npm run build"
		)


def main() -> None:
	_log_versions()
	# Open browser after a short delay so the server is listening.
	Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{DEFAULT_PORT}")).start()
	uvicorn.run(app, host="127.0.0.1", port=DEFAULT_PORT, log_level="info")


if __name__ == "__main__":
	main()
