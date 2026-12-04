"""Pointer zoom shared by the OpenCV viewer and the web labeler.

Display-only. Clicks already map through ZoomState, so both UIs must update
the same state or a click after zoom lands on the wrong pixel.
"""

from __future__ import annotations

from typing import Iterable

from skellyclicker import POSITION_EPSILON, ZOOM_MAX, ZOOM_MIN, ZOOM_STEP
from skellyclicker.core.video_handler.video_models import GridParameters, ZoomState


def videos_in_grid_order(videos) -> list:
	"""Stable camera order. Dict insertion order matches the labeler grid."""
	if isinstance(videos, dict):
		return list(videos.values())
	return list(videos)


def reset_zoom(videos: Iterable) -> None:
	"""Clear zoom on every camera. Desktop 'r' resets the whole grid."""
	for video in videos_in_grid_order(videos):
		video.zoom_state.reset()


def apply_pointer_zoom(
	videos,
	grid: GridParameters,
	x: int,
	y: int,
	zoom_in: bool,
	step: float = ZOOM_STEP,
) -> bool:
	"""Zoom the cell under (x, y). False when the pointer misses the grid.

	``step`` is the scale factor per call; the desktop viewer keeps ZOOM_STEP.
	"""
	if grid.cell_width <= 0 or grid.cell_height <= 0:
		return False
	ordered = videos_in_grid_order(videos)
	cell_x = x // grid.cell_width
	cell_y = y // grid.cell_height
	video_idx = cell_y * grid.columns + cell_x
	if cell_x < 0 or cell_y < 0 or video_idx >= len(ordered):
		return False
	video = ordered[video_idx]
	if video.scaling_params is None:
		return False
	_recenter_on_pointer(video, grid, x, y)
	_step_scale(video.zoom_state, zoom_in, step)
	return True


def _recenter_on_pointer(video, grid: GridParameters, x: int, y: int) -> None:
	zoom_state = video.zoom_state
	cell_relative_x = x % grid.cell_width
	cell_relative_y = y % grid.cell_height
	if zoom_state.scale > 1.0:
		_recenter_while_zoomed(
			video, zoom_state, cell_relative_x, cell_relative_y
		)
		return
	# First step uses the pointer inside the cell as the zoom center.
	zoom_state.center_x = cell_relative_x
	zoom_state.center_y = cell_relative_y


def _recenter_while_zoomed(
	video,
	zoom_state: ZoomState,
	cell_relative_x: int,
	cell_relative_y: int,
) -> None:
	"""Keep the pointer over the same image point as the scale changes."""
	scaling = video.scaling_params
	relative_x = (zoom_state.center_x - scaling.x_offset) / scaling.scaled_width
	relative_y = (zoom_state.center_y - scaling.y_offset) / scaling.scaled_height
	zoomed_width = int(scaling.scaled_width * zoom_state.scale)
	zoomed_height = int(scaling.scaled_height * zoom_state.scale)
	center_x = int(relative_x * zoomed_width)
	center_y = int(relative_y * zoomed_height)
	x1 = max(0, center_x - scaling.scaled_width // 2)
	y1 = max(0, center_y - scaling.scaled_height // 2)
	new_center_x = x1 + (cell_relative_x - scaling.x_offset)
	new_center_y = y1 + (cell_relative_y - scaling.y_offset)
	if abs(new_center_x - zoom_state.center_x) > POSITION_EPSILON:
		zoom_state.center_x = scaling.x_offset + int(new_center_x / zoom_state.scale)
	if abs(new_center_y - zoom_state.center_y) > POSITION_EPSILON:
		zoom_state.center_y = scaling.y_offset + int(new_center_y / zoom_state.scale)


def _step_scale(zoom_state: ZoomState, zoom_in: bool, step: float = ZOOM_STEP) -> None:
	if zoom_in:
		zoom_state.scale *= step
	else:
		zoom_state.scale /= step
	zoom_state.scale = float(min(ZOOM_MAX, max(ZOOM_MIN, zoom_state.scale)))
