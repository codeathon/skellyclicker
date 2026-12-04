"""Pointer zoom used by the web labeler and the OpenCV viewer."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from skellyclicker import WEB_ZOOM_STEP, ZOOM_MAX, ZOOM_MIN, ZOOM_STEP
from skellyclicker.core.video_handler.video_models import (
	GridParameters,
	VideoScalingParameters,
	ZoomState,
)
from skellyclicker.core.video_handler.zoom_controls import (
	apply_pointer_zoom,
	reset_zoom,
)
from skellyclicker.services.labeling_engine import LabelingEngine


def _grid() -> GridParameters:
	return GridParameters(
		rows=1,
		columns=2,
		cell_width=100,
		cell_height=80,
		total_width=200,
		total_height=80,
	)


def _video() -> SimpleNamespace:
	return SimpleNamespace(
		zoom_state=ZoomState(),
		scaling_params=VideoScalingParameters(
			scale=1.0,
			x_offset=0,
			y_offset=0,
			scaled_width=100,
			scaled_height=80,
			original_width=100,
			original_height=80,
		),
	)


def test_zoom_in_centers_on_pointer_and_steps_scale():
	video = _video()
	changed = apply_pointer_zoom([video], _grid(), x=40, y=20, zoom_in=True)
	assert changed is True
	assert video.zoom_state.center_x == 40
	assert video.zoom_state.center_y == 20
	assert video.zoom_state.scale == ZOOM_STEP


def test_zoom_out_does_not_pass_minimum():
	video = _video()
	apply_pointer_zoom([video], _grid(), x=10, y=10, zoom_in=False)
	assert video.zoom_state.scale == ZOOM_MIN


def test_zoom_in_clamps_at_maximum():
	video = _video()
	video.zoom_state.scale = ZOOM_MAX
	apply_pointer_zoom([video], _grid(), x=10, y=10, zoom_in=True)
	assert video.zoom_state.scale == ZOOM_MAX


def test_pointer_outside_grid_does_not_zoom():
	video = _video()
	changed = apply_pointer_zoom([video], _grid(), x=250, y=10, zoom_in=True)
	assert changed is False
	assert video.zoom_state.scale == ZOOM_MIN


def test_reset_clears_every_camera():
	first = _video()
	second = _video()
	first.zoom_state.scale = 3.0
	second.zoom_state.scale = 4.0
	reset_zoom([first, second])
	assert first.zoom_state.scale == ZOOM_MIN
	assert second.zoom_state.scale == ZOOM_MIN
	assert first.zoom_state.center_x == 0


def test_engine_zoom_at_updates_hovered_video_only():
	left = _video()
	right = _video()
	handler = SimpleNamespace(
		videos={"left.mp4": left, "right.mp4": right},
		grid_parameters=_grid(),
	)
	engine = LabelingEngine(video_handler=handler)
	assert engine.zoom_at(150, 30, "in") is True
	assert left.zoom_state.scale == ZOOM_MIN
	assert right.zoom_state.scale == WEB_ZOOM_STEP
	assert engine.zoom_scales == [ZOOM_MIN, WEB_ZOOM_STEP]
	assert engine.zoom_at(0, 0, "reset") is True
	assert right.zoom_state.scale == ZOOM_MIN


def _engine(*videos):
	handler = SimpleNamespace(
		videos={f"v{i}.mp4": v for i, v in enumerate(videos)},
		grid_parameters=_grid(),
	)
	return LabelingEngine(video_handler=handler)


def test_engine_batched_steps_match_single_presses():
	one, batched = _video(), _video()
	single_engine = _engine(one)
	for _ in range(3):
		single_engine.zoom_at(40, 20, "in")
	_engine(batched).zoom_at(40, 20, "in", steps=3)
	assert batched.zoom_state == one.zoom_state
	assert batched.zoom_state.scale == pytest.approx(WEB_ZOOM_STEP**3)


def test_engine_rejects_unknown_direction():
	with pytest.raises(ValueError):
		_engine(_video()).zoom_at(0, 0, "sideways")
