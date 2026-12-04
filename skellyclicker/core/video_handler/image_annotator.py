import cv2
import numpy as np
from pydantic import BaseModel

from skellyclicker.core.video_handler.video_models import ClickData

# Overlays were tuned for ~1080p cells; scale down on native high-res frames.
OVERLAY_REFERENCE_HEIGHT = 1080


def overlay_scale(image_height: int) -> float:
    """Scale factor so markers/text match prior ~1080p labeler appearance."""
    return min(1.0, OVERLAY_REFERENCE_HEIGHT / max(image_height, 1))


def draw_doubled_text(image: np.ndarray,
                      text: str,
                      x: int,
                      y: int,
                      font_scale: float,
                      color: tuple[int, ...],
                      thickness: int,
                        line_spacing: int = 30,
                        ) -> None:

    for line in text.split("\n"):
        if line:
            cv2.putText(image, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness * 3)
            cv2.putText(image, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
        y += line_spacing


SHORT_HELP_TEXT = "H for Help, \nEsc to Quit"

FULL_HELP_TEXT = (
    "Click on the video to add a point.\n"
    "Use 'a' and 'd' to navigate through frames.\n"
    "Press 'f' and 'g' to jump to navigate through labeled frames.\n"
    "Use 'w' and 's' to change the active point.\n"
    "Use 'e' to zoom in and 'q' to zoom out.\n"
    "Use 'r' to reset the zoom.\n"
    "Use 'j', 'i', 'k', 'l' to pan.\n"
    "Press 'u' to clear the data for active point\n"
    "for the current frame.\n"
    "Press 'c' to toggle auto next point.\n"
    "Press 'm' to toggle machine labels visibility.\n"
    "Press 'v' to copy machine labels to labelled data.\n"
    "Press 'n' to toggle point name visibility.\n"
    "Press 'h' to toggle help text.\n"
    "Press 'Esc' to quit.\n"
    "You will be prompted to save the data in the terminal."
)

# Web labeler shortcuts (subset of desktop OpenCV viewer).
WEB_FULL_HELP_TEXT = (
    "Click the video to place the active bodypart.\n"
    "Use 'a' / 'd' or arrow keys for previous / next frame.\n"
    "Zoom: hover the video, then press 'e' to zoom in, 'q' to zoom out (or scroll the wheel). Press 'r' to reset.\n"
    "  Zoom follows the pointer, goes up to 10x, and is display-only: clicks still label the true pixel.\n"
    "Finish all bodyparts on a frame before leaving it (empty frames may be skipped).\n"
    "Drag the frame slider to scrub previews.\n"
    "Use the vertical contrast slider left of the frame when paused (up = more contrast).\n"
    "Press 'm' to toggle machine / live prediction overlay.\n"
    "Press 'n' to toggle bodypart names on the video.\n"
    "Press 'h' to hide this help.\n"
    "Press Esc to close (prompts to save).\n"
    "Use Save to write labels; Close to exit.\n"
    "Press 'u' or Ctrl+Z to undo the last label."
)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """Convert HSV color to RGB."""
    h, s, v = hsv
    hi = int(h * 6.) % 6
    f = h * 6. - int(h * 6.)
    p = v * (1. - s)
    q = v * (1. - f * s)
    t = v * (1. - (1. - f) * s)

    if hi == 0:
        return np.array([v, t, p])
    elif hi == 1:
        return np.array([q, v, p])
    elif hi == 2:
        return np.array([p, v, t])
    elif hi == 3:
        return np.array([p, q, v])
    elif hi == 4:
        return np.array([t, p, v])
    else:
        return np.array([v, p, q])


def get_colors(keys: list[str]) -> dict[str, tuple[int, ...]]:
    np.random.seed(42)

    hues = np.linspace(0, 1, len(keys), endpoint=False)

    # Convert HSV to RGB
    rgb_values = []
    for hue in hues:
        hsv = np.array([hue, 1, 0.95])
        rgb = hsv_to_rgb(hsv)
        rgb_values.append(tuple(map(int, rgb * 255)))

    colors = {}
    for tracked_point, color in zip(keys, rgb_values):
        colors[tracked_point] = color

    return colors


def get_colors_for_css(keys: list[str]) -> dict[str, tuple[int, int, int]]:
    """RGB tuples for web CSS, matching OpenCV BGR marker colors on screen."""
    return {
        name: (int(c[2]), int(c[1]), int(c[0]))
        for name, c in get_colors(keys).items()
    }


def _comma_array(names: list[str]) -> str:
    """Compact list for on-frame overlay, e.g. [p1, p2, p3]."""
    return "[" + ", ".join(names) + "]"


def _draw_legend_marker(
    image: np.ndarray,
    center: tuple[int, int],
    *,
    marker_type: int,
    marker_size: int,
    marker_thickness: int,
    color: tuple[int, int, int],
) -> None:
    """Sample marker for the on-frame legend (white halo + colored shape)."""
    cv2.drawMarker(
        image,
        position=center,
        color=(1, 1, 1),
        markerType=marker_type,
        markerSize=int(marker_size * 1.3),
        thickness=int(marker_thickness * 1.3),
    )
    cv2.drawMarker(
        image,
        position=center,
        color=color,
        markerType=marker_type,
        markerSize=marker_size,
        thickness=marker_thickness,
    )


def _draw_label_legend(
    image: np.ndarray,
    *,
    x: int,
    y: int,
    font_scale: float,
    text_thickness: int,
    line_spacing: int,
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 1.0,
) -> None:
    """Bottom-right key: human diamonds vs machine crosses (matches overlay styles)."""
    marker_x = x + max(8, int(12 * scale))
    row_h = line_spacing
    text_x = x + max(20, int(32 * scale))

    _draw_legend_marker(
        image,
        (marker_x, y + max(4, int(6 * scale))),
        marker_type=cv2.MARKER_DIAMOND,
        marker_size=max(6, int(14 * scale)),
        marker_thickness=max(1, text_thickness),
        color=color,
    )
    draw_doubled_text(
        image=image,
        text="Human label",
        x=text_x,
        y=y + max(6, int(10 * scale)),
        font_scale=font_scale,
        color=color,
        thickness=text_thickness,
        line_spacing=row_h,
    )

    machine_y = y + row_h
    _draw_legend_marker(
        image,
        (marker_x, machine_y + max(4, int(6 * scale))),
        marker_type=cv2.MARKER_CROSS,
        marker_size=max(5, int(10 * scale)),
        marker_thickness=max(1, text_thickness),
        color=color,
    )
    draw_doubled_text(
        image=image,
        text="Machine label",
        x=text_x,
        y=machine_y + max(6, int(10 * scale)),
        font_scale=font_scale,
        color=color,
        thickness=text_thickness,
        line_spacing=row_h,
    )


def _labels_overlay_text(
    tracked_points: list[str],
    click_data: dict[str, ClickData],
    active_point: str | None,
) -> str:
    """Human-label status: placed on this frame vs still available to click."""
    placed = [p for p in tracked_points if p in click_data]
    available = [p for p in tracked_points if p not in click_data]
    lines: list[str] = []
    if placed:
        lines.append(f"On frame: {_comma_array(placed)}")
    lines.append(f"Labels available: {_comma_array(available)}")
    if active_point:
        lines.append(f"active: {active_point}")
    return "\n".join(lines)


class ImageAnnotatorConfig(BaseModel):
    marker_type: int = cv2.MARKER_DIAMOND
    marker_size: int = 15
    marker_thickness: int = 1

    text_color: tuple[int, int, int] = (215, 115, 40)
    text_size: float = 1
    text_thickness: int = 2
    text_font: int = cv2.FONT_HERSHEY_SIMPLEX

    show_help: bool = False
    web_help: bool = False
    # Web labeler draws legend/help/status in HTML; keep only markers on the JPEG.
    external_hud: bool = False
    show_clicks: bool = True
    # Web/Tk labeler default: markers only; n toggles names.
    show_names: bool = False
    show_legend: bool = True
    tracked_points: list[str] = []


class ImageAnnotator(BaseModel):
    config: ImageAnnotatorConfig = ImageAnnotatorConfig()

    def annotate_image_grid(self,
                            image: np.ndarray,
                            active_point: str,
                            frame_number: int) -> np.ndarray:
        if self.config.external_hud:
            return image

        if self.config.show_help:
            help_text = WEB_FULL_HELP_TEXT if self.config.web_help else FULL_HELP_TEXT
        else:
            help_text = SHORT_HELP_TEXT

        img_h, img_w = image.shape[:2]
        scale = overlay_scale(img_h)
        margin = max(8, int(12 * scale))
        hud_color = (255, 255, 255)
        hud_font_scale = self.config.text_size * 0.75 * scale
        hud_thickness = max(1, int(round(self.config.text_thickness * scale)))
        hud_line_spacing = max(14, int(32 * hud_font_scale))

        # Bottom-right HUD stacked upward so legend stays on-screen at native resolution.
        frame_x = max(margin, img_w - int(img_w * 0.22))
        frame_block_lines = 2
        legend_block_lines = 2 if self.config.show_legend else 0
        frame_y = img_h - margin - hud_line_spacing * (frame_block_lines - 1)
        legend_y = frame_y - hud_line_spacing * legend_block_lines

        if self.config.show_legend:
            _draw_label_legend(
                image,
                x=frame_x,
                y=legend_y,
                font_scale=hud_font_scale,
                text_thickness=hud_thickness,
                line_spacing=hud_line_spacing,
                color=hud_color,
                scale=scale,
            )

        draw_doubled_text(
            image=image,
            text=f"Frame Number: {frame_number}\n {active_point}",
            x=frame_x,
            y=frame_y,
            font_scale=hud_font_scale,
            color=hud_color,
            thickness=hud_thickness,
            line_spacing=hud_line_spacing,
        )

        help_font = self.config.text_size * 0.65 * scale
        help_thickness = max(1, int(round(self.config.text_thickness * scale)))
        draw_doubled_text(
            image=image,
            text=help_text,
            x=margin,
            y=max(margin, int(img_h * 0.06)),
            font_scale=help_font,
            color=self.config.text_color,
            thickness=help_thickness,
            line_spacing=max(14, int(26 * help_font)),
        )
        return image

    def annotate_single_image(
            self,
            image: np.ndarray,
            active_point: str | None = None,
            click_data: dict[str, ClickData] | None = None,
    ) -> np.ndarray:
        image_height, image_width = image.shape[:2]
        scale = overlay_scale(image_height)
        text_offset = max(6, int(image_height * 0.04 * scale))
        marker_size = max(6, int(round(self.config.marker_size * scale)))
        marker_thickness = max(1, int(round(self.config.marker_thickness * scale)))
        name_font = self.config.text_size * 0.55 * scale
        status_font = self.config.text_size * 0.38 * scale
        status_line_spacing = max(12, int(14 * scale))

        if click_data is None:
            click_data = {}
        annotated_image = image.copy()
        marker_colors = get_colors(self.config.tracked_points)
        for point_name, click in click_data.items():
            marker_color = marker_colors.get(point_name, (255, 0, 255))
            cv2.drawMarker(
                annotated_image,
                position=(click.x, click.y),
                color=(1, 1, 1),
                markerType=self.config.marker_type,
                markerSize=int(marker_size * 1.3),
                thickness=int(marker_thickness * 1.3),
            )
            cv2.drawMarker(
                annotated_image,
                position=(click.x, click.y),
                color=marker_color,
                markerType=self.config.marker_type,
                markerSize=marker_size,
                thickness=marker_thickness,
            )
            if self.config.show_names:
                draw_doubled_text(
                    image=annotated_image,
                    text=point_name,
                    x=click.x + marker_size,
                    y=click.y - marker_size,
                    font_scale=name_font,
                    color=marker_color,
                    thickness=max(1, marker_thickness),
                )

        if self.config.show_clicks:
            draw_doubled_text(
                image=annotated_image,
                text=_labels_overlay_text(
                    self.config.tracked_points,
                    click_data,
                    active_point,
                ),
                x=text_offset,
                y=text_offset,
                font_scale=status_font,
                color=(255, 150, 55),
                thickness=max(1, marker_thickness),
                line_spacing=status_line_spacing,
            )
        return annotated_image
