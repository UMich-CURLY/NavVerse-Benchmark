import numpy as np
import pytest
from PIL import Image, ImageDraw

from baselines.utils.modern_video import (
    ModernVideoRenderer,
    _compact_action,
    _fit_instruction,
    capture_modern_video_sample,
    overlay_policy_trajectory,
    project_world_points,
)


@pytest.mark.parametrize("with_third,with_bev", [(False, False), (True, False), (True, True)])
def test_compact_renderer_uses_only_available_views(with_third, with_bev):
    pov = np.full((120, 160, 3), [20, 90, 180], dtype=np.uint8)
    third = np.full((120, 160, 3), [180, 90, 20], dtype=np.uint8)
    bev = np.full((180, 180, 3), [40, 120, 70], dtype=np.uint8)
    sample = capture_modern_video_sample(pov, third if with_third else None, 7, "TURN_LEFT_SMALL")
    renderer = ModernVideoRenderer(
        "Exit the room, cross the square, keep the ambulance on your left, and stop by the camera bag.",
        "innout_amsterdam_13",
        "InternVLA-N1",
    )

    frame = renderer.render(sample, bev if with_bev else None)

    height, width, _ = frame.shape
    assert height % 8 == width % 8 == 0
    assert frame.dtype == np.uint8
    expected = {"pov": pov}
    if with_third:
        expected["third"] = third
    if with_bev:
        expected["bev"] = bev
    assert renderer.view_boxes.keys() == expected.keys()
    image_area = 0
    for name, (left, top, right, bottom) in renderer.view_boxes.items():
        image_area += (right - left) * (bottom - top)
        assert np.allclose(frame[(top + bottom) // 2, (left + right) // 2], expected[name][0, 0], atol=3)
    assert image_area / (height * width) > 0.75


def test_missing_frame_does_not_resize_an_existing_video():
    pov = np.zeros((120, 160, 3), dtype=np.uint8)
    renderer = ModernVideoRenderer("Find the door", "scene_1", "Oracle")
    first = renderer.render(capture_modern_video_sample(pov, pov, 1, "FORWARD"))
    missing = renderer.render(capture_modern_video_sample(pov, None, 2, "STOP"))
    assert first.shape == missing.shape


def test_long_instruction_is_wrapped_without_dropping_words():
    instruction = " ".join(f"waypoint{index}" for index in range(80))
    canvas = Image.new("RGB", (1200, 300))
    draw = ImageDraw.Draw(canvas)

    _, lines, _ = _fit_instruction(draw, instruction, 1100, 220)

    assert " ".join(lines).split() == instruction.split()


def test_waypoint_action_is_compact_for_fixed_status_badge():
    action = "32 waypoints, next waypoint: [210.1, 160.9, -0.2]"

    assert _compact_action(action) == "32 WAYPOINTS"
    assert _compact_action("TURN_RIGHT_SMALL") == "RIGHT · 15°"


def test_world_projection_uses_camera_pose_and_rejects_points_behind_camera():
    camera = np.eye(4)
    camera[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    camera[:3, 3] = [3, 4, 5]
    local = np.array([[0, 0, -2], [1, 1, -2], [0, 0, 2]])
    world = local @ camera[:3, :3].T + camera[:3, 3]
    pixels, visible = project_world_points(world, camera, (100, 80), 90)
    np.testing.assert_allclose(pixels[:2], [[50, 40], [75, 15]])
    assert visible.tolist() == [True, True, False]


def test_policy_overlay_does_not_modify_images_or_model_waypoints():
    image = np.full((160, 200, 3), 80, dtype=np.uint8)
    waypoints = np.array([[0.0, 0.0, 0.0], [0.2, 0.1, 0.3], [0.4, 0.15, 0.5]])
    original = waypoints.copy()
    pose = np.eye(4)
    rendered = overlay_policy_trajectory(image, waypoints, pose, pose, 90,
                                          commanded_points=2)
    assert np.any(rendered != image)
    assert np.all(image == 80)
    np.testing.assert_array_equal(waypoints, original)
    plain = capture_modern_video_sample(image, image, 3, "trajectory")
    marked = capture_modern_video_sample(
        image, image, 3, "trajectory", policy_waypoints=waypoints,
        robot_pose=pose, camera_pose=pose, hfov_deg=90, commanded_points=2,
    )
    assert marked.pov_jpeg == plain.pov_jpeg
    assert marked.third_person_jpeg != plain.third_person_jpeg
