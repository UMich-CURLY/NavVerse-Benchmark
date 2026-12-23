import numpy as np

from baselines.utils.bev_video import BEVVideoRenderer, _map_content_bounds


def test_map_content_excludes_flat_edges_and_small_detached_axis_artifacts():
    image = np.full((400, 400, 3), [180, 154, 127], dtype=np.uint8)
    image[80:280, 100:300] = [70, 80, 90]
    image[340:355, 200:215] = 0
    left, top, right, bottom = _map_content_bounds(image)
    assert 90 < left <= 100 and 70 < top <= 80
    assert 300 <= right < 310 and 280 <= bottom < 290


def test_uniform_map_keeps_valid_full_bounds():
    assert _map_content_bounds(np.zeros((20, 30, 3), dtype=np.uint8)) == (0, 0, 30, 20)


def test_compact_map_preserves_outside_goal_and_stable_video_viewport():
    renderer = BEVVideoRenderer(output_size=(200, 280), fit_content=True)
    image = np.full((400, 400, 3), [180, 154, 127], dtype=np.uint8)
    image[80:280, 100:300] = [70, 80, 90]
    renderer.scene_cache['room'] = {
        'image': image, 'world_center': np.zeros(3), 'px_per_meter': 20.0,
        'width': 400, 'height': 400, 'content_bounds': _map_content_bounds(image),
    }
    renderer.episode_cache['room', '1'] = {
        'start_position': [0, 0, 0],
        'goals': [{'location': [6, 0, 0], 'reference_path': [[0, 0, 0], [6, 0, 0]]}],
    }
    trajectory = {'1': [0, 0, 0], '2': [1, 0, 0]}
    context = renderer._prepare_context('room', '1', trajectory)
    assert context['crop'].shape[0] < 400 and context['crop'].shape[1] < 400
    goal = context['shifted']['targets'][0]
    assert 0 <= goal[0] < context['crop'].shape[1]
    assert 0 <= goal[1] < context['crop'].shape[0]
    frames = renderer.render_sequence('room', '1', trajectory, [1, 2])
    assert frames[0].shape == frames[1].shape
    assert frames[0].shape[0] <= 280 and frames[0].shape[1] <= 200
