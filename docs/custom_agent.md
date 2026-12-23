# Evaluate your own agent

An agent is a Python class with `reset()` and `act(obs)`. The evaluator runs the
simulator, calls `reset()` before every episode and `act(obs)` for every
observation, and sends the returned action to the robot.
[`baselines/example/example_agent.py`](../baselines/example/example_agent.py)
is a complete, minimal agent; copy it to start.

## 1. Write the agent

```python
from baselines.base.base_agent import BaseAgent


class MyAgent(BaseAgent):
    def __init__(self, args):
        super().__init__(args)
        self.l_step = 0

    def reset(self):
        self.l_step = 0

    def act(self, obs, step_data_queue=None):
        self.l_step += 1
        return {"action": "FORWARD"}
```

Keep the `l_step` counter: the evaluator records the trajectory by it.

### Observations

| Key | Content |
| --- | --- |
| `rgb` | Primary camera image, H x W x 3 `uint8` |
| `depth` | Primary camera depth, H x W, in metres |
| `objectgoal` | The instruction: a target description for ObjNav/PlaceNav, a route for VLN |
| `instruction_type` | `target` or `vln` |
| `position` | Robot position (x, y, z) in metres |
| `rotation` | Robot orientation as a quaternion (x, y, z, w) |
| `episode_label` | Episode name, such as `innout_barcelona_20` |
| `rgb_dict`, `depth_dict` | Images from every configured camera, keyed by camera name |

The preset's `primary_camera` selects the camera for `rgb` and `depth`
(`pov` is the robot's front camera).

### Actions

Return a dictionary with one of these keys:

| Action | Meaning |
| --- | --- |
| `{"action": "FORWARD"}` | Move forward 0.25 m indoors, 1 m in outdoor and indoor-to-outdoor scenes |
| `{"action": "TURN_LEFT"}`, `{"action": "TURN_RIGHT"}` | Turn 30 degrees; `TURN_LEFT_SMALL` and `TURN_RIGHT_SMALL` turn 15 degrees |
| `{"action": "LEFT"}`, `{"action": "RIGHT"}` | Step sideways 0.25 m |
| `{"action": "STOP"}` | End the episode; success is judged at this point |
| `{"waypoint": [[x, y, yaw]]}` | Walk to a pose in the world frame (metres, yaw in radians) |

The evaluator waits for the robot to finish an action before it asks for the
next one. An episode succeeds when the agent calls STOP less than 1.6 m from a
matching goal (see [goal scoring](goal_scoring.md)).

## 2. Register it and add a preset

Add an entry to `AGENT_REGISTRY` in
[`navverse/launcher/registry.py`](../navverse/launcher/registry.py):

```python
"MyAgent": AgentSpec("MyAgent", "My navigation policy.", "baselines.my_agent.my_agent:MyAgent", "navverse", 1, 20),
```

The arguments are the name, a description, `module:Class`, the Conda
environment, and the GPU memory in GB reserved for the agent and for the
simulator. Then add `baselines/presets/benchmark_my_agent.yaml`:

```yaml
extends: benchmark_smoke
description: My agent on the Test500 smoke episode.
arguments:
  agent: MyAgent
```

## 3. Run it

```bash
navverse-run benchmark --preset benchmark_my_agent
navverse-run benchmark --preset benchmark_my_agent --split-set benchmark500
```

The first command checks the agent on one Test500 episode. The second runs Test500;
score it with `python scripts/score_benchmark500.py dump/<run_name>/result.json`.
Each run writes `dump/<run_name>/result.json` with one entry per episode,
`dump/<run_name>/data/<episode_label>.json` with the recorded trajectory, and
logs in the same folder. Add `--save_video` to record videos.

The example agent finishes one Test500 episode in about two minutes. It only
turns and walks a few steps, so its `success` is 0:

```bash
navverse-run benchmark --preset benchmark_example
```

## Models with their own environment

If your model needs dependencies that conflict with Isaac Sim, run it as a
separate server and keep only a thin client in the NavVerse environment.
[`baselines/base/http_action_agent.py`](../baselines/base/http_action_agent.py)
starts a model server from another Python environment, sends it each
observation over HTTP and turns its replies into actions. The
[InternVLA-N1](../baselines/internvla_n1/README.md) and
[StreamVLN](../baselines/streamvln/README.md) adapters are built this way.
