"""A minimal NavVerse agent to copy when adding your own policy."""

from baselines.base.base_agent import BaseAgent


class ExampleAgent(BaseAgent):
    """Looks around once, walks forward a few steps, then stops."""

    PLAN = ["TURN_LEFT"] * 12 + ["FORWARD"] * 4 + ["STOP"]

    def __init__(self, args):
        super().__init__(args)
        self.l_step = 0  # the evaluator records the trajectory by this step counter

    def reset(self):
        """Called before every episode."""
        self.l_step = 0

    def act(self, obs, step_data_queue=None):
        """Return the next action for one observation.

        Useful keys in ``obs``: ``rgb`` (H x W x 3 uint8) and ``depth`` (H x W,
        metres) from the primary camera, ``objectgoal`` (the target or route
        instruction), ``instruction_type`` ("target" or "vln"), ``position``
        (x, y, z in metres), ``rotation`` (quaternion x, y, z, w) and
        ``episode_label``.
        """
        action = self.PLAN[min(self.l_step, len(self.PLAN) - 1)]
        self.l_step += 1
        print(f"ExampleAgent step {self.l_step}: {action} toward {obs['objectgoal']!r}")
        return {"action": action}
