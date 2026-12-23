"""Several episodes in one simulator process: how many there are, and which agent belongs to which."""


def envs_per_sim(args):
    """Episodes that one simulator process runs at the same time."""
    requested = int(getattr(args, "envs_per_sim", 1))
    if requested < 1:
        raise ValueError("--envs_per_sim must be at least 1")
    return requested


def validate_envs_per_sim(eval_args, project_args):
    if envs_per_sim(project_args) == 1:
        return
    if eval_args.sim_robot_name not in ("", "spot"):
        raise ValueError(f"--envs_per_sim needs the Spot robot, not {eval_args.sim_robot_name}")
    if eval_args.controlled_terrain_manifest:
        raise ValueError("--envs_per_sim does not support controlled terrain")


def agent_index(args):
    """Number that keeps the server ports and log files of concurrently running agents apart."""
    index = getattr(args, "agent_index", None)
    return int(getattr(args, "process_label", 0) or 0) if index is None else index
