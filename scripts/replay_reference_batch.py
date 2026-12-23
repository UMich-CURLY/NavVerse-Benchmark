"""Replay scene-compatible episode batches in independent Isaac robot slots."""

import argparse
import json
from itertools import chain
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

import navverse.utils.rsl_rl_cli_args as rsl_rl_cli_args
import navverse.vln_args as vln_cli_args


def read_batches(args):
    if args.batch_file is not None:
        yield from json.loads(args.batch_file.read_text())
        return
    for line in sys.stdin:
        batch = json.loads(line)
        if batch is None:
            return
        yield batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    rsl_rl_cli_args.add_rsl_rl_args(parser)
    vln_cli_args.add_vln_args(parser)
    AppLauncher.add_app_launcher_args(parser)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--batch_file", type=Path)
    inputs.add_argument("--batch_stdin", action="store_true")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--warmup_steps", type=int, default=30)
    parser.add_argument("--video_stride", type=int, default=4)
    args = vln_cli_args.parse_args(parser)
    if args.video_stride < 1 or args.warmup_steps < 1:
        parser.error("warmup_steps and video_stride must be positive")
    args.disable_socket_server = True
    args.foxglove_port = 0
    args.enable_locomotion_reward = False
    args.controlled_reference_execution = "task_generation_internal"
    args.trajectory_planner = "navmesh"
    args.enable_cameras = not args.disable_camera
    batches = read_batches(args)
    first_batch = next(batches, None)
    if first_batch is None:
        parser.error("Input must contain episodes")
    app = AppLauncher(args).app
    sim = None
    try:
        import torch

        from navverse.episode import VLNEpisode
        from navverse.sim import VLNSim
        from navverse.vector_reference import VectorReferenceReplay, write_json

        with torch.inference_mode():
            sim = VLNSim(args)
            sim.reset(VLNEpisode(first_batch["episodes"][0]))
            print("REFERENCE_WORKER_READY", flush=True)
            if not sim.env.scene.cfg.filter_collisions:
                raise RuntimeError("Independent robot slots require collision filtering")
            replay = VectorReferenceReplay(sim, args.output_dir, args.warmup_steps, args.video_stride)
            results = []
            completed_batches = 0
            for batch in chain([first_batch], batches):
                episodes = [VLNEpisode(episode) for episode in batch["episodes"]]
                results.extend(replay.run_batch(episodes, batch["batch_id"]))
                write_json(args.output_dir / "result.json", results)
                completed_batches += 1
                print(f"REFERENCE_BATCH_DONE {batch['batch_id']}", flush=True)
            write_json(args.output_dir / "complete.json", {"count": len(results), "batches": completed_batches})
    except Exception:
        traceback.print_exc()
        raise
    finally:
        if sim is not None:
            sim.close()
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
