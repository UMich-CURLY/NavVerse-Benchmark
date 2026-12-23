"""Schedule reference episodes across GPUs, simulator processes and robot slots."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Timer
import time

import numpy as np

from navverse.episode import VLNEpisode
from navverse.vector_reference import scene_key, write_json


def build_batches(episodes, env_count):
    scenes = defaultdict(list)
    for episode in episodes:
        scenes[scene_key(episode)].append(episode)
    batches = []
    for group in scenes.values():
        for offset in range(0, len(group), env_count):
            batch = group[offset:offset + env_count]
            lengths = []
            for episode in batch:
                path = np.asarray(episode["goals"][episode["closest_goal_idx"]]["reference_path"])
                lengths.append(float(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1).sum()))
            batches.append({"batch_id": f"batch_{len(batches):03d}", "episodes": batch,
                            "estimated_cost": 30.0 + max(lengths)})
    return sorted(batches, key=lambda item: (len(item["episodes"]) > 1, item["estimated_cost"]), reverse=True)


def take_batch(tasks):
    try:
        return tasks.get_nowait()
    except Empty:
        return None


def stream_batches(process, log, tasks, first_batch, input_file, startup_timeout_s,
                   ready_marker="REFERENCE_WORKER_READY", done_marker="REFERENCE_BATCH_DONE"):
    claimed = []

    def send(batch):
        if batch is not None:
            claimed.append(batch)
            write_json(input_file, claimed)
        process.stdin.write(json.dumps(batch) + "\n")
        process.stdin.flush()

    timer = Timer(startup_timeout_s, process.terminate)
    timer.daemon = True
    timer.start()
    try:
        current = first_batch
        send(current)
        for line in process.stdout:
            log.write(line)
            log.flush()
            if line.strip() == ready_marker:
                timer.cancel()
            elif line.startswith(done_marker + " "):
                batch_id = line.strip().split(" ", 1)[1]
                if current is None or batch_id != current["batch_id"]:
                    raise RuntimeError(f"Unexpected batch acknowledgement: {batch_id}")
                current = take_batch(tasks)
                send(current)
        return process.wait()
    finally:
        timer.cancel()


def run_worker(worker_id, tasks, args, gpu):
    worker_dir = args.output_dir / f"worker_{worker_id:02d}"
    worker_dir.mkdir(parents=True, exist_ok=True)
    if (worker_dir / "result.json").exists():
        raise FileExistsError(f"Preserve existing results: {worker_dir}")
    batch_file = worker_dir / "input.json"
    first_batch = take_batch(tasks)
    if first_batch is None:
        raise RuntimeError("No initial batch available for worker")
    command = [
        sys.executable, "-u", "scripts/replay_reference_batch.py", "--headless",
        "--device", "cuda:0", "--robot_name", "spot", "--num_envs", str(args.envs_per_worker),
        "--episode_folder", str(args.episode_folder), "--scene_folder", str(args.scene_folder),
        "--batch_stdin", "--output_dir", str(worker_dir),
        "--reference_stop_mode", args.reference_stop_mode,
        "--controlled_episode_timeout_s", str(args.timeout),
        "--disable_camera", str(args.disable_camera).lower(),
        "--on_demand_render", str(not args.disable_camera).lower(), "--video_stride", str(args.video_stride),
        "--warmup_steps", str(args.warmup_steps),
    ]
    if args.config is not None:
        command.extend(["--config", str(args.config)])
    if args.experience is not None:
        command.extend(["--experience", str(args.experience)])
    if args.simulation_seed is not None:
        command.extend(["--simulation_seed", str(args.simulation_seed)])
    if args.simulation_torch_deterministic:
        command.extend(["--simulation_torch_deterministic", "true"])
    repo = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=str(repo), PYTHONUNBUFFERED="1",
               WANDB_MODE="disabled", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               MKL_NUM_THREADS="4", NAVVERSE_CAMERA_RGB_ONLY="1",
               NAVVERSE_ON_DEMAND_CAMERAS="pov_camera")
    if args.simulation_torch_deterministic:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    time.sleep(worker_id * args.startup_stagger_s)
    with (worker_dir / "sim.log").open("w") as log:
        process = subprocess.Popen(command, cwd=repo, env=env, stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        launch = {"command": command, "cwd": str(repo), "worker_id": worker_id,
                  "gpu": gpu, "pid": process.pid, "started_at": time.time(),
                  "simulation_seed": args.simulation_seed,
                  "simulation_torch_deterministic": args.simulation_torch_deterministic}
        write_json(worker_dir / "launch.json", launch)
        print(f"[WORKER] id={worker_id} gpu={gpu} pid={process.pid}", flush=True)
        try:
            code = stream_batches(process, log, tasks, first_batch, batch_file, args.startup_timeout_s)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stdin.close()
            process.stdout.close()
    launch.update(exit_code=code, finished_at=time.time())
    write_json(worker_dir / "exit.json", launch)
    print(f"[WORKER] id={worker_id} exit_code={code}", flush=True)
    return launch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode_folder", type=Path, required=True)
    parser.add_argument("--episode_labels_file", type=Path, required=True)
    parser.add_argument("--scene_folder", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--experience")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--gpu_ids", required=True)
    parser.add_argument("--workers_per_gpu", type=int, default=2)
    parser.add_argument("--envs_per_worker", type=int, default=4)
    parser.add_argument("--reference_stop_mode", choices=["endpoint", "success_distance"], default="endpoint")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--warmup_steps", type=int, default=30)
    parser.add_argument("--startup_stagger_s", type=float, default=3.0)
    parser.add_argument("--startup_timeout_s", type=float, default=600.0)
    parser.add_argument("--video_stride", type=int, default=4)
    parser.add_argument("--disable_camera", action="store_true")
    parser.add_argument("--simulation_seed", type=int)
    parser.add_argument("--simulation_torch_deterministic", action="store_true")
    args = parser.parse_args()
    gpus = args.gpu_ids.split(",")
    if min(args.workers_per_gpu, args.envs_per_worker, args.warmup_steps, args.video_stride) < 1:
        parser.error("Worker, env, warmup and video counts must be positive")
    if args.timeout <= 0 or args.startup_timeout_s <= 0 or args.startup_stagger_s < 0:
        parser.error("Timeouts must be positive and startup stagger nonnegative")
    if len(set(gpus)) != len(gpus) or not all(gpu.isdigit() for gpu in gpus):
        parser.error("gpu_ids must be distinct GPU indices")
    args.output_dir = args.output_dir.resolve()
    args.episode_folder = args.episode_folder.resolve()
    args.scene_folder = args.scene_folder.resolve()
    if args.config is not None:
        args.config = args.config.resolve()
        if not args.config.is_file():
            parser.error(f"Config does not exist: {args.config}")
    labels = args.episode_labels_file.read_text().splitlines()
    if len(labels) != len(set(labels)) or not labels:
        parser.error("Episode labels must be nonempty and unique")
    episode_map = {e.episode_label: e for e in VLNEpisode.from_json_folder(args.episode_folder)}
    episodes = [episode_map[label] for label in labels]
    worker_count = len(gpus) * args.workers_per_gpu
    batches = build_batches(episodes, args.envs_per_worker)
    if len(batches) < worker_count:
        parser.error("There are fewer scene batches than requested workers")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "batches.json", batches)
    tasks = Queue()
    for batch in batches:
        tasks.put(batch)
    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [pool.submit(run_worker, i, tasks, args, gpus[i // args.workers_per_gpu])
                   for i in range(worker_count)]
        exits = [future.result() for future in futures]
    write_json(args.output_dir / "worker_exits.json", exits)
    return int(any(item["exit_code"] != 0 for item in exits))


if __name__ == "__main__":
    raise SystemExit(main())
