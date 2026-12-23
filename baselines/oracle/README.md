# Reference-path oracles

Oracle follows the reference waypoints stored in each episode. The discrete
variant uses the same reference path but emits the public discrete actions.
Neither variant requires model weights.

```bash
python -m navverse.launcher.cli setup --env-name navverse
navverse-run benchmark --preset benchmark_oracle_gt
navverse-run benchmark --preset benchmark_oracle_gt_discrete
```

## Parallel generation-reference replay

For physical reference-path checks, use the generation follower and an independent
episode state for every robot slot. Each simulator process batches episodes from
the same scene; robots share static geometry and have inter-environment collisions
filtered. A slot's STOP, timeout, metrics and trajectory are independent of other
slots. Workers claim the next scene batch from a shared queue when ready; scene
remainders may use fewer slots. Startup has a 600-second deadline.

```bash
python scripts/run_reference_replay_workers.py \
  --episode_folder data/episodes --episode_labels_file data/test_labels.txt \
  --scene_folder data --output_dir runs/reference_replay \
  --gpu_ids 0,1,2,3 --workers_per_gpu 2 --envs_per_worker 4 \
  --reference_stop_mode endpoint --timeout 300
```

`endpoint` follows the stored path until the generation follower reports arrival.
`success_distance` issues STOP at the evaluator's success distance. Compare them
in separate output directories. Both preserve the stored goal index and path;
neither mode inserts recovery routes. Each slot saves `result.json`, per-control-tick
`agent_state.npz`, and a camera video (unless `--disable_camera` is supplied).
Worker logs include process/GPU assignment, batch membership, initialization states
and effective follower parameters. Video frames are sampled every four control
ticks by default; trajectories retain every tick. Robot visuals are hidden in
camera-enabled parallel replay, so nearby slots do not appear in one another's
videos. This changes USD visibility only; the robots keep their physical bodies.

Use `--disable_camera` for physical trajectory checks that do not need RGB. This
keeps the controller and physics settings while avoiding RTX camera initialization.
