<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/navverse_logo_dark.svg">
    <img alt="NavVerse" src="docs/assets/navverse_logo_light.svg" width="440">
  </picture>
</p>

<p align="center">
  <b>Benchmarking robot navigation from indoor spaces to the urban outdoors.</b>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.19695">📄 Paper</a> ·
  <a href="https://umich-curly.github.io/NavVerse-Benchmark/">🌐 Website</a> ·
  <a href="https://huggingface.co/datasets/tccoin/navverse-benchmark">🤗 Dataset</a> ·
  <a href="https://umich-curly.github.io/NavVerse-Benchmark/leaderboard.html">🏆 Leaderboard</a> ·
  <a href="#quick-start">🚀 Quick Start</a> ·
  <a href="baselines/README.md">🤖 Baselines</a>
</p>

![NavVerse indoor-to-outdoor navigation benchmark](docs/assets/navverse_teaser.png)

**News**

- **2026-12-23**: NavVerse v1.1 introduces [Test500](docs/test500.md), with improved visual quality in the new scenes and higher-quality tasks.
- **2026-12-23**: GPT-6.3 Astra and Qwen4-35B-A3B join the [v1.1 leaderboard](https://umich-curly.github.io/NavVerse-Benchmark/leaderboard.html). [Submit your results here!](https://github.com/UMich-CURLY/NavVerse-Benchmark/issues/new?title=%5BNavVerse+leaderboard%5D+Result+submission&body=%23%23+Method+and+model+version%0A%0A%23%23+Task+and+scene+split%0A%0A%23%23+Evaluation+configuration+and+episode+count%0A%0A%23%23+Metrics+%28SR%2C+SPL%2C+CR%2C+ADO%2C+NSR%2C+CE%29%0A%0A%23%23+Logs%2C+videos%2C+or+result+artifact+URL%0A%0A%23%23+Contact+or+team) 🎉
- **2026-09-30**: NavVerse is released with baselines, episodes, and scenes.

NavVerse is a physics-based benchmark for evaluating how well robots find objects, follow instructions, and reach destinations across **indoor, outdoor, and connected indoor-to-outdoor environments**.

Imagine asking a robot to leave an office and find a restaurant down the street. In a single episode, it has to squeeze through doorways, stay oriented as the hallway opens onto a street, and recognize landmarks from farther away.

<p align="center">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/navverse_innout_walk.jpg">
    <img alt="A Spot robot leaves a convenience store and crosses the street to a theatre" src="docs/assets/navverse_innout_walk.webp" width="640">
  </picture>
  <br>
  <sub>innout_harvard_9: A Spot robot leaves a convenience store and crosses the street to a theatre. Video shown at 2.5x speed.</sub>
</p>

Use NavVerse to compare existing navigation models, evaluate your own agent, or generate new tasks in the same simulator.

| Component | Details |
| --- | --- |
| Environments | 200 scenes including 100 indoor, 50 urban outdoor, and 50 connected indoor-to-outdoor scenes |
| Tasks | 10,000 episodes across Object Navigation (ObjNav), Vision-and-Language Navigation (VLN), and Place Navigation (PlaceNav) |
| Simulation | Physics-based simulation with Isaac Sim and Isaac Lab across different robot embodiments |
| Baselines | Navigation policies, GPT-based agents, and oracle controllers |
| Evaluation | A shared agent interface, metrics, recorded trajectories, and optional rollout videos |
| Tools | Scene processing and automated task generation |

If NavVerse helps your research, please cite our CoRL 2026 paper:

```bibtex
@inproceedings{wu2026navverse,
  title     = {NavVerse: Benchmarking Indoor-to-Outdoor Embodied Navigation in Continuous Robot Simulation},
  author    = {Wu, Junzhe and Hu, Yue and Han, Zeyu and Chang, Po-Hsun and Dong, Yinan and Rabiei, Behrad and Lee, Junwoon and Ghaffari, Maani},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2026},
  url       = {https://arxiv.org/abs/2607.19695}
}
```

## Requirements

NavVerse needs Linux, an NVIDIA GPU and Conda. We test it on Ubuntu 24.04 with
Isaac Sim 5.1. The scene download is 281 GB, so keep room for both the archive
and the extracted scenes.

## Quick Start

From a shell with Conda available, run a single Test500 episode with a dummy agent to check your installation.

```bash
git clone https://github.com/UMich-CURLY/NavVerse-Benchmark.git
cd NavVerse-Benchmark
python -m navverse.launcher.cli setup --env-name navverse
conda activate navverse
navverse-run download
navverse-run benchmark --preset benchmark_smoke
```

The smoke test runs without video recording or remote logging. Add `--dry-run` to the benchmark command to preview the launch command without starting simulation. See the [baseline guide](baselines/README.md) for model-specific setup and evaluation.

The smoke test takes about three minutes on GPU 0 (choose another with
`--gpu-ids`). The dummy agent does not look for the goal, so `success` is 0. The
run ends with `task=benchmark backend=native run=<run_name>` and
writes the episode result to `dump/<run_name>/result.json`. For Docker, custom
data paths and other download options, see the
[installation guide](docs/installation.md).

## Tasks

| Task | Agent Input | Example | Success |
| --- | --- | --- | --- |
| ObjNav | A description of an object | "a round wall mirror" | STOP less than 1.6 m from a matching object |
| PlaceNav | A place category | "restaurant" | STOP less than 1.6 m from a matching place |
| VLN | A route instruction | "Bear right past the potted plant and go through the doorway onto the paved sidewalk. [...] stop at the restaurant." | STOP less than 1.6 m from the described destination |

ObjNav looks for an object, such as a mirror or a sofa. PlaceNav looks for a
place, such as a bank or a restaurant, instead of a single object. Distances are measured to the target's bounding box
([goal scoring](docs/goal_scoring.md)). Indoor episodes stay inside a building,
outdoor episodes stay in a city, and only indoor-to-outdoor episodes cross from
one to the other.

## Evaluate Your Own Agent

An agent is a Python class with `reset()` and `act(obs)`. It receives camera
images, the instruction and the robot pose, and returns actions such as
`FORWARD`, `TURN_LEFT` or `STOP`. Start from the
[minimal example agent](baselines/example/example_agent.py) and run it with:

```bash
navverse-run benchmark --preset benchmark_example
```

The [agent guide](docs/custom_agent.md) covers observations, actions,
registration, presets, result files and models that need their own
environment.

## Launcher

`navverse-run` is the public entry point for `setup`, `download`, `build`,
single-episode `keyboard-test`, and `benchmark`. Run it without a task for the
keyboard interface, or use an explicit task for scripts and automation:

```bash
navverse-run --list-tasks
navverse-run --list-presets
navverse-run keyboard-test  # a Test500 episode with Spot
```

See [the launcher guide](docs/launcher.md) for the full CLI and
[the baseline overview](baselines/README.md) for individual methods.

## Benchmark Evaluation

Benchmark configurations live under `baselines/presets/`. Explicit launcher
arguments override preset values; other arguments are forwarded to
`baselines/eval_navverse.py`.

```bash
navverse-run benchmark --preset benchmark_uninavid      # target instructions
navverse-run benchmark --preset benchmark_uninavid_vln  # VLN route instructions
python scripts/score_benchmark500.py dump/<run_name>/result.json
```

These presets run Test500, the improved v1.1 benchmark: 500 episodes in 25
scenes (160 indoor, 160 outdoor and 180 indoor-to-outdoor), with 250 ObjNav and
250 PlaceNav goals and a VLN route instruction for every episode.
`navverse-run download` installs its episodes and new scenes.

- **Clearer targets:** indoor goals describe recognizable objects, such as "a
  white bookcase containing books", instead of small or ambiguous ones such as a
  pen or a tray. Any matching object or place in the scene counts.
- **Higher-quality scenes:** outdoor and indoor-to-outdoor episodes use the newer
  VC Plus cities, with new storefronts, curbs, sidewalks, crosswalks and street
  objects.

The score reports SR, OSR and reference-trajectory SPL. See the
[Test500 notes](docs/test500.md) for baseline results and dataset details. The
earlier 450-episode split is still available with
[`--split-set benchmark450`](docs/launcher.md#benchmark-splits); do not compare its
results with Test500.

Available agent names are registered in `navverse/launcher/registry.py`. See
[the launcher guide](docs/launcher.md) for direct evaluator, Docker, and
SageMaker examples.

### Episode Task Generation

Start the automated task generation process for a scene:

```bash
python scripts/navverse_task_generation.py --test_scene_id <scene_id>
```

## Repository Structure

- `navverse/`: Core package containing the simulator and environment wrappers.
- `navverse_tools/`: Scene editing and task generation tools for NavVerse.
- `baselines/`: Reference implementations and distributed evaluation scripts.
- `baselines/presets/`: YAML benchmark launch configurations.
- `scripts/`: Utility scripts for task generation, evaluation, and setup.
- `episodes/`: Versioned split manifests. Full episode JSON files are distributed
  with the dataset.

## NavVerse Tools

Scene processing, task generation, dataset utilities, terrain evaluation,
and analysis tools are documented in the
[NavVerse tools README](navverse_tools/README.md). The tools also include an
[experimental real-world navigation server](navverse_tools/real_world_exp_server/README.md)
for browser and iOS-based robot experiments.

## License

NavVerse source code is licensed under [Apache-2.0](LICENSE). Other components
have separate terms:

- Isaac Lab-derived training code: BSD-3-Clause.
- Included TidyBot robot meshes: upstream MIT terms.
- Included Spot locomotion checkpoint: a project-provided model weight, separate
  from the source-code license.
- Scene datasets, Isaac Sim, and external baseline dependencies: obtained
  separately under their respective terms.

See [third-party notices](licenses/THIRD_PARTY_NOTICES.md) for sources and
license links.
