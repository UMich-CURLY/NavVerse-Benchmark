# NavVerse Launcher

`navverse-run` provides `setup`, `download`, `build`, `keyboard-test`, and
`benchmark`. It supports a keyboard-driven selector when invoked without a task
and a stable command-line interface for automation.

Before installing the package, use the module entrypoint:

```bash
python -m navverse.launcher.cli setup --env-name navverse
```

After setup, inspect the available interface with:

```bash
navverse-run --list-tasks
navverse-run --list-presets
navverse-run benchmark --help
```

Every explicit task accepts `--dry-run`. This resolves the task and backend and
prints the generated command without running it.

## Setup, download, and build

```bash
navverse-run setup --env-name navverse
navverse-run download
navverse-run download --raw
navverse-run build --image umich-curly/navverse:latest
```

The release downloader installs the runtime layout under `navverse_data/` by
default and updates `SCENE_FOLDER` and `EPISODE_FOLDER` in `.env`. `setup`,
`download`, `build`, and `keyboard-test` are native host tasks; only `benchmark`
supports the Docker and SageMaker backends.

## Benchmark presets and precedence

Benchmark presets are packaged YAML files under `baselines/presets/`:

```bash
navverse-run benchmark --preset benchmark_uninavid
navverse-run benchmark --preset benchmark_longnav \
  --split-set benchmark500_placenav --gpu-ids 0,1,2,3
```

Use `--config path/to/preset.yaml` for an external YAML file. Preset inheritance
is resolved first, environment-backed preset values are applied next, launcher
options override those values, and remaining evaluator arguments are appended
last. The evaluator therefore receives explicit command-line values after
preset defaults.

The same preset format can be used directly:

```bash
python baselines/eval_navverse.py --preset benchmark_streamvln \
  --episode_labels benchmark500 --gpu_ids 0,1
python baselines/eval_navverse.py \
  --config baselines/presets/benchmark_uninavid.yaml
```

`--split-set` selects a manifest under the configured episode folder. When a
split's episode JSON files live in an isolated subdirectory, the evaluator
resolves that directory before starting workers. Baseline presets use
`benchmark500` unless you select another split. To run only some of its episodes,
add their labels: `--split-set benchmark500:innout_harvard_9,vcp_harvard_0`.

## Several episodes per simulator

```bash
navverse-run benchmark --preset benchmark_gpt --split-set benchmark500 \
  --gpu-ids 1,2,3,4 --envs_per_sim 4 --sim_vram_gb 45
```

`--envs_per_sim N` runs N episodes of one scene at the same time in each simulator
process, with one robot and one agent instance per episode. It works with every
agent and needs the Spot robot. A physics step takes about as long for several
robots as for one, while further simulator processes on the same GPU slow each
other down. Two processes with three robots each ran about 1.4 times as
many robot steps per second as six single-robot processes on one RTX PRO 6000.

- **Independent episodes.** Robots do not collide with each other, and each camera
  image hides the other robots. Every episode has its own clock, measures, time
  limit and termination.
- **Waiting for an agent.** An episode whose agent is still thinking is held: its
  robot is put back to the same state after every physics step, while the other
  episodes keep moving. This follows the single-episode rules, so
  `--pause_sim_while_agent_thinks` means the same in both modes.
- **Refilling.** When an episode ends, its place takes the scene's next episode
  without waiting for the others. A new scene starts when all places are free.
- **Resources.** N agents run in each worker, so `--agent_vram_gb` must cover all of
  them when the agent loads its own model. Agent servers use `base port + worker *
  N + place`.

Results are comparable with, but not bit-identical to, single-episode runs: legged
contact dynamics amplify tiny numerical differences, which also happens between
two single-episode runs whose episodes are executed in a different order. On
100 Test500 episodes, the discrete Oracle succeeded in 48 with one episode per
simulator and in 46 with four, with three falls in both.

## Benchmark splits

```bash
navverse-run benchmark --preset benchmark_uninavid_vln
```

`benchmark500` uses the improved Test500 episodes and 500 GPT-6.2 Sol route
instructions. The split manifest also selects its updated scene directory. See
the [Test500 dataset notes](test500.md) for its scene and scoring settings.

The earlier `benchmark450` split needs the original `vc_apr14/` scenes from the
[April 14 archive](https://huggingface.co/datasets/tccoin/navverse-benchmark/blob/main/navverse_v1_apr14.tar.gz).

## Interactive keyboard test

Use `keyboard-test` to test one episode in the Isaac Sim GUI with keyboard
controls, without starting a navigation agent or socket server. It defaults to
the Test500 episode `benchmark500:innout_harvard_9` and the Spot embodiment. In the
interactive launcher, leave the episode field blank to browse dataset family,
scene, and episode ID. The simulator UI can switch episodes after startup.

Spot loads its low-level locomotion policy; this task still does not start a
navigation agent. Use `--robot-name turtlebot` if you want to avoid that policy.

```bash
navverse-run keyboard-test
navverse-run keyboard-test --episode-label benchmark500:grCommercial_scene15_0
navverse-run keyboard-test --episode-label benchmark500:grCommercial_scene15_0 \
  --episode-folder /path/to/navverse_data/episodes \
  --scene-folder /path/to/navverse_data \
  --robot-name spot
navverse-run keyboard-test --dry-run
navverse-run keyboard-test --episode-label benchmark500:grCommercial_scene15_0 --dry-run
```

The episode and scene folders default to `EPISODE_FOLDER` and `SCENE_FOLDER`
from `.env`, falling back to `navverse_data/episodes` and `navverse_data`.
The keyboard-test process runs in a temporary working directory so its
generated Isaac `settings.json` does not replace a repository file.

Benchmark episodes can carry `target_type: obj|place` and an `instructions`
list. Each item has `instruction_type: target|vln` and
`instruction_content`. A `target` instruction names the object or place;
`vln` contains a route description only when one exists. Select the text to
send with `--instruction_type target` (the default) or `vln`. The evaluator
passes each episode's `target_type` to the agent independently, so mixed
ObjectNav and PlaceNav splits can run in one launch. Selecting `vln` for an
episode without a route description fails explicitly.

## Docker

Docker uses the same resolved benchmark command and mounts the parent repository
plus any external episode or scene roots read-only:

Install and configure NVIDIA Container Toolkit's `nvidia` runtime on the host.
The launcher enables that runtime and graphics capabilities because Isaac Sim
needs Vulkan as well as CUDA; `--gpus` alone may leave Vulkan drivers unavailable.

```bash
navverse-run benchmark --preset benchmark_smoke \
  --backend docker --image umich-curly/navverse:latest --dry-run
```

## SageMaker

SageMaker requires an ECR image, scene input prefix, execution role, and output
bucket. Credentials remain in the normal AWS configuration and are never stored
in launcher YAML:

```bash
navverse-run benchmark --preset benchmark_uninavid \
  --backend sagemaker \
  --image <account>.dkr.ecr.<region>.amazonaws.com/navverse-benchmark:<tag> \
  --scenes-s3-uri s3://<bucket>/navverse/scenes/ \
  --sagemaker-role-arn arn:aws:iam::<account>:role/<role> \
  --sagemaker-bucket <bucket> \
  --dry-run
```

The container entrypoint reads the resolved config channel from
`/opt/ml/input/data/config`, prepares the scene and optional UniNaVid channels,
and writes outputs to `/opt/ml/model`.

## Migration from legacy launch presets

`baselines/launch_preset.sh` and `configs/launch/` are removed. Replace:

```text
bash baselines/launch_preset.sh <preset>
```

with:

```text
navverse-run benchmark --preset <preset>
```

The launcher provides evaluation workflows. Set up the original LongNav-R1
policy with `bash baselines/longnav_r1/setup.sh`; see its adapter README for
standalone inference and external-server configuration.
