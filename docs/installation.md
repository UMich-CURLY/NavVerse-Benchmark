# Installation

Set up NavVerse natively with Conda or build the Docker image, then download the
data.

## Option 1: Conda

The setup task creates a Conda environment and installs NavVerse, PyTorch,
Isaac Lab/Sim, and the runtime data tooling:

```bash
python -m navverse.launcher.cli setup --env-name navverse
```

## Option 2: Docker

The Docker recipe installs system dependencies and Isaac Sim. Install the
NVIDIA Container Toolkit to enable GPU acceleration.

Build the warmed image from the repository root. The build task needs only
Python 3.10 or newer, so you do not have to install NavVerse on the host first:

```bash
python -m navverse.launcher.cli build --image navverse-release:local
```

Running benchmarks through the launcher's Docker backend
(`--backend docker`) also needs PyYAML on the host (`pip install pyyaml`).

Set `NAVVERSE_DATA_DIR` to the dataset directory installed in
[Data Download](#data-download), then launch the image with Docker Compose. Compose mounts the data read-only and writes results
to `NAVVERSE_OUTPUT_DIR` (default `dump`):

```bash
docker compose -f docker/docker-compose.yml run test
```

## Data Download

Install the runnable scenes and episodes into `navverse_data`:

```bash
navverse-run download
```

The downloader retrieves `navverse_v1_july23.tar.gz`, its SHA-256 file, and the
`episodes/` data from
[`tccoin/navverse-benchmark`](https://huggingface.co/datasets/tccoin/navverse-benchmark),
verifies the archive, extracts it, checks all scene and navmesh families,
applies the v1.1 Test500 update, and updates `SCENE_FOLDER` and
`EPISODE_FOLDER` in `.env`. A custom destination can be selected with
`--output-dir`; pass the same directory later through `--scene_folder` or set
both paths in `.env`. Use `--skip-episodes` only when installing the base
scene assets without benchmark tasks. Run `navverse-run download` again to add
the v1.1 update to an existing installation.

The installed layout is:

```text
navverse_data/
├── vc_plus/
├── grscenes_commercial/
├── navmesh/
├── episodes/
└── nvidia -> vc_plus/nvidia
```

Keep enough free space for both the downloaded archive and extracted data
during installation. To download the raw repository snapshot instead, use
`navverse-run download --raw`; raw mode intentionally skips packaged
`navverse_v1_*` scene releases unless explicit `--include` patterns are
provided.
