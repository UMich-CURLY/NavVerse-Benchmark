# SG-VLN

SG-VLN builds a metric RGB-D map, detects candidate objects with GroundingDINO
and SAM, and plans exploration and object approach with a scene graph. Its agent
is registered as `SGImagineNav`, after the
[SGImagineNav paper](https://arxiv.org/abs/2508.06990). The default configuration
runs locally and does not call an LLM API.

## Setup

Run the agent in the NavVerse simulator environment:

```bash
pip install -r baselines/sg_vln/requirements.txt
```

Download Grounded-Segment-Anything and its two checkpoints (about 3.3 GB):

```bash
GSA=baselines/submodules/Grounded-Segment-Anything
git clone https://github.com/IDEA-Research/Grounded-Segment-Anything "$GSA"
git -C "$GSA" checkout 126abe6
wget -P "$GSA" https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
wget -P "$GSA" https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth
```

To use an existing checkout, set `GSA_PATH` to its absolute path. The CLIP and
BERT weights are downloaded to the Hugging Face cache on first use.

## Run

```bash
navverse-run benchmark --preset benchmark_sgvln
```

The agent needs RGB, metric depth, and camera and body poses from the simulator.
It supports ObjNav and PlaceNav target instructions, not VLN route instructions.
Plan for about 25 GB of GPU memory per agent and 20 GB per simulator. Override
the preset's reservations with `SGVLN_AGENT_VRAM_GB` and `SGVLN_SIM_VRAM_GB`.

## Acknowledgments

The mapping and planning utilities adapt code from ConceptGraphs and
Object-Goal-Navigation. See the
[third-party notices](../../licenses/THIRD_PARTY_NOTICES.md).
