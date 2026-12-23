# Frozen protocol for Test500

This directory contains the exact seven YAML files used to validate the
500 episodes. The protocol version is `episode-quality-v3`. Episode files select
`grc.yaml`, `vcp.yaml` or `innout.yaml`; `runtime.yaml` is the physical Oracle
entrypoint. All four are complete configurations without `defaults` or `extends`.

`spot_environment.yaml` and `spot_policy.yaml` restore the fully constructed Isaac
environment and low-level policy without calling configuration constructors.
`indoor_targets.yaml` pins reviewed semantic target groups and concrete
instructions; each indoor episode pins its eligible instances and catalog hash.

The physical protocol uses seed17, deterministic Torch, .005s physics/.05s
control, 30 warmup ticks and a 300s episode budget. Cameras are enabled with a
.01m near plane. The working runtime rebuilds native physics once after scene
configuration for this protocol, before ordinary reset and warmup. Scene processes
and batch/slot assignments must be preserved for exact trace comparisons.

Object collisions remain enabled. GR people and the reviewed InNOut people are
hidden with collision disabled. The scene18 floor and Frankfurt support updates
are supplied by the versioned scene overlays. This dataset has separate navigation
meshes and does not replace the legacy scene assets or meshes.

The Oracle physically follows every reference waypoint and calls STOP at the
endpoint. Success requires STOP and body-origin distance to an eligible target's
world-space 3D AABB strictly below1.6m. Indoor goals use their reviewed semantic
group; ObjNav and PlaceNav use matching eligible instances in the scene. VLN
retains its annotated instance scope. Geometric scoring does not certify
visibility or absence of occlusion.

Standard SPL requires a validated geodesic shortest-path reference for the current
collision geometry and eligible goal set. It is unavailable for the installed500;
AABB, straight-line and reference-route lengths cannot substitute for it.
