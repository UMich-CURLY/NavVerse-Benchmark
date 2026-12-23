# Fixed episode quality protocol

`runtime.yaml` is the physical Oracle entrypoint. `grc.yaml`, `vcp.yaml`, and
`innout.yaml` are complete scene-generation configurations. They contain no
`defaults`, `extends`, or references to the ordinary base configurations.

`spot_environment.yaml` and `spot_policy.yaml` store the fully constructed Isaac
environment and low-level policy settings. Loading restores their typed state
without calling configuration constructors or `__post_init__`. Their import
paths identify configuration types and runtime functions, not inherited values.
Use only trusted local snapshots.

The POV near plane is 0.01 m. Its 0.5 m forward offset, height, rotation, intrinsics,
resolution, and far plane are unchanged. The third-person camera is unchanged.
Robot limits, actual object collision, and physical terminations remain enabled.
GR people remain hidden with collision disabled. Environment seed is 17, physics
period 0.005 s, control decimation 10, warmup 30 control ticks, and episode timeout
300 simulated seconds. Deterministic Torch does not guarantee identical PhysX
trajectories across slots or GPUs.

Generation proposals use their scene-specific planning and sampling settings.
The generator's native success is only a preliminary check. Dataset acceptance
and independent Oracle validation use the same physical reference replay and
task-generation follower. STOP occurs after reaching the
path endpoint. Success additionally requires body-point-to-world-AABB distance
strictly below 1.6 m. Original GT coverage is recorded separately. SPL requires
a validated geodesic shortest-path reference; without it SPL is unavailable.

New GR episodes explicitly opt into `goal_scoring_version: category_aabb_v1`.
Existing episodes, including legacy450, retain their current scoring path and
ordinary configuration. Generate candidates into isolated output directories;
never replace canonical JSON files or legacy450 in place.

Record hashes for all six YAML files, source code, policy checkpoint, scene assets,
navmesh and actual runtime settings with every evaluation. Changes create a new
protocol version and require independent physical validation.
