# Goal scoring

VCP and InNOut ObjNav/PlaceNav with target instructions accept every matching
category instance loaded under the scene's `store` or `Objaverse` roots. VLN
uses the original annotated instance set. Category matching retains complete
multiword names and removes trailing numeric instance suffixes.

The success distance is the minimum 3D distance from the robot body origin to
an eligible target's world axis-aligned bounding box. Scene scaling and ground
translation apply before computing bounds. Success requires STOP and a distance
strictly below 1.6 m; OSR records whether the distance qualified at any measured
state. Visibility and obstruction are not checked by this geometric criterion.

Scoring candidates do not modify episode goals, selected GT or reference paths.
The numeric `closest_goal` metric still indexes the original reference goals.
The `goal_scoring.closest_target_instance` payload/result field identifies the
actual closest scoring target, including an unannotated same-category instance.
`goal_scoring` also records goal scope, threshold and distance/SPL definitions.

## Standard SPL

SPL is `S * L / max(L, P)`: binary task success `S`, shortest navigable distance
from the actual initial position to the complete eligible goal set `L`, and
actual traveled trajectory length `P`. The dataset score is the mean over every
evaluated episode. This follows the [SPL definition](https://vladlen.info/papers/navigation-evaluation.pdf).

Standard SPL never uses initial AABB/Euclidean distance, a reference trajectory's length,
or the shortest successful replay as a substitute for `L`. AABB distance still
defines task success; it is independent of the SPL reference distance.

The runtime accepts a precomputed `info.geodesic_distance` only when
`info.geodesic_distance_metadata` provides:

- `source: navmesh_shortest_path`;
- the actual initial body `start_position`;
- `goal_set_sha256`, obtained from `navverse.spl.goal_set_signature` for all
  eligible instances and the same task scope;
- `navmesh_sha256`, matching the scene's navigation mesh binary.

The navigation mesh metadata must also contain
`collision_geometry_validated: true` and a `scene_files_sha256` dependency map
covering the episode scene and the collision assets used to build the mesh.
These declarations require an actual geometry audit: a mesh excluding physical
obstacles is not an admissible geodesic reference. Compute `L` with a genuine
shortest-path query over the full eligible goal/viewpoint set; do not insert a
previous route's length or mark an old mesh validated without checking it.

Missing or mismatched references produce JSON `spl: null`,
`spl_available: false` and an explicit `spl_unavailable_reason`. NPZ measurement
arrays encode unavailable entries as NaN. Aggregation reports availability
counts and returns no SPL mean unless every episode has a valid value.
The unverified SoftSPL implementation has been removed.

Existing episodes without this geodesic provenance need shortest-path data
before SPL can be reported. Historical AABB/reference-based SPL values are
withdrawn; frozen raw experiment records remain unchanged as evidence.

## Reference-trajectory SPL for benchmark500

v1.1 reports benchmark500 SPL with the reference trajectory recorded in each
episode, because its scenes have no certified geodesic references. `L` is the
length along `goals[].reference_path` from the episode start to the first point
whose body position lies within 1.6 m of an eligible goal AABB. `S` and `P` are
unchanged. Report it as "SPL (reference trajectory)" and do not compare it with
geodesic SPL. The runtime field `spl` stays `null`.

`episodes/benchmark500_ref_traj.json` stores `L` for the target and VLN scopes.
Score a complete run with `python scripts/score_benchmark500.py result.json`.

- Reference trajectories are not guaranteed to be shortest. With target
  instructions, another eligible instance can be closer than the annotated one,
  so `L` can overestimate the shortest distance and raise SPL.
- `goals[].path_length` is not used. In 98 outdoor episodes it still describes a
  superseded route.
- `grCommercial_scene15_7`, `_20` and `_31` have no reference length in the VLN
  scope. They stay in the 500-episode mean and contribute 0 unless successful,
  in which case scoring fails instead of guessing a length.
- `grCommercial_scene1_5` has a recorded start 1.57 m from one annotated goal,
  inside the success region, so `L` is 0. A success there contributes 0 SPL
  unless the robot has not moved.

Historical offline fix3 reports final-distance success without requiring STOP.
Its metadata explicitly sets `success_requires_stop=false`; live benchmark
success retains STOP. Compare distances and task scope directly, and distinguish
these success definitions when comparing historical scores.
