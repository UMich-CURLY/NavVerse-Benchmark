# Test500 (benchmark500)

Test500 improves on `benchmark450` in two ways:

- **Targets:** small or ambiguous indoor goals such as pens, trays and counters
  are replaced by recognizable objects with short descriptions. PlaceNav goals
  name a place category, and any matching instance in the scene counts.
- **Scenes:** outdoor and indoor-to-outdoor episodes use the newer VC Plus
  cities, with new storefronts, curbs, sidewalks, crosswalks and street objects.

The physical Oracle completed all 500 reference routes.

The `benchmark500` selectors use `test500-physical-v3-vln-gpt-6.2-sol-integrated-usd`. Its
500 labels, scenes, goals, and reference routes come from the input snapshot
accepted by the physical Oracle. It adds a GPT-6.2 Sol route instruction to
each episode and preserves each original target instruction. There are 160
indoor, 160 outdoor and 180 InNOut episodes, with 250 ObjNav and 250 PlaceNav.

`navverse-run download` installs this split with the v1.1 data update.
`episodes/benchmark500_manifest.json` pins the 25 episode files, seven frozen
configuration files, updated scene entries and navigation meshes. Test500 reads
its meshes from `navverse_data/episodes/test500/scene_data`, where relative links
lead to the shared scene assets.

The scene updates are stored in separate USD entry files next to the originals:
`start_result_navigation_test500.usd` for indoor Scene 18 and
`*_innout_test500.usd` for Austin, Barcelona, Bratislava, Brussels, Frankfurt,
Harvard, Las Vegas and UMass. The update adds files without replacing any base
scene, so `benchmark450` keeps its original scenes.

`episodes/split_manifest.json` explicitly selects this episode folder and its
scene folder for all six `benchmark500` selectors. The baseline launcher applies
both paths before starting evaluation. With the dataset installed, launch
UniNaVid with VLN instructions.

```bash
navverse-run benchmark --preset benchmark_uninavid_vln
```

Use `benchmark_uninavid` to evaluate the target instructions.
The same routing applies to `_indoor`, `_outdoor`, `_innout`, `_objnav` and
`_placenav`. Each episode selects a complete configuration under
`configs/episode_quality_v2`. Those files do not inherit base configurations.

Before those eight InNOut entries were renamed, the physical Oracle validation of
the packaged data completed with 500/500 STOP successes,
500/500 ordered GT coverage, 500 decoded videos and exact recorded
physical/initialization histories against the accepted baseline. Standard SPL
is unavailable because certified geodesic references have not been prepared.

## Baseline results

Each row covers all 500 episodes. SPL uses the
[reference trajectory](goal_scoring.md#reference-trajectory-spl-for-benchmark500).

| Method | Instruction | SR | OSR | SPL (ref. traj.) |
|---|---|---:|---:|---:|
| GPT-6.3 Astra | target | 59.8 | 63.2 | 33.8 |
| Qwen4-35B-A3B | target | 34.6 | 42.2 | 17.2 |
| LongNav-R1 | target | 27.4 | 41.4 | 10.2 |
| UniNaVid | target | 13.8 | 19.6 | 5.6 |
| PoliFormer | target | 4.8 | 18.4 | 1.3 |
| SG-VLN | target | 3.6 | 20.0 | 1.0 |
| StreamVLN | vln | 12.2 | 19.2 | 7.6 |
| UniNaVid | vln | 6.8 | 15.4 | 1.8 |
| InternVLA-N1 | vln | 5.2 | 9.6 | 1.8 |

All runs use seed 17 and pause the simulator during policy inference. After each
action, GPT-6.3 Astra and Qwen4-35B-A3B wait up to 5 s of simulated time for the
robot to settle within 0.02 m and 1°, with at most 150 decisions per episode. The
other methods wait up to 2 s, with tolerances of 0.05 m and 5°.

## Dataset notes

The original dataset scene JSONs remain available for legacy450 and the other
splits. This matters because 27 labels are shared with legacy450. Benchmark500's
labels are still a subset of `test_set.txt`; its revised episode definitions are
versioned separately from the historical test definitions.
