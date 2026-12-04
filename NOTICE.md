# Sources and licenses

This repository combines the CuttingWorldModel and CuttingGpuBackend source
histories. Vendored and patched dependencies retain their upstream licenses:

- SuperMimic-Reproduced: `third_party/supermimic/LICENSE`.
- SliceIt task code: `third_party/sliceit/LICENSE`.
- DiSECt/DFlex: `backends/mujoco/third_party/disect/LICENSE.md`.
- Controller/KDL implementation: `backends/mujoco/licenses/`.
- DP3 XYZ point encoder: `cutting_world_model/vendor/dp3/LICENSE` (MIT);
  pinned revision and extraction details in that directory's `SOURCE.json`.
- Optional pytorch-mppi and arm-pytorch-utilities: MIT, distributed with their
  installed packages; revisions are in `requirements/baselines.txt` and SOURCES.
- External SliceIt, controller, ROS and tf2rl checkouts: licenses in each pinned
  upstream repository. Their source changes are in `integrations/sliceit/patches/`.

The public DiSECt dataset is distributed separately under CC BY-NC 4.0.
Robot meshes, datasets, generated scenes and trained weights are prepared
outside Git. Source links and revisions are in [SOURCES](docs/reference/SOURCES.md).

Explicit hardware asset exception: `hardware/real_platform` includes the user-supplied
platform CAD, recovered UR10e collision geometry and current pose visual snapshots.
UR10e upstream license is retained under `hardware/real_platform/licenses`.
The preview cucumber is derived from the separately licensed DiSECt food asset;
its CC BY-NC 4.0 restrictions still apply. `hardware/nakiri` is a photo/measurement-based
approximation generated in this project, not an IKEA manufacturer CAD.
Datasets, training outputs and checkpoints remain outside Git.
