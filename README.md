# MAP — multi-axis process-planning backends

MAP provides numerical backends for scalar fields, curved supports, toolpaths, supporting heights and Bambu printer-program assembly.

For the graphical application, FEA, installers and course materials, use [Vector3DP](https://github.com/RyanTaoLiu/Vector3DP). The GUI and FEA implementation retain their original interface authorship.

## Components

| Component | Purpose |
|---|---|
| [MultiAxisFieldGenerator](MultiAxisFieldGenerator/README.md) | Five-axis neural scalar fields. |
| [ThreeAxisCollisionGenerator](ThreeAxisCollisionGenerator/README.md) | Fixed-axis fields and collision checks. |
| [CurvedSupportGenerator](CurvedSupportGenerator/README.md) | Support fields, trees, solids and layers. |
| [external_projected_pipeline](external_projected_pipeline/README.md) | Toolpaths, supporting heights and bare export. |
| [standalone_bambu_layer_slicer](standalone_bambu_layer_slicer/README.md) | Bambu program assembly and 3MF packaging. |

Keep these component folders as siblings. Each component README describes its inputs, dependencies and CLI. Use a compatible numerical environment before running a component.

## Tested backend download

Vector3DP installers obtain the pinned, hash-verified [MAP backend release](https://github.com/neelotpal-d/MAP/releases/tag/backends-2026-11-27-r2). The interface’s `MAP_BACKEND_LOCK.json` identifies the exact archive and file inventory.

For offline use, follow the [backend download guide](INSTALLERS.md). Use the named release asset specified by the interface lock; GitHub’s automatic tag-source ZIP and current `main` checkout can differ from that tested snapshot.

## Credits and licences

See [AUTHORS.md](AUTHORS.md), [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [LICENSE_STATUS.md](LICENSE_STATUS.md) for source attribution and component terms.
