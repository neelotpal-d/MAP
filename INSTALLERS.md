# MAP backend downloads

## Graphical application and FEA

Use the [Vector3DP installation guide](https://github.com/RyanTaoLiu/Vector3DP/blob/main/INSTALLERS.md) for the desktop application. GUI setup, environment creation and course instructions are maintained there.

## Backend installation for Vector3DP

Normal Vector3DP setup downloads the required MAP backend automatically and verifies its hashes. Already installed successfully? No separate backend installation is needed.

For offline installation, use the archive and lock file specified by your application’s `MAP_BACKEND_LOCK.json`. See [offline backend steps](https://github.com/RyanTaoLiu/Vector3DP/blob/main/MAP_BACKEND_DOWNLOAD.md).

The current tested backend release provides:

- [MAP-backends-2026-11-27-r2.zip](https://github.com/neelotpal-d/MAP/releases/download/backends-2026-11-27-r2/MAP-backends-2026-11-27-r2.zip)
- [MAP_BACKEND_LOCK.json](https://github.com/neelotpal-d/MAP/releases/download/backends-2026-11-27-r2/MAP_BACKEND_LOCK.json)
- [SHA256SUMS.txt](https://github.com/neelotpal-d/MAP/releases/download/backends-2026-11-27-r2/SHA256SUMS.txt)

Use the named archive matching the application lock, rather than replacing it with a changing branch or automatic GitHub source ZIP.

## Component development

Keep the five component folders together and follow their [individual README guides](README.md#components) for dependencies and commands. This backend repository does not provide the desktop application’s `setup.py` or `launch.py`.

<a id="manual-installation-optional"></a>

For manual GUI setup using an existing Conda installation, ZIP or clone, use [Vector3DP’s manual instructions](https://github.com/RyanTaoLiu/Vector3DP/blob/main/INSTALLERS.md#manual-installation-optional).
