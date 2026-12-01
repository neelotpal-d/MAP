# MAP — multi-axis process-planning tools

## Install and launch

### Recommended: use the interface installation packages

For the complete GUI, FEA and end-to-end workflows, choose the installer for
your operating system from the table below.

| Platform | Package | Start |
|---|---|---|
| Windows x86-64 | [MultiAxisPrinting-Setup-Windows.exe](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Windows.exe) (recommended) · [Manual setup](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/WINDOWS_INSTALL.md#manual-setup) | Open the EXE, choose **Install / Check**, then **Launch interface**. |
| macOS 14+, Apple Silicon or Intel | [MultiAxisPrinting-Setup-macOS.zip](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-macOS.zip) | Extract the whole ZIP, open **Install MultiAxisPrinting.app**, then launch **MultiAxisPrinting.app** from your user Applications folder. |
| Linux x86-64 | [MultiAxisPrinting-Setup-Linux.sh](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-course-2026-12-01/MultiAxisPrinting-Setup-Linux.sh) | Run `bash MultiAxisPrinting-Setup-Linux.sh` in Terminal, then open **MultiAxisPrinting** from the application menu. |

**Mac installer: two entry points, the same setup.** **Install MultiAxisPrinting.app** is a clickable wrapper that opens Terminal. **Install MultiAxisPrinting.command** runs the same installer through Bash. Both install the same code, dependencies and destination. If Finder reports **“The file can’t be found”** for the `.app`, open Terminal, type `bash` followed by a space, drag **Install MultiAxisPrinting.command** into Terminal, and press Return. Keep the complete extracted folder together: the `.command` uses the installer and payload inside the `.app` bundle. After setup, launch **MultiAxisPrinting.app** from `~/Applications`; that is the installed application, not the installer.


Downloads from the interface repository require a GitHub account with access.

Course notes can be refreshed independently; see the course-notes section below.

**Windows, macOS and Linux installers:** setup creates a dedicated Miniforge/Python
environment and installs the pinned dependencies. You do not need to install
Conda/Python separately or activate an environment manually. Mac setup may request
Apple Command Line Tools. Windows/Linux use verified prebuilt native accelerators
and select usable NVIDIA CUDA with CPU fallback; Mac profiles use CPU.

Linux download: [installer and installation notes](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/interface-course-2026-12-01).
Run `bash "$HOME/Downloads/MultiAxisPrinting-Setup-Linux.sh"` using the path to
your downloaded file. See [Linux setup details](INSTALLERS.md#linux-installer).

### Backend downloads

Setup obtains the fixed, hash-verified [MAP backend release](https://github.com/neelotpal-d/MAP/releases/tag/backends-2026-11-27-r2)
automatically and reuses verified installed source on later launches. No manual
backend copying is needed for normal installation. For local ZIP/offline-source
options, use the [backend guide](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/MAP_BACKEND_DOWNLOAD.md).
See the matching [Windows verification](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-course-2026-12-01/VERIFICATION.json) · [macOS verification](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-course-2026-12-01/VERIFICATION.json)
or [Linux verification record](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-course-2026-12-01/VERIFICATION.json) for the downloaded version.

### Downloads, installed files and later launches

The setup packages include the interface, starter models and local documentation.
Setup obtains the locked MAP backends from MAP Releases and pinned dependencies
from conda-forge/PyPI and the official PyTorch wheel indexes. All three platform installers
also install Miniforge; the manual/source fallback uses an existing manager.

| Platform | Default installed application root | Launch again |
|---|---|---|
| Windows bootstrap | `%LOCALAPPDATA%\MultiAxisPrinting\versions\<release-id>\` | **MultiAxisPrinting** Desktop/Start-menu shortcut; its Properties show the exact source root. |
| macOS bootstrap | `~/.local/share/multiaxisprinting/versions/<release-id>/` | `~/Applications/MultiAxisPrinting.app`; `current-app.txt` in the installation base identifies the active source root. |
| Linux bootstrap | `~/.local/share/multiaxisprinting/versions/<release-id>/` (or the selected/XDG base) | **MultiAxisPrinting** application-menu entry; `current-app.txt` identifies the active root. |
| Manual/source ZIP | The folder where you extracted `application.zip` | From that folder, `python launch.py --installed-runtime`. |

Windows can use the destination selected in setup; Linux accepts `--destination`.
Mac/Linux setup can use a custom `MULTIAXIS_INSTALL_DIR`. Python lives in the application root's `.runtime/`;
`.runtime/selection.json` records the active interpreter. Starter models are in
`MultiAxisPrinting-dev/data/mesh/`. Use **File → Run reports…** for generated
results/logs; project saves and final exports use the destination you choose.

See [download sources, folder locations and launch instructions](INSTALLERS.md)
for each component, Finder/File Explorer navigation, caches, setup/launch logs
and manual/offline installation.

### Manual/source installation (fallback)

**1. Already have Anaconda or Miniforge? Skip installing Conda and reuse it.**
Otherwise, use the [Miniforge instructions](INSTALLERS.md#step-1-install-miniforge-once).
On Windows, [manual setup with automatic Python download](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/WINDOWS_PORTABLE_STEPS.md) is also
available without an existing Git, Python or Conda installation.

**2. Get the application files: ZIP or clone.**

Choose one method. **Already have the application files? Skip downloading and use that folder.**

| Method | Do this |
|---|---|
| Source ZIP — all platforms | [Download the dev2 source ZIP](https://github.com/RyanTaoLiu/MultiAxisPrinting/archive/refs/heads/dev2.zip), or select **dev2 > Code > Download ZIP** in the interface repository. Extract it. |
| Git clone | Run the command below in the folder where you keep source code. |

The same source ZIP or clone is used on Windows, macOS and Linux. Setup selects
the matching environment and accelerators. Already have a complete folder from
a release file named `application.zip`? Use it and skip downloading again.

```text
git clone --depth 1 --single-branch --branch dev2 https://github.com/RyanTaoLiu/MultiAxisPrinting.git
```

Use the application folder containing `setup.py` and `launch.py`. A GitHub ZIP
adds an outer `MultiAxisPrinting-dev2` folder; open that inner application folder.
A clone creates `MultiAxisPrinting` under the current folder. Use its actual path
in the commands below. Keep existing projects and other installations intact.

**3. Create the application environment.** Open **Anaconda Prompt / Miniforge Prompt**
on Windows, or your Conda-enabled **Terminal** on Mac/Linux. Run `conda activate base`,
then change to the application folder you downloaded or cloned.

For example, use `cd /d "%USERPROFILE%\MultiAxisPrinting"` in Windows Command Prompt,
or `cd "$HOME/MultiAxisPrinting"` on Mac/Linux. Replace that path if your files are elsewhere.

```text
python setup.py --device auto
```

Already set up this folder's runtime? Use `python setup.py --check-only --device auto`
instead. Wait for **Setup passed**. Setup creates a separate application environment
and installs/checks its dependencies and native accelerators automatically. If it
fails, stop and keep the existing files and error output.

**4. Launch.** After setup passes, run:

```text
python launch.py --installed-runtime
```

On later visits, activate `base`, change to the same application folder and run
only the launch command. Skip downloading and setup after a successful installation.
See [manual setup details](INSTALLERS.md#manual-installation-optional) and
[simple Windows steps](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/WINDOWS_INSTALL.md#manual-setup). Keep the application/runtime at their original paths.


For backend-only development or component CLIs, keep the component folders as
siblings and use a compatible numerical environment. Read each component README
for its inputs, dependencies and CLI. The existing commands from this repository
root remain available below.

The uploaded MAP backend ZIP and its `MAP_BACKEND_RELEASE.json` identify the
exact tested source with maintenance patches. GitHub's automatic source archives
at the coordination tag may differ; use the named release artifact to reproduce
the installer backend. The repository's `MAP_BUNDLE.json` retains the original
17 November source-snapshot provenance and maintenance history.

MAP provides backend algorithms for neural-field slicing, support generation,
toolpaths, supporting heights and printer-program export. Current interface
installers obtain their exact tested backend from [MAP Releases](https://github.com/neelotpal-d/MAP/releases/tag/backends-2026-11-27-r2).
GUI and existing FEA functionality are provided by
[MultiAxisPrinting/dev2](https://github.com/RyanTaoLiu/MultiAxisPrinting/tree/dev2).

| Directory | Purpose |
|---|---|
| `MultiAxisFieldGenerator/` | Five-axis neural scalar-field optimization |
| `ThreeAxisCollisionGenerator/` | Fixed-axis field optimization and collision checks |
| `CurvedSupportGenerator/` | Support field optimization, routing, solids and layers |
| `external_projected_pipeline/` | Layer-to-path planning, heights and bare export |
| `standalone_bambu_layer_slicer/` | Bambu program assembly and 3MF packaging |

Keep these directory names and sibling layout. Read each component README for
its inputs and CLI. After manual setup, activate the application environment
using the commands in [INSTALLERS.md](INSTALLERS.md#manual-installation-optional).
From the application folder containing these components, run:

```text
python -m MultiAxisFieldGenerator --help
python -m ThreeAxisCollisionGenerator --help
python -m CurvedSupportGenerator --help
python -m external_projected_pipeline --help
python -m external_projected_pipeline doctor
```

See AUTHORS.md for authorship details. Original SIREN, Bambu-derived
and other third-party authorship/licences remain applicable; see
THIRD_PARTY_NOTICES.md and LICENSE_STATUS.md. Generated results, checkpoints and runtime environments are stored separately from source.

## Current course notes: all platforms

**Course notes are shared across Windows, macOS and Linux.** The current notes, screenshots and exercise links are maintained in the [course source](https://github.com/RyanTaoLiu/MultiAxisPrinting/tree/dev2/course_reporting). For notes-only changes, [refresh the course reading copy](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/COURSE_NOTES.md) without reinstalling the application. Installer downloads retain the application and offline guide snapshot recorded for their release.
