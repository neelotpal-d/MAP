# Manual setup: download Python automatically

Use the [EXE installer](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-windows-course-2026-11-30/MultiAxisPrinting-Setup-Windows.exe) for the simplest setup.
Already have Anaconda or Miniforge? Use the [existing-Conda steps](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/WINDOWS_INSTALL.md#manual-setup)
and skip this Python-download route.

Otherwise, follow the steps below in one **PowerShell** window. Expand each
command box when you reach it, then copy its commands. Download checks run
automatically; no checksum knowledge is needed.

**1. Get the application files. Already have them? Skip this step.**

Use the [shared dev2 source ZIP](https://github.com/RyanTaoLiu/MultiAxisPrinting/archive/refs/heads/dev2.zip) or an existing `dev2` clone.
Extract a ZIP and locate the folder containing `setup.py` and `launch.py`.
This source is shared by Windows, macOS and Linux. See [download choices](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/WINDOWS_INSTALL.md#manual-setup).
GitHub may ask you to sign in. After extracting a source ZIP or cloning, skip the optional release-package extraction below.
An already-extracted release `application.zip` folder also works; no second download is needed.

**2. Open PowerShell and choose your folders.**

Change `$appFolder` below to the application folder you extracted or cloned.
Use the folder containing `setup.py` and `launch.py`. Keep the same PowerShell window open.

<details>
<summary>Copy the folder commands</summary>

```powershell
$ErrorActionPreference = "Stop"
$baseFolder = Join-Path $env:USERPROFILE "MultiAxisPrinting-PortableTest"
$appFolder = Join-Path $baseFolder "app"
$toolsFolder = Join-Path $baseFolder "tools"
New-Item -ItemType Directory -Path $toolsFolder -Force | Out-Null
$env:MAMBA_ROOT_PREFIX = Join-Path $toolsFolder "mamba-root"
```

</details>


**3. Download Python. Already completed these steps? The commands reuse and check it.**

Run both command boxes in order. They download a small portable environment
manager and let it create Python. No Git, Python or Conda installation is required.

<details>
<summary>Copy the manager download commands</summary>

```powershell
$mambaArchive = Join-Path $toolsFolder "micromamba-2.10.0-0-win-64.tar.bz2"
$mambaExe = Join-Path $toolsFolder "Library\bin\micromamba.exe"
if (-not (Test-Path -LiteralPath $mambaArchive)) {
    Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-0/micromamba-win-64.tar.bz2" -OutFile $mambaArchive
}
if ((Get-FileHash -LiteralPath $mambaArchive -Algorithm SHA256).Hash -ne "6283f25f8142606d86e81a43c7103b5d4f1d5c2027e3f9d7326eff23b33930d8") {
    throw "Micromamba archive checksum failed. Stop here; keep the file for review."
}
if (-not (Test-Path -LiteralPath $mambaExe)) {
    tar.exe -xf $mambaArchive -C $toolsFolder Library/bin/micromamba.exe
    if ($LASTEXITCODE -ne 0) { throw "Micromamba extraction failed. Stop here." }
}
if ((Get-FileHash -LiteralPath $mambaExe -Algorithm SHA256).Hash -ne "f8b4284bd4eb1134122eaf93b3ea6c7be567e596de5829e1a6f478e34e41974a") {
    throw "Micromamba program checksum failed. Stop here."
}
```

</details>


<details>
<summary>Copy the Python download commands</summary>

```powershell
$bootstrapPrefix = Join-Path $toolsFolder "bootstrap-python"
$bootstrapPython = Join-Path $bootstrapPrefix "python.exe"
if (-not (Test-Path -LiteralPath $bootstrapPrefix)) {
    & $mambaExe --no-rc create --yes --prefix $bootstrapPrefix --channel conda-forge "python=3.10.20"
    if ($LASTEXITCODE -ne 0) { throw "Bootstrap Python setup failed. Keep the output and stop here." }
}
if (-not (Test-Path -LiteralPath $bootstrapPython)) {
    throw "Bootstrap environment is incomplete. Keep it and report the error; do not install over it."
}
& $bootstrapPython -I -B -c "import sys, ssl; assert sys.version_info[:2] == (3, 10); print(sys.version)"
if ($LASTEXITCODE -ne 0) { throw "Bootstrap Python verification failed. Stop here." }
```

</details>


**4. Set up the application. If its environment exists, check it instead of reinstalling.**

Setup installs and checks the native accelerators automatically.

Use the default runtime created by this recipe. For an earlier custom runtime,
use its original `--prefix` with `--check-only` instead. Wait for **Setup passed**.

<details>
<summary>Copy the application setup commands</summary>

```powershell
Set-Location -LiteralPath $appFolder
if (Test-Path -LiteralPath ".runtime\win-64") {
    & $bootstrapPython -I -B setup.py --manager $mambaExe --check-only --device auto
} else {
    & $bootstrapPython -I -B setup.py --manager $mambaExe --device auto
}
if ($LASTEXITCODE -ne 0) { throw "Application setup or verification failed. Keep the output and stop here." }
```

</details>


**5. Launch. If this copy is already open, skip this step.**

<details>
<summary>Copy the launch command</summary>

```powershell
& $bootstrapPython -I -B launch.py --installed-runtime
```

</details>


Choose **Help > Course Instructions**. On later visits, open the same application
folder in File Explorer and double-click **launch_windows.cmd**. This uses the
application runtime created by setup and does not depend on variables from an
earlier PowerShell window. Skip downloads and setup after a successful installation.
Keep the folders at their original paths. This shortcut route assumes the default
runtime created by these steps; for an earlier custom prefix, use its original launcher.

If a command fails, stop and keep the error output and existing files.

<details>
<summary>Already have an unextracted release application.zip?</summary>

Run this only between the folder commands and Python setup if using that
named release package instead of the shared source ZIP. Set a new `$appFolder`
destination and use your actual ZIP filename.

**Optional: extracting an existing 30-November release application.zip**

Using the shared source ZIP or a clone? **Skip this step.**
These commands are only for an unextracted `application.zip` from the 30-November
release. That filename means a saved application-folder snapshot; it does not
contain an installed Python environment. It is optional for manual setup.

<details>
<summary>Copy the release ZIP extraction commands</summary>

```powershell
$sourceZip = Join-Path $env:USERPROFILE "Downloads\application.zip"
if (Test-Path -LiteralPath $appFolder) {
    throw "Application folder exists. If its extraction completed, skip this step; otherwise keep it and choose a new appFolder."
}
$expectedAppHash = "c2bc30510a0f5ee7a2e472126f212909e940f857e9a6741c75cd60147228e6f9"
if ((Get-FileHash -LiteralPath $sourceZip -Algorithm SHA256).Hash -ne $expectedAppHash) {
    throw "Application ZIP checksum does not match this release. Stop here."
}
Expand-Archive -LiteralPath $sourceZip -DestinationPath $appFolder
```

</details>

</details>

<details>
<summary>Download checks, troubleshooting and technical details</summary>

This route uses official [portable micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html#windows)
and creates a small Python to run the existing application setup. Setup then
downloads the locked backend when needed, pinned dependencies and the application
runtime. Windows x86-64 and `tar.exe` are required. Use `--device cpu` instead of
`--device auto` for deliberate CPU use. This Windows release requires no separate
MSVC or CUDA Toolkit; a GPU driver is not installed here.

The commands check the release ZIP and portable-manager downloads automatically.
The release ZIP hash applies only to the named `application.zip`, not to GitHub's
source ZIP. Packages, caches and earlier attempts are retained. Do not delete
or repeatedly install over a failed environment.

Micromamba and Python are still Windows programs. If Windows or organization
policy blocks them, stop and ask IT to approve the components. These instructions
do not disable protections or change PowerShell execution policy. See
[download/security help](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/DOWNLOAD_SECURITY.md).

Command syntax, package hashes and setup dry-runs were checked. A fresh portable
dependency installation has not yet been verified; do not treat those checks as
a fresh-install or physical-printing test. See the release verification records.

Course notes update independently: [refresh the course source](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/COURSE_NOTES.md).

</details>
