# Windows setup without the application or Miniforge installer

For normal Windows installation, use the [recommended EXE installer](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-windows-course-2026-11-30/MultiAxisPrinting-Setup-Windows.exe). Use this separate guide when that installer cannot be used.

Follow these numbered steps in order. They use a portable **micromamba** manager
to download Python and create the application environment. Git, an existing
Python installation and an existing Conda installation are not required.

This route avoids the MultiAxisPrinting and Miniforge installer EXEs. It still
runs Windows programs, including `micromamba.exe` and `python.exe`. Windows or
organization policy can block those too; if it does, keep the error and ask IT
to approve the components. These steps do not disable protections or change
PowerShell execution policy. See [download/security guidance](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/DOWNLOAD_SECURITY.md).

Use Windows x86-64. Do not move an environment after creating it. Keep all
existing projects, model inputs, checkpoints, outputs and earlier installations.

**1. Download the application ZIP. If you already have this same ZIP, skip the download.**

Open [application.zip](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/download/interface-windows-course-2026-11-30/application.zip)
in your browser and save it in **Downloads**. Sign into GitHub with an account
that has access to the interface repository if requested. The named release is
[Windows course release, 30 November 2026](https://github.com/RyanTaoLiu/MultiAxisPrinting/releases/tag/interface-windows-course-2026-11-30).

The browser download handles repository access; the remaining steps download
the public manager and environment packages automatically. Do not download or
run either installer EXE. If you already extracted this release completely,
use that application folder in step 2 and skip step 3.

**2. Open PowerShell and set your folders.**

```powershell
$ErrorActionPreference = "Stop"
$baseFolder = Join-Path $env:USERPROFILE "MultiAxisPrinting-PortableTest"
$appFolder = Join-Path $baseFolder "app"
$toolsFolder = Join-Path $baseFolder "tools"
$sourceZip = Join-Path $env:USERPROFILE "Downloads\application.zip"
New-Item -ItemType Directory -Path $toolsFolder -Force | Out-Null
$env:MAMBA_ROOT_PREFIX = Join-Path $toolsFolder "mamba-root"
```

Choose a new base folder for a new installation. If the browser saved a name
such as `application (1).zip`, change `$sourceZip` to that actual path. To reuse
a completed application extraction, change `$appFolder` to its existing path.
Keep the same PowerShell window open for the following steps.

**3. Verify and extract the application. If extraction already completed, skip this step.**

```powershell
if (Test-Path -LiteralPath $appFolder) {
    throw "Application folder exists. If its extraction completed, skip this step; otherwise keep it and choose a new appFolder."
}
$expectedAppHash = "c2bc30510a0f5ee7a2e472126f212909e940f857e9a6741c75cd60147228e6f9"
if ((Get-FileHash -LiteralPath $sourceZip -Algorithm SHA256).Hash -ne $expectedAppHash) {
    throw "Application ZIP checksum does not match this release. Stop here."
}
Expand-Archive -LiteralPath $sourceZip -DestinationPath $appFolder
```

Check that `setup.py` and `launch.py` are directly inside `$appFolder`.
An existing directory alone is not evidence of a complete extraction. If a
previous extraction was interrupted, retain it and choose a new destination.

**4. Download portable micromamba. Existing verified downloads are reused.**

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

This uses the official [micromamba release](https://github.com/mamba-org/micromamba-releases/releases/tag/2.10.0-0).
The archive and program hashes are checked before execution. Windows `tar.exe`
must be available; if it is missing, stop and ask for the supported Windows tool.
The [official Windows instructions](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html#windows)
describe this portable-manager approach. No shell initialization is needed here.

**5. Let micromamba download a small bootstrap Python. Skip creation if that environment already exists and passes its check.**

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

This small Python runs setup. The application's separate runtime is created
in the next step. Packages and caches remain in the chosen folders; the commands
do not install Miniforge or modify the system Python.

**6. Download and set up the application environment. If it exists, verify it instead of reinstalling dependencies.**

Use this default-prefix step for a new installation following this recipe.
If reusing an installation with a custom runtime prefix, use that original
`--prefix` with `--check-only` instead.

```powershell
Set-Location -LiteralPath $appFolder
if (Test-Path -LiteralPath ".runtime\win-64") {
    & $bootstrapPython -I -B setup.py --manager $mambaExe --check-only --device auto
} else {
    & $bootstrapPython -I -B setup.py --manager $mambaExe --device auto
}
if ($LASTEXITCODE -ne 0) { throw "Application setup or verification failed. Keep the output and stop here." }
```

Wait for **Setup passed**. Setup downloads the locked backend when needed,
creates the application runtime, downloads pinned dependencies and checks native
helpers and Qt. Auto selects usable NVIDIA CUDA or CPU fallback. Use `--device cpu`
instead of `--device auto` for deliberate CPU use. No separate MSVC or CUDA Toolkit
is required by this Windows release. A GPU driver is not installed by these steps.

If any step fails, keep its files and terminal output. Do not delete environments
or repeatedly install over an incomplete attempt.

**7. Launch. If this copy is already open, skip launching it again.**

```powershell
& $bootstrapPython -I -B launch.py --installed-runtime
```

Choose **Help > Course Instructions** in the interface. For later launches, set
the folder variables again, change to `$appFolder` and run the launch command;
skip downloads and setup after a successful installation. Keep all folders at
their original paths.

Course-note changes remain independent of installers: see
[refreshing the course source](https://github.com/RyanTaoLiu/MultiAxisPrinting/blob/dev2/COURSE_NOTES.md).

The package and command structure have been checked; this portable sequence has
not yet been verified by a fresh dependency installation on Windows. Package
integrity checks are separate from that test and from physical printing.
