# Packages Electro as one self-contained folder that runs from anywhere (copy it, zip it, put it on another PC):
#
#   Electro\
#     Electro.exe, mujoco.dll (+ the Visual C++ runtime DLLs MuJoCo needs)
#     shaders\            compiled SPIR-V
#     assets\             fonts, icons
#     tools\              Python tools (training, export, URDF mesh conversion)
#     tasks\              training tasks
#     profiles\           robots' training profiles (base, motor groups, parts, default pose)
#     robots\             Electro's own example robots (arm with gripper, two-wheel balancer)
#     third_party\        MuJoCo's example models and the Menagerie robots (Go2, H1), with their licenses
#     python\             a portable Python 3.11 with everything training needs (torch, mujoco, gymnasium, ...)
#     docs\, blender_addon\, README.md
#     runs\               training output (created empty)
#
# Electro finds all of it next to Electro.exe (src/paths.cpp). Settings stay per user in %APPDATA%\Electro.
#
#   powershell -ExecutionPolicy Bypass -File tools\package.ps1                 # -> dist\Electro
#   ... -Out D:\Apps\Electro -NoPython                                        # without Python (no training)
#   ... -Build -Zip                                                           # build first, then also write Electro.zip
param(
    [string]$Out = "",
    [switch]$NoPython,
    [switch]$Build,
    [switch]$Zip
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if (-not $Out) { $Out = Join-Path $root "dist\Electro" }
$Out = [System.IO.Path]::GetFullPath($Out)
$buildDir = Join-Path $root "build"

if ($Build) {
    & (Join-Path $root "build.ps1")
    if ($LASTEXITCODE -ne 0) { throw "build failed" }
}
if (-not (Test-Path (Join-Path $buildDir "Electro.exe"))) { throw "build\Electro.exe not found: build first (build.ps1) or pass -Build" }

# robocopy: exit codes below 8 are success
# files: name patterns to copy (all when empty); xd / xf: folder / file names to leave out.
function Copy-Tree([string]$from, [string]$to, [string[]]$files = @(), [string[]]$xd = @(), [string[]]$xf = @()) {
    if (-not (Test-Path $from)) { Write-Warning "missing: $from"; return }
    $rc = @($from, $to) + $files + @("/E", "/NFL", "/NDL", "/NJH", "/NJS", "/NP", "/R:1", "/W:1", "/XD", "__pycache__", ".git") + $xd
    if ($xf.Count) { $rc += @("/XF") + $xf }
    & robocopy @rc | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "copy failed: $from -> $to (robocopy $LASTEXITCODE)" }
    $global:LASTEXITCODE = 0
}
function Copy-Files([string]$from, [string]$to, [string[]]$names) {
    New-Item -ItemType Directory -Force $to | Out-Null
    foreach ($n in $names) {
        $p = Join-Path $from $n
        if (Test-Path $p) { Copy-Item $p $to -Force } else { Write-Warning "missing: $p" }
    }
}

Write-Host "Packaging Electro into $Out"
New-Item -ItemType Directory -Force $Out | Out-Null

# ---- the app
Copy-Files $buildDir $Out @("Electro.exe", "mujoco.dll")
Copy-Tree (Join-Path $buildDir "shaders") (Join-Path $Out "shaders") @("*.spv")
# MuJoCo is built with Visual C++: ship its runtime next to it (app-local), for PCs without the VC++ redistributable.
$sys = Join-Path $env:WINDIR "System32"
foreach ($dll in @("msvcp140.dll", "msvcp140_atomic_wait.dll", "vcruntime140.dll", "vcruntime140_1.dll")) {
    $p = Join-Path $sys $dll
    if (Test-Path $p) { Copy-Item $p $Out -Force } else { Write-Warning "$dll not found in System32: MuJoCo then needs the VC++ redistributable" }
}
Copy-Tree (Join-Path $root "assets") (Join-Path $Out "assets")
Copy-Tree (Join-Path $root "docs") (Join-Path $Out "docs")
Copy-Tree (Join-Path $root "blender_addon") (Join-Path $Out "blender_addon")
Copy-Files $root $Out @("README.md")

# ---- tools and tasks (what the app runs; not the developer test programs)
Copy-Tree (Join-Path $root "tools\train") (Join-Path $Out "tools\train") @("*.py")
Copy-Files (Join-Path $root "tools") (Join-Path $Out "tools") @("xacro_expand.py", "dae_to_obj.py")
Copy-Files (Join-Path $root "tools\tests") (Join-Path $Out "tools\tests") @("grip_test.urdf")
Copy-Tree (Join-Path $root "tasks") (Join-Path $Out "tasks")
Copy-Tree (Join-Path $root "profiles") (Join-Path $Out "profiles")
Copy-Tree (Join-Path $root "robots") (Join-Path $Out "robots")
New-Item -ItemType Directory -Force (Join-Path $Out "runs") | Out-Null

# ---- robots and example models
Copy-Tree (Join-Path $root "third_party\mujoco\model") (Join-Path $Out "third_party\mujoco\model")
Copy-Files (Join-Path $root "third_party\mujoco") (Join-Path $Out "third_party\mujoco") @("LICENSE", "THIRD_PARTY_NOTICES.txt")
foreach ($r in @("unitree_go2", "unitree_h1")) {
    Copy-Tree (Join-Path $root "third_party\menagerie\$r") (Join-Path $Out "third_party\menagerie\$r")
}
Copy-Files (Join-Path $root "third_party\menagerie") (Join-Path $Out "third_party\menagerie") @("LICENSE")

# ---- portable Python: the base interpreter the project's .venv was made from + the venv's packages
if (-not $NoPython) {
    $cfg = Join-Path $root ".venv\pyvenv.cfg"
    if (-not (Test-Path $cfg)) { throw ".venv not found: create it (see docs/PROJECT_GUIDE.md) or pass -NoPython" }
    $home_ = ((Get-Content $cfg | Where-Object { $_ -match "^\s*home\s*=" }) -replace "^\s*home\s*=\s*", "").Trim()
    if (-not (Test-Path (Join-Path $home_ "python.exe"))) { throw "the .venv's base Python is missing: $home_" }
    $py = Join-Path $Out "python"
    Write-Host "  Python: $home_ + .venv packages (this is large: torch)"
    Copy-Tree $home_ $py @() @("tcl", "Doc", "Tools", "include", "libs", "Scripts", "v6.1", "test", "idlelib", "tkinter", "turtledemo",
                               "site-packages") @("*.pdb")
    Copy-Tree (Join-Path $root ".venv\Lib\site-packages") (Join-Path $py "Lib\site-packages")
    # check: the packaged Python imports what training needs, from its own folder only
    & (Join-Path $py "python.exe") -I -c "import sys, torch, mujoco, gymnasium; print('  portable Python', sys.version.split()[0], 'torch', torch.__version__, 'mujoco', mujoco.__version__)"
    if ($LASTEXITCODE -ne 0) { throw "the packaged Python cannot import torch / mujoco / gymnasium" }
}

$size = (Get-ChildItem $Out -Recurse -File | Measure-Object Length -Sum).Sum / 1GB
Write-Host ("Done: {0} ({1:N2} GB). Run {0}\Electro.exe" -f $Out, $size)

if ($Zip) {
    $z = "$Out.zip"
    if (Test-Path $z) { Remove-Item $z }
    Write-Host "Writing $z ..."
    Compress-Archive -Path $Out -DestinationPath $z -CompressionLevel Fastest
}
