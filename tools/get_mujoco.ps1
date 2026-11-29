# Downloads MuJoCo (physics backend) into third_party/mujoco and checks its SHA-256.
#   powershell -ExecutionPolicy Bypass -File tools/get_mujoco.ps1
$ErrorActionPreference = "Stop"
$version = "4.0.1"
$sha256 = "abe3104a2ae0ca18a4b50fa1e79aaf57699496c7ee78ec7214104a0d1593fc75"
$root = Split-Path -Parent $PSScriptRoot
$dl = Join-Path $root "third_party/dl"
$zip = Join-Path $dl "mujoco-$version-windows-x86_64.zip"
$dest = Join-Path $root "third_party/mujoco"
New-Item -ItemType Directory -Force $dl | Out-Null
if (-not (Test-Path $zip)) {
    $url = "https://github.com/google-deepmind/mujoco/releases/download/$version/mujoco-$version-windows-x86_64.zip"
    Write-Host "Downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $zip
}
$hash = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
if ($hash -ne $sha256) { throw "SHA-256 mismatch for $zip ($hash)" }
if (Test-Path $dest) { Remove-Item -Recurse -Force $dest }
Expand-Archive -Path $zip -DestinationPath $dest
Write-Host "MuJoCo $version ready in $dest"
