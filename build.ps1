# Builds blender_rt with the portable toolchain in E:\compilers.
param([string]$Config = "Release")
$ErrorActionPreference = "Stop"
$llvm = Get-ChildItem "E:\compilers\llvm-mingw" -Directory | Where-Object Name -like "llvm-mingw-*" | Select-Object -First 1
$env:PATH = "$($llvm.FullName)\bin;E:\compilers\ninja;E:\compilers\cmake\bin;" + $env:PATH
$env:VULKAN_SDK = "E:\compilers\VulkanSDK"
$build = Join-Path $PSScriptRoot "build"
cmake -S $PSScriptRoot -B $build -G Ninja "-DCMAKE_BUILD_TYPE=$Config" -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build $build
exit $LASTEXITCODE
