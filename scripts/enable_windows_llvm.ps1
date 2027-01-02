# Dot-source in a Windows runner to expose the x64 SDK and verified LLVM driver.
$ErrorActionPreference = "Stop"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio C++ toolchain unavailable' }
& "$vs\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
# Runner images have paired LLVM 20 with an STL that requires 22.
# Extract the verified toolchain into the job's temporary folder.
$llvm = Join-Path $env:RUNNER_TEMP 'sqt-llvm'
$msi = Join-Path $env:RUNNER_TEMP 'LLVM-23.1.2-win64.msi'
$url = 'https://github.com/llvm/llvm-project/releases/download/llvmorg-23.1.2/LLVM-23.1.2-win64.msi'
Invoke-WebRequest -Uri $url -OutFile $msi -MaximumRetryCount 3
$expected = 'E9D9141524F2C9FE4BF9F37012EFE34F0AA745617BE9E21FFACE9104703C55E5'
if ((Get-FileHash -LiteralPath $msi -Algorithm SHA256).Hash -ne $expected) {
  throw 'Unexpected LLVM installer digest'
}
$arguments = @('/a', ('"{0}"' -f $msi), '/qn', ('TARGETDIR="{0}"' -f $llvm))
$install = Start-Process msiexec.exe -WindowStyle Hidden -Wait -PassThru -ArgumentList $arguments
if ($install.ExitCode) { throw "LLVM extraction failed ($($install.ExitCode))" }
$driver = Get-ChildItem -LiteralPath $llvm -Filter clang-cl.exe -Recurse -File |
  Where-Object { Test-Path -LiteralPath (Join-Path $_.DirectoryName 'libomp.dll') } |
  Select-Object -First 1
if (-not $driver) { throw 'Clang or LLVM OpenMP runtime missing' }
