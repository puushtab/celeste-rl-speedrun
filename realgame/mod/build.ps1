# Builds CelesteRLBridge.dll with the C# compiler that ships with Windows (no .NET SDK needed)
# and installs it into the game's Mods folder. Close the game first, or it keeps the old DLL.
param(
    [string]$Game = 'C:\Program Files (x86)\Steam\steamapps\common\Celeste',
    [switch]$NoInstall
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$src = Join-Path $here 'CelesteRLBridge'
$out = Join-Path $here 'bin'
New-Item -ItemType Directory -Force $out | Out-Null
$csc = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe'
$rt = Get-ChildItem (Join-Path $Game 'piton-runtime\shared\Microsoft.NETCore.App') | Sort-Object Name | Select-Object -Last 1
$refs = @('Celeste.dll', 'FNA.dll', 'MMHOOK_Celeste.dll') | ForEach-Object { '/r:' + (Join-Path $Game $_) }
$refs += Get-ChildItem $rt.FullName -Filter '*.dll' |
    Where-Object { $_.Name -match '^(System\.|netstandard|mscorlib|Microsoft\.Win32\.Primitives)' -and $_.Name -notmatch 'Native' } |
    ForEach-Object { '/r:' + $_.FullName }
& $csc /nologo /noconfig /nostdlib+ /target:library /optimize+ /debug- /nowarn:1701,1702 `
    "/out:$out\CelesteRLBridge.dll" $refs (Join-Path $src 'RLBridgeModule.cs')
if ($LASTEXITCODE -ne 0) { throw 'csc failed' }
if (-not $NoInstall) {
    $dst = Join-Path $Game 'Mods\CelesteRLBridge'
    New-Item -ItemType Directory -Force $dst | Out-Null
    Copy-Item "$out\CelesteRLBridge.dll", (Join-Path $src 'everest.yaml') $dst -Force
    "Installed to $dst"
}
