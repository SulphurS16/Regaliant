# Finds a development tool this port uses (docs/rebuild/BUILD.md names each one and its version):
# in $env:PORT_TOOLS (a folder of tool folders), then the shared tools beside this checkout
# (..\Tools\tools), then local-data\tools. The port needs none of these places: whatever holds the
# named folder does.
#   . (Join-Path $PSScriptRoot 'tools.ps1')
#   $p = Find-PortTool 'llvm-tools-1.96.0-x86_64-pc-windows-msvc' 'llvm-tools-preview\lib\rustlib\x86_64-pc-windows-msvc\bin\llvm-profdata.exe'
function Get-PortToolBases {
    $root = Split-Path -Parent $PSScriptRoot
    $beside = Join-Path (Split-Path -Parent $root) 'Tools\tools'
    @($env:PORT_TOOLS, $beside, (Join-Path $root 'local-data\tools')) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }
}

# The file <File> inside the tool folder <Folder>, or $null (with a warning naming the places looked
# in, unless -Quiet).
function Find-PortTool([string]$Folder, [string]$File, [switch]$Quiet) {
    $bases = @(Get-PortToolBases)
    foreach ($b in $bases) {
        $p = Join-Path (Join-Path $b $Folder) $File
        if (Test-Path -LiteralPath $p) { return $p }
    }
    if (-not $Quiet) { Write-Warning "$Folder\$File not found in: $($bases -join ', ') (docs/rebuild/BUILD.md names the tool and its version; PORT_TOOLS may name the folder that holds it)" }
    $null
}
