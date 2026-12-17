<#
.SYNOPSIS
    Hardware-Free Simulator Launcher (delegates to run_hardware_demo.ps1 -Sim for zero-race startup).
#>
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
& (Join-Path $ProjectRoot "run_hardware_demo.ps1") -Sim
exit $LASTEXITCODE
