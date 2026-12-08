param(
    [string]$DataRoot,
    [string]$DatasetZip
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if ($DataRoot) {
    $env:ENOSE_LAB_DATA_ROOT = (Resolve-Path -LiteralPath $DataRoot).ProviderPath
}
if ($DatasetZip) {
    $env:ENOSE_LAB_DATASET_ZIP = (Resolve-Path -LiteralPath $DatasetZip).ProviderPath
}
foreach ($base in @($PSScriptRoot, (Join-Path $PSScriptRoot '../dist/E-Nose-Signal-Lab-V2'))) {
    $exe = Join-Path $base 'E-Nose Signal Processing.exe'
    if (Test-Path -LiteralPath $exe) {
        Start-Process -FilePath $exe -WorkingDirectory $base -WindowStyle Normal
        return
    }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    cargo run --release --locked --manifest-path (Join-Path $PSScriptRoot 'rust_gui/Cargo.toml')
}
finally {
    Pop-Location
}
