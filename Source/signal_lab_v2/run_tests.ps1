param(
    [string]$Python = (Join-Path $PSScriptRoot '../.venv/Scripts/python.exe'),
    [string]$DataRoot
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if ($DataRoot) {
    $env:ENOSE_LAB_TEST_DATA_ROOT = (Resolve-Path -LiteralPath $DataRoot).ProviderPath
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -m pytest -q -p no:cacheprovider tests
    cargo test --release --locked
    cargo clippy --release --locked --all-targets -- -D warnings
}
finally {
    Pop-Location
}
