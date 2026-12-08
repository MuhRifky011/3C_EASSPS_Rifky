param(
    [string]$Python = (Join-Path $PSScriptRoot '.venv/Scripts/python.exe'),
    [string]$DataRoot
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
if ($DataRoot) {
    $env:ENOSE_LAB_TEST_DATA_ROOT = (Resolve-Path -LiteralPath $DataRoot).ProviderPath
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $Python -m pytest -q -p no:cacheprovider (Join-Path $PSScriptRoot 'python/tests')
    $manifest = Join-Path $PSScriptRoot 'rust_gui/Cargo.toml'
    cargo test --release --locked --manifest-path $manifest
    cargo clippy --release --locked --manifest-path $manifest --all-targets -- -D warnings
}
finally {
    Pop-Location
}
