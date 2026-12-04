$ErrorActionPreference = "Stop"
$wheelDirectory = Join-Path $PSScriptRoot "wheels"
$wheelName = "torch-2.5.1+cu121-cp312-cp312-win_amd64.whl"
$destination = Join-Path $wheelDirectory $wheelName
$expectedHash = "473d76257636c66b22cbfac6f616d6b522ef3d3473c13decb1afda22a7b059eb"
$parts = @(Get-ChildItem -LiteralPath $wheelDirectory -Filter "$wheelName.part*" | Sort-Object Name)
if ($parts.Count -ne 3) {
    throw "Expected three PyTorch wheel parts, found $($parts.Count). Run git lfs pull and try again."
}
$output = [System.IO.File]::Create($destination)
try {
    foreach ($part in $parts) {
        $input = [System.IO.File]::OpenRead($part.FullName)
        try { $input.CopyTo($output) } finally { $input.Dispose() }
    }
} finally {
    $output.Dispose()
}
$actualHash = (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualHash -ne $expectedHash) {
    Remove-Item -LiteralPath $destination -Force
    throw "Reassembled PyTorch wheel failed SHA-256 verification."
}
Write-Host "PyTorch wheel reassembled and verified."
