# Reassemble downloaded .partXX files into GGUFs in the current folder (Windows PowerShell)
$ErrorActionPreference = "Stop"
foreach ($base in @("Qwen3-VL-2B-Instruct.Q4_K_M.gguf", "mmproj-Qwen3-VL-2B-Instruct.F16.gguf")) {
    $parts = Get-ChildItem "$base.part*" | Sort-Object Name
    if ($parts.Count -eq 0) { continue }
    Write-Host "Reassembling $base from $($parts.Count) parts..."
    $out = [System.IO.File]::Create((Join-Path (Get-Location) $base))
    try {
        foreach ($p in $parts) {
            $bytes = [System.IO.File]::ReadAllBytes($p.FullName)
            $out.Write($bytes, 0, $bytes.Length)
        }
    } finally {
        $out.Dispose()
    }
}
if (Test-Path "SHA256SUMS.txt") {
    Write-Host "Verifying SHA-256..."
    Get-Content "SHA256SUMS.txt" | ForEach-Object {
        $cols = ($_ -split '\s+')
        if ($cols.Count -ge 2 -and (Test-Path $cols[1])) {
            $actual = (Get-FileHash $cols[1] -Algorithm SHA256).Hash.ToLower()
            if ($actual -ne $cols[0].ToLower()) { throw "Checksum mismatch for $($cols[1])" }
            Write-Host "OK: $($cols[1])"
        }
    }
}
