$p = '{"expression":"fetch(''/api/game'').then(r=>r.status).catch(e=>-1)","awaitPromise":true,"returnByValue":true}'
$raw = Join-Path $env:TEMP 'win_cdp_raw.ps1'
if (-not (Test-Path $raw)) { $raw = Join-Path $PSScriptRoot 'win_cdp_raw.ps1' }
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $raw -Match 'localhost:8765' -Method Runtime.evaluate -ParamsJson $p
