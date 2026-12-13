$p = '{"expression":"fetch(''/api/game'').then(r=>r.status).catch(e=>-1)","awaitPromise":true,"returnByValue":true}'
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File 'C:\Users\Guoch\AppData\Local\Temp\win_cdp_raw.ps1' -Match 'localhost:8765' -Method Runtime.evaluate -ParamsJson $p
