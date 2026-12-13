param([string]$Url, [string]$Out, [int]$Port = 9222)
$ErrorActionPreference = "Stop"
$e = [uri]::EscapeDataString($Url)
$resp = Invoke-RestMethod -Method Put -Uri ("http://127.0.0.1:{0}/json/new?{1}" -f $Port, $e)
$id = $resp.id
Start-Sleep -Seconds 7
$w = New-Object System.Net.WebSockets.ClientWebSocket
$w.ConnectAsync([uri]$resp.webSocketDebuggerUrl, [Threading.CancellationToken]::None).Wait()
$msg = '{"id":1,"method":"Page.captureScreenshot","params":{"format":"png","captureBeyondViewport":true}}'
$b = [Text.Encoding]::UTF8.GetBytes($msg)
$w.SendAsync((New-Object ArraySegment[byte] -ArgumentList $b), [System.Net.WebSockets.WebSocketMessageType]::Text, $true, [Threading.CancellationToken]::None).Wait()
$buf = New-Object byte[] 8000000
$seg = New-Object ArraySegment[byte] -ArgumentList $buf
$sb = New-Object System.Text.StringBuilder
do {
  $r = $w.ReceiveAsync($seg, [Threading.CancellationToken]::None).Result
  [void]$sb.Append([Text.Encoding]::UTF8.GetString($buf, 0, $r.Count))
} while (-not $r.EndOfMessage)
$j = $sb.ToString() | ConvertFrom-Json
[IO.File]::WriteAllBytes($Out, [Convert]::FromBase64String($j.result.data))
$w.Dispose()
$null = Invoke-RestMethod -Method Get -Uri ("http://127.0.0.1:{0}/json/close/{1}" -f $Port, $id)
Write-Output ("saved " + (Get-Item $Out).Length)
