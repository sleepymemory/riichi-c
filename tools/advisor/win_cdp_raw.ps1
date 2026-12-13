# Raw CDP call over WebSocket (Windows PowerShell 5.1).
# Usage: powershell -File win_cdp_raw.ps1 -Method Page.captureScreenshot -ParamsJson '{"format":"png"}' -OutB64 C:\...\shot.b64
param(
    [int]$Port = 9222,
    [string]$Match = "game.maj-soul.com",
    [string]$Method = "Runtime.evaluate",
    [string]$ParamsJson = "{}",
    [string]$OutB64 = "",
    [int]$TimeoutSec = 60
)
$ErrorActionPreference = "Stop"
$targets = Invoke-RestMethod "http://127.0.0.1:$Port/json/list"
$page = $targets | Where-Object { $_.type -eq "page" -and $_.url -like "*$Match*" } | Select-Object -First 1
if (-not $page) { throw "no page matching $Match" }
$ws = New-Object System.Net.WebSockets.ClientWebSocket
$ct = New-Object System.Threading.CancellationTokenSource
$ct.CancelAfter([TimeSpan]::FromSeconds($TimeoutSec + 10))
$ws.ConnectAsync([Uri]$page.webSocketDebuggerUrl, $ct.Token).Wait()
$params = $ParamsJson | ConvertFrom-Json
$req = @{ id = 1; method = $Method; params = $params } | ConvertTo-Json -Depth 8 -Compress
$bytes = [Text.Encoding]::UTF8.GetBytes($req)
$ws.SendAsync((New-Object System.ArraySegment[byte] -ArgumentList @(,$bytes)),
    [System.Net.WebSockets.WebSocketMessageType]::Text, $true, $ct.Token).Wait()
$buf = New-Object byte[] 4194304
$deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSec)
$found = $null
while ([DateTime]::UtcNow -lt $deadline) {
    $ms = New-Object System.IO.MemoryStream
    do {
        $res = $ws.ReceiveAsync((New-Object System.ArraySegment[byte] -ArgumentList @(,$buf)), $ct.Token).Result
        if ($res.MessageType -eq [System.Net.WebSockets.WebSocketMessageType]::Close) { break }
        $ms.Write($buf, 0, $res.Count)
    } while (-not $res.EndOfMessage)
    $text = [Text.Encoding]::UTF8.GetString($ms.ToArray())
    try { $obj = $text | ConvertFrom-Json } catch { continue }
    if ($obj.id -eq 1) { $found = $obj; break }
}
if (-not $found) { throw "timeout" }
if ($OutB64 -and $found.result.data) {
    [IO.File]::WriteAllText($OutB64, $found.result.data)
    "saved {0} chars" -f $found.result.data.Length
} else {
    $found.result | ConvertTo-Json -Depth 6
}
