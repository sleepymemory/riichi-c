# Evaluate JS in a specific Edge tab over CDP (Windows PowerShell 5.1).
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File win_cdp_tab.ps1 -TabId <id> -ExprFile expr.js
#   powershell ... -TabId <id> -Activate -Expr "document.visibilityState"
# Unlike win_cdp.ps1 (which uses -Match and picks the first matching page), this
# targets one exact tab id, so background tabs are never confused with the page
# we want to inspect.
param(
    [int]$Port = 9222,
    [string]$TabId = "",
    [string]$Expr = "",
    [string]$ExprFile = "",
    [int]$TimeoutSec = 90,
    [switch]$Activate
)
$ErrorActionPreference = "Stop"
if ($ExprFile) { $Expr = Get-Content -Raw -Encoding UTF8 $ExprFile }
if (-not $Expr) { throw "no expression" }
if (-not $TabId) { throw "no TabId" }

$targets = Invoke-RestMethod "http://127.0.0.1:$Port/json/list"
$page = $targets | Where-Object { $_.id -eq $TabId } | Select-Object -First 1
if (-not $page) { throw "no tab $TabId" }
if ($Activate) {
    Invoke-RestMethod "http://127.0.0.1:$Port/json/activate/$TabId" | Out-Null
    Start-Sleep -Milliseconds 400
}

$ws = New-Object System.Net.WebSockets.ClientWebSocket
$ws.Options.KeepAliveInterval = [TimeSpan]::FromSeconds(10)
$ct = New-Object System.Threading.CancellationTokenSource
$ct.CancelAfter([TimeSpan]::FromSeconds($TimeoutSec + 10))
$ws.ConnectAsync([Uri]$page.webSocketDebuggerUrl, $ct.Token).Wait()

function Send-Json([string]$json) {
    $bytes = [Text.Encoding]::UTF8.GetBytes($json)
    $ws.SendAsync((New-Object System.ArraySegment[byte] -ArgumentList @(,$bytes)),
        [System.Net.WebSockets.WebSocketMessageType]::Text, $true, $ct.Token).Wait()
}

$req = @{
    id     = 1
    method = "Runtime.evaluate"
    params = @{
        expression    = $Expr
        awaitPromise  = $true
        returnByValue = $true
        userGesture   = $true
    }
} | ConvertTo-Json -Depth 8 -Compress
Send-Json $req

$buf = New-Object byte[] 1048576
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
if (-not $found) { throw "timeout waiting for evaluate result" }
if ($found.result.exceptionDetails) {
    $found.result.exceptionDetails | ConvertTo-Json -Depth 8
    exit 3
}
$found.result.result | ConvertTo-Json -Depth 8
