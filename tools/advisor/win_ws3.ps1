param(
  [int]$Port = 9222,
  [string]$Url = '',
  [int]$Seconds = 45,
  [string]$Out = (Join-Path $env:TEMP 'ws3.json'),
  [switch]$NewTab
)
$ErrorActionPreference = 'Stop'
# Prefer the already-open game tab: creating a second game tab in the same logged-in
# profile often gets stuck on the Unity "登入中" screen and never opens a WebSocket.
# Only create a new tab when no game tab exists (or -NewTab is passed explicitly).
$reused = $false
$t = $null
if (-not $NewTab) {
  try {
    $targets = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/json/list" -ErrorAction Stop
    $t = @($targets) | Where-Object { $_.type -eq 'page' -and $_.url -like '*game.maj-soul.com*' } | Select-Object -First 1
    if ($t) { $reused = $true }
  } catch { $t = $null }
}
if (-not $t) {
  $t = Invoke-RestMethod -Method Put "http://127.0.0.1:$Port/json/new"
  $reused = $false
}
$mode = if ($reused) { 'reuse' } else { 'new' }
# tab=<id> mode=reuse|new <url>; callers must close only mode=new tabs.
Write-Output ("tab=" + $t.id + " mode=" + $mode + " " + $t.url)
$ws = New-Object System.Net.WebSockets.ClientWebSocket
$ct = New-Object System.Threading.CancellationTokenSource
$ct.CancelAfter(($Seconds + 15) * 1000)
$ws.ConnectAsync([Uri]$t.webSocketDebuggerUrl, $ct.Token).Wait(5000) | Out-Null
function Send($obj) {
  $json = $obj | ConvertTo-Json -Depth 8 -Compress
  $b = [Text.Encoding]::UTF8.GetBytes($json)
  $ws.SendAsync((New-Object System.ArraySegment[byte] -ArgumentList @(,$b)), [System.Net.WebSockets.WebSocketMessageType]::Text, $true, $ct.Token).Wait(5000) | Out-Null
}
Send @{ id = 1; method = 'Network.enable' }
Send @{ id = 2; method = 'Page.enable' }
Send @{ id = 3; method = 'Page.navigate'; params = @{ url = $Url } }
$deadline = (Get-Date).AddSeconds($Seconds)
$buf = New-Object byte[] 2097152
$frames = New-Object System.Collections.ArrayList
$sb = New-Object System.Text.StringBuilder
$n = 0
:outer while ((Get-Date) -lt $deadline) {
  $seg = New-Object System.ArraySegment[byte] -ArgumentList @(,$buf)
  $task = $ws.ReceiveAsync($seg, $ct.Token)
  while ($true) {
    try { $done = $task.Wait(1000) } catch { break outer }
    if ($done) { break }
    if ((Get-Date) -ge $deadline) { break outer }
  }
  $res = $task.Result
  if ($res.Count -gt 0) { [void]$sb.Append([Text.Encoding]::UTF8.GetString($buf, 0, $res.Count)) }
  if ($res.EndOfMessage) {
    $m = $sb.ToString(); [void]$sb.Clear(); $n++
    if ($m.Length -lt 2) { continue }
    try { $o = $m | ConvertFrom-Json } catch { continue }
    if ($o.method -eq 'Network.webSocketFrameReceived') {
      $p = $o.params.response
      [void]$frames.Add([pscustomobject]@{ ts = $o.params.timestamp; op = $p.opcode; len = $p.payloadData.Length; data = $p.payloadData })
    }
  }
}
$ws.Abort()
$frames | ConvertTo-Json -Compress -Depth 4 | Set-Content -Path $Out -Encoding UTF8
Write-Output ("msgs=" + $n + " frames=" + $frames.Count + " out=" + $Out)
