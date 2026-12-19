param(
    [string]$Path = 'C:\Users\Guoch\dsh_sessions\live_advice.json',
    [string]$Script = 'C:\Users\Guoch\AppData\Local\Temp\live_overlay.ps1',
    [int]$IntervalSec = 2,
    [int]$BadLimit = 2,
    [string]$Log = 'C:\Users\Guoch\dsh_sessions\live_overlay_guard.log'
)

# 悬浮窗看门狗（Windows 端）：
# - 窗口进程消失（崩溃）就重启；
# - 连续 BadLimit 次 Responding=False（UI 线程卡死）就杀掉重启；
# - 悬浮窗双击关闭会写 <Path>.closed，guard 看到后正常退出，避免自动重开。
$ErrorActionPreference = 'Continue'
$closeFlag = $Path + '.closed'
if (Test-Path -LiteralPath $closeFlag) { Remove-Item -LiteralPath $closeFlag -Force -ErrorAction SilentlyContinue }

function Write-Log([string]$msg) {
    try {
        Add-Content -LiteralPath $Log -Value ((Get-Date -Format 's') + ' ' + $msg)
    } catch { }
}

$bad = 0
Write-Log "overlay guard started; script=$Script path=$Path"
while ($true) {
    if (Test-Path -LiteralPath $closeFlag) {
        Write-Log 'closed flag detected; guard exiting'
        break
    }
    try {
        $p = Get-Process | Where-Object { $_.MainWindowTitle -eq 'Riichi Advice' } | Select-Object -First 1
        if ($null -eq $p) {
            Write-Log 'overlay missing; launching'
            Start-Process -FilePath 'powershell.exe' -WindowStyle Hidden -ArgumentList @(
                '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $Script, '-Path', $Path
            ) | Out-Null
            $bad = 0
        } elseif (-not $p.Responding) {
            $bad++
            Write-Log ("overlay not responding pid={0} ({1}/{2})" -f $p.Id, $bad, $BadLimit)
            if ($bad -ge $BadLimit) {
                Write-Log ("overlay hung; killing pid={0}" -f $p.Id)
                Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
                $bad = 0
            }
        } else {
            $bad = 0
        }
    } catch {
        Write-Log ("guard error: " + $_.Exception.Message)
    }
    Start-Sleep -Seconds $IntervalSec
}
