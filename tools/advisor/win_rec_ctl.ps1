param([string]$Action = "status", [string]$Dir = "", [int]$PeriodMs = 250, [int]$Seconds = 21600)

$ErrorActionPreference = 'SilentlyContinue'
$base = if ($env:WIN_REC_BASE) { $env:WIN_REC_BASE } else { Join-Path $env:USERPROFILE 'dsh_sessions' }
$pidFile = Join-Path $base 'rec.pid'
$dirFile = Join-Path $base 'rec.dir'
$rec = Join-Path $env:TEMP 'win_rec.ps1'

function Get-RecProcs {
    Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'powershell.exe' -and $_.CommandLine -like '*win_rec.ps1*' }
}

function Status([string]$d) {
    if (-not $d) { $d = (Get-Content $dirFile -ErrorAction SilentlyContinue) }
    if (-not $d) { Write-Output 'dir=none'; return }
    $n = 0; $last = ''
    if (Test-Path $d) {
        $n = (Get-ChildItem $d -Filter *.jpg | Measure-Object).Count
        $idx = Join-Path $d 'index.txt'
        if (Test-Path $idx) { $last = (Get-Content $idx -Tail 1) }
    }
    $pidv = 0
    if (Test-Path $pidFile) { $pidv = [int](Get-Content $pidFile) }
    $alive = $false
    if ($pidv -gt 0) { $alive = [bool](Get-Process -Id $pidv -ErrorAction SilentlyContinue) }
    $procs = (Get-RecProcs | Measure-Object).Count
    Write-Output ("dir=$d frames=$n pid=$pidv alive=$alive procs=$procs last=" + $last)
}

switch ($Action) {
    'start' {
        Get-RecProcs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
        Start-Sleep -Milliseconds 600
        if (-not $Dir) { $Dir = Join-Path $base ('ms-' + (Get-Date -Format 'yyyy-MM-dd-HHmm')) }
        New-Item -ItemType Directory -Force -Path $Dir | Out-Null
        $stopFlag = Join-Path $Dir 'stop.flag'
        if (Test-Path $stopFlag) { Remove-Item $stopFlag -Force }
        Set-Content -Path $dirFile -Value $Dir -Encoding ascii
        $p = Start-Process powershell -WindowStyle Hidden -PassThru -ArgumentList @(
            '-NoProfile','-ExecutionPolicy','Bypass','-File',$rec,'-Dir',$Dir,
            '-Seconds',"$Seconds",'-PeriodMs',"$PeriodMs")
        Set-Content -Path $pidFile -Value $p.Id -Encoding ascii
        Start-Sleep -Seconds 6
        Status $Dir
    }
    'status' { Status $Dir }
    'stop' {
        Get-RecProcs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
        Start-Sleep -Milliseconds 300
        # 写入显式停止标记，避免看门狗/manual stop 后又被自动拉起。
        $d = (Get-Content $dirFile -ErrorAction SilentlyContinue)
        if ($d -and (Test-Path $d)) {
            Set-Content -Path (Join-Path $d 'stop.flag') -Value 'manual stop' -Encoding ascii
            Add-Content -Path (Join-Path $d 'index.txt') -Value ('stop ' + (Get-Date -Format s))
        }
        if (Test-Path $pidFile) { Remove-Item $pidFile -Force }
        Write-Output 'stopped'
    }
    default { Write-Output "unknown action $Action" }
}
