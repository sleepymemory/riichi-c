param([string]$Dir, [int]$Seconds = 7200, [int]$PeriodMs = 2000)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class NWin4 {
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }
}
"@
[NWin4]::SetProcessDPIAware() | Out-Null
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
$log = Join-Path $Dir "index.txt"
$stop = Join-Path $Dir "stop.flag"
$errLog = Join-Path $Dir "recorder.err"
$p = Get-Process -Name Jantama_MahjongSoul -ErrorAction Stop | Select-Object -First 1
$h = $p.MainWindowHandle
$end = (Get-Date).AddSeconds($Seconds)
$seq = 0
if (Test-Path $log) { $seq = (Get-Content $log | Measure-Object -Line).Lines }
while (((Get-Date) -lt $end) -and (-not $p.HasExited)) {
  if (Test-Path $stop) { break }
  $bmp = $null
  try {
    $seq++
    $ms = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()
    $name = "f{0:00000}_{1}.jpg" -f $seq, $ms
    $f = Join-Path $Dir $name
    $wr = New-Object NWin4+RECT
    [NWin4]::GetWindowRect($h, [ref]$wr) | Out-Null
    $ww = $wr.Right - $wr.Left
    $wh = $wr.Bottom - $wr.Top
    if ($ww -le 0 -or $wh -le 0) { Start-Sleep -Milliseconds $PeriodMs; continue }
    $bmp = New-Object System.Drawing.Bitmap($ww, $wh)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $hdc = $g.GetHdc()
    try {
      $ok = [NWin4]::PrintWindow($h, $hdc, 2)
    } finally {
      $g.ReleaseHdc($hdc)
      $g.Dispose()
    }
    $bmp.Save($f, [System.Drawing.Imaging.ImageFormat]::Jpeg)
    $line = ("{0} {1} {2} {3} {4}" -f (Get-Date -Format "yyyy-MM-ddTHH:mm:ss.fff"), $ms, $ww, $wh, $name)
    # index.txt 可能正被其它进程读取；重试，别因为一次共享冲突退出录制。
    $written = $false
    for ($i = 0; $i -lt 6; $i++) {
      try {
        Add-Content -Path $log -Value $line -ErrorAction Stop
        $written = $true
        break
      } catch {
        Start-Sleep -Milliseconds 50
      }
    }
    if (-not $written) {
      try { Add-Content -Path $errLog -Value ((Get-Date -Format o) + " index write failed") -ErrorAction SilentlyContinue } catch {}
    }
  } catch {
    try { Add-Content -Path $errLog -Value ((Get-Date -Format o) + " " + $_.Exception.Message) -ErrorAction SilentlyContinue } catch {}
  } finally {
    if ($bmp) { $bmp.Dispose() }
  }
  Start-Sleep -Milliseconds $PeriodMs
}
try { Add-Content -Path $log -Value ("stop " + (Get-Date -Format s) + " seq=" + $seq) -ErrorAction SilentlyContinue } catch {}
