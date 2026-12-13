param([int]$Seconds = 1800, [int]$PeriodMs = 3000)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class NWin3 {
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }
}
"@
[NWin3]::SetProcessDPIAware() | Out-Null
$p = Get-Process -Name Jantama_MahjongSoul -ErrorAction Stop | Select-Object -First 1
$h = $p.MainWindowHandle
$dir = Join-Path $env:TEMP "mj_watch"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$log = Join-Path $dir "log.txt"
$end = (Get-Date).AddSeconds($Seconds)
$i = 0
Set-Content -Path $log -Value ("start " + (Get-Date -Format s))
while (((Get-Date) -lt $end) -and (-not $p.HasExited)) {
  $wr = New-Object NWin3+RECT
  [NWin3]::GetWindowRect($h, [ref]$wr) | Out-Null
  $ww = $wr.Right - $wr.Left
  $wh = $wr.Bottom - $wr.Top
  if ($ww -le 0 -or $wh -le 0) { Start-Sleep -Milliseconds $PeriodMs; continue }
  $bmp = New-Object System.Drawing.Bitmap($ww, $wh)
  $g = [System.Drawing.Graphics]::FromImage($bmp)
  $hdc = $g.GetHdc()
  $ok = [NWin3]::PrintWindow($h, $hdc, 2)
  $g.ReleaseHdc($hdc); $g.Dispose()
  $f = Join-Path $dir ("f{0:00}.jpg" -f ($i % 10))
  $bmp.Save($f, [System.Drawing.Imaging.ImageFormat]::Jpeg)
  $bmp.Dispose()
  Add-Content -Path $log -Value ((Get-Date -Format s) + " " + $ok + " " + $ww + "x" + $wh + " " + $f)
  $i++
  Start-Sleep -Milliseconds $PeriodMs
}
Add-Content -Path $log -Value ("stop " + (Get-Date -Format s))
