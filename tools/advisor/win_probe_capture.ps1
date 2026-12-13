$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public class NWin {
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
  [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool ClientToScreen(IntPtr h, ref POINT p);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr hdc, uint flags);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int cmd);
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int Left; public int Top; public int Right; public int Bottom; }
  [StructLayout(LayoutKind.Sequential)] public struct POINT { public int X; public int Y; }
}
"@
[NWin]::SetProcessDPIAware() | Out-Null
$p = Get-Process -Name Jantama_MahjongSoul -ErrorAction Stop | Select-Object -First 1
$h = $p.MainWindowHandle
$dir = Join-Path $env:TEMP "mj_cap"
New-Item -ItemType Directory -Force -Path $dir | Out-Null

$cr = New-Object NWin+RECT
[NWin]::GetClientRect($h, [ref]$cr) | Out-Null
$w = $cr.Right - $cr.Left
$hh = $cr.Bottom - $cr.Top
Write-Output ("client=" + $w + "x" + $hh)

$wr = New-Object NWin+RECT
[NWin]::GetWindowRect($h, [ref]$wr) | Out-Null
$ww = $wr.Right - $wr.Left
$wh = $wr.Bottom - $wr.Top
Write-Output ("window=" + $ww + "x" + $wh + " at " + $wr.Left + "," + $wr.Top)
$bmp = New-Object System.Drawing.Bitmap($ww, $wh)
$g = [System.Drawing.Graphics]::FromImage($bmp)
$hdc = $g.GetHdc()
$ok = [NWin]::PrintWindow($h, $hdc, 2)
$g.ReleaseHdc($hdc); $g.Dispose()
$pw = Join-Path $dir "pw.png"
$bmp.Save($pw, [System.Drawing.Imaging.ImageFormat]::Png)
$n = 0; $tot = 0
for ($x = 5; $x -lt $ww; $x += 17) { for ($y = 5; $y -lt $wh; $y += 17) { $c = $bmp.GetPixel($x,$y); $tot++; if (($c.R + $c.G + $c.B) -gt 30) { $n++ } } }
Write-Output ("printwindow ok=" + $ok + " path=" + $pw + " nonblack=" + [math]::Round(100.0*$n/[math]::Max(1,$tot),1) + "%")
$bmp.Dispose()

$prev = [NWin]::GetForegroundWindow()
[NWin]::ShowWindow($h, 9) | Out-Null
$sh = New-Object -ComObject WScript.Shell
$sh.AppActivate($p.Id) | Out-Null
Start-Sleep -Milliseconds 500
$pt = New-Object NWin+POINT
[NWin]::ClientToScreen($h, [ref]$pt) | Out-Null
$bmp2 = New-Object System.Drawing.Bitmap($w, $hh)
$g2 = [System.Drawing.Graphics]::FromImage($bmp2)
$g2.CopyFromScreen($pt.X, $pt.Y, 0, 0, (New-Object System.Drawing.Size($w, $hh)))
$g2.Dispose()
$sc = Join-Path $dir "screen.png"
$bmp2.Save($sc, [System.Drawing.Imaging.ImageFormat]::Png)
Write-Output ("screen path=" + $sc + " at=" + $pt.X + "," + $pt.Y)
$bmp2.Dispose()
[NWin]::SetForegroundWindow($prev) | Out-Null
