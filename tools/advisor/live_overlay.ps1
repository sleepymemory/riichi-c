param(
    [string]$Path = 'C:\Users\Guoch\dsh_sessions\live_advice.json',
    [int]$X = -1,
    [int]$Y = -1,
    [int]$StaleSec = 8
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
[System.Windows.Forms.Application]::EnableVisualStyles()

$W = 450
$H = 190
$form = New-Object System.Windows.Forms.Form
$form.Text = 'Riichi Advice'
$form.FormBorderStyle = [System.Windows.Forms.FormBorderStyle]::None
$form.TopMost = $true
$form.StartPosition = [System.Windows.Forms.FormStartPosition]::Manual
$form.Size = New-Object System.Drawing.Size($W, $H)
$form.BackColor = [System.Drawing.Color]::FromArgb(24, 24, 28)
$form.Opacity = 0.90

$wa = [System.Windows.Forms.Screen]::PrimaryScreen.WorkingArea
if ($X -lt 0) { $X = $wa.Right - $W - 16 }
if ($Y -lt 0) { $Y = $wa.Top + 16 }
$form.Left = $X
$form.Top = $Y

function New-Label($text, $x, $y, $w, $h, $size, $bold, $color) {
    $lbl = New-Object System.Windows.Forms.Label
    $lbl.Text = $text
    $lbl.Location = New-Object System.Drawing.Point($x, $y)
    $lbl.Size = New-Object System.Drawing.Size($w, $h)
    $style = if ($bold) { [System.Drawing.FontStyle]::Bold } else { [System.Drawing.FontStyle]::Regular }
    $lbl.Font = New-Object System.Drawing.Font('Consolas', $size, $style)
    $lbl.ForeColor = $color
    $lbl.BackColor = [System.Drawing.Color]::Transparent
    $lbl.TextAlign = [System.Drawing.ContentAlignment]::MiddleLeft
    return $lbl
}

$title = New-Label 'RIICHI ADVICE  |  double-click to close' 14 7 420 20 8 $false ([System.Drawing.Color]::Gray)
$lblBest = New-Label '--' 14 28 170 62 32 $true ([System.Drawing.Color]::White)
$lblTop = New-Label 'waiting for frame' 14 92 420 24 10 $false ([System.Drawing.Color]::White)
$lblState = New-Label '' 14 118 420 22 9 $false ([System.Drawing.Color]::Silver)
$lblStatus = New-Label 'waiting' 14 144 420 22 9 $false ([System.Drawing.Color]::Yellow)

$labels = @($title, $lblBest, $lblTop, $lblState, $lblStatus)
foreach ($l in $labels) { $form.Controls.Add($l) }

# Double-click any label to close the overlay.
foreach ($l in $labels) {
    $l.Add_MouseDoubleClick({
        param($s, $e)
        $s.FindForm().Close()
    })
}

function Read-Advice {
    $fs = $null
    $sr = $null
    try {
        if (-not (Test-Path -LiteralPath $Path)) { return $null }
        $share = [System.IO.FileShare]::ReadWrite -bor [System.IO.FileShare]::Delete
        $fs = New-Object System.IO.FileStream(
            $Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, $share)
        $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8)
        $raw = $sr.ReadToEnd()
        return ($raw | ConvertFrom-Json)
    } catch {
        return $null
    } finally {
        if ($sr) { $sr.Dispose() }
        if ($fs) { $fs.Dispose() }
    }
}

$form.Add_FormClosed({
    param($s, $e)
    try {
        Set-Content -LiteralPath ($Path + '.closed') -Value ([DateTimeOffset]::UtcNow.ToUnixTimeSeconds())
    } catch { }
})

$form.Show()
try {
    while (-not $form.IsDisposed) {
        [System.Windows.Forms.Application]::DoEvents()
        try {
        $j = Read-Advice
        $stale = $false
        $age = 0
        if ($null -ne $j -and $null -ne $j.ts) {
            try {
                $age = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - [long]$j.ts
                if ($age -gt $StaleSec) { $stale = $true }
            } catch { }
        }
        if ($null -eq $j) {
            $lblBest.Text = '--'
            $lblBest.ForeColor = [System.Drawing.Color]::Gray
            $lblTop.Text = 'waiting for frame'
            $lblState.Text = ''
            $lblStatus.Text = 'no advice file'
            $lblStatus.ForeColor = [System.Drawing.Color]::Orange
        } elseif ($stale) {
            $lblBest.Text = '--'
            $lblBest.ForeColor = [System.Drawing.Color]::Gray
            $lblTop.Text = ("stale {0}s | {1}" -f [int]$age, [string]$j.extra)
            $st = $j.state
            if ($st) {
                $dora = @($st.dora) -join ','
                $scores = @($st.scores) -join '/'
                $lblState.Text = ("{0}{1} {2}h | dora {3} | {4} | hand {5}" -f $st.bakaze, $st.kyoku, $st.honba, $dora, $scores, $st.hand_len)
            } else {
                $lblState.Text = ''
            }
            $lblStatus.Text = 'STALE - no fresh frame'
            $lblStatus.ForeColor = [System.Drawing.Color]::Red
        } elseif ($j.status -eq 'call' -and $j.special -and $j.special.Count -gt 0) {
            $sp = @($j.special)
            $lblBest.Text = [string]$sp[0][0]
            $lblBest.ForeColor = [System.Drawing.Color]::Cyan
            $lblTop.Text = ("q {0:N2}" -f [double]$sp[0][1])
            $st = $j.state
            $dora = @($st.dora) -join ','
            $scores = @($st.scores) -join '/'
            $lblState.Text = ("{0}{1} {2}h | dora {3} | {4} | hand {5}" -f $st.bakaze, $st.kyoku, $st.honba, $dora, $scores, $st.hand_len)
            $avail = ''
            if ($j.legal_calls -and $j.legal_calls.Count -gt 0) {
                $avail = ' | available: ' + (@($j.legal_calls) -join '/')
            }
            $lblStatus.Text = ('CALL WINDOW (you click)' + $avail)
            $lblStatus.ForeColor = [System.Drawing.Color]::LightCyan
        } elseif ($j.status -eq 'riichi') {
            $lblBest.Text = '--'
            $lblBest.ForeColor = [System.Drawing.Color]::Gray
            $lblTop.Text = 'riichi declared - model paused'
            $st = $j.state
            if ($st) {
                $dora = @($st.dora) -join ','
                $scores = @($st.scores) -join '/'
                $lblState.Text = ("{0}{1} {2}h | dora {3} | {4} | hand {5}" -f $st.bakaze, $st.kyoku, $st.honba, $dora, $scores, $st.hand_len)
            } else {
                $lblState.Text = ''
            }
            $lblStatus.Text = 'RIICHI (no model suggestions)'
            $lblStatus.ForeColor = [System.Drawing.Color]::LightCyan
        } elseif ($j.status -eq 'advice' -and $j.top -and $j.top.Count -gt 0) {
            $top = @($j.top)
            $lblBest.Text = [string]$top[0][0]
            $lblBest.ForeColor = [System.Drawing.Color]::White
            $rd = $j.riichi_discard
            if ($rd -and $rd.Count -gt 1) {
                $lblTop.Text = ("riichi discard: {0}  (q {1:N2})" -f [string]$rd[0], [double]$rd[1])
            } else {
                $lblTop.Text = ("q {0:N2}" -f [double]$top[0][1])
            }
            $st = $j.state
            $dora = @($st.dora) -join ','
            $scores = @($st.scores) -join '/'
            $lblState.Text = ("{0}{1} {2}h | dora {3} | {4} | hand {5}" -f $st.bakaze, $st.kyoku, $st.honba, $dora, $scores, $st.hand_len)
            $warn = ''
            if ($j.warnings -and $j.warnings.Count -gt 0) { $warn = ' | WARN' }
            $lblStatus.Text = ("YOUR TURN" + $warn)
            $lblStatus.ForeColor = if ($warn) { [System.Drawing.Color]::Orange } else { [System.Drawing.Color]::LightGreen }
        } else {
            $lblBest.Text = '--'
            $lblBest.ForeColor = [System.Drawing.Color]::Gray
            $lblTop.Text = [string]$j.extra
            $st = $j.state
            if ($st) {
                $dora = @($st.dora) -join ','
                $scores = @($st.scores) -join '/'
                $lblState.Text = ("{0}{1} {2}h | dora {3} | {4} | hand {5}" -f $st.bakaze, $st.kyoku, $st.honba, $dora, $scores, $st.hand_len)
            } else {
                $lblState.Text = ''
            }
            $lblStatus.Text = [string]$j.status
            $lblStatus.ForeColor = [System.Drawing.Color]::Orange
        }
        } catch {
            # 任何显示/JSON 字段异常都不能让悬浮窗退出；保留窗口继续轮询。
            $lblBest.Text = '--'
            $lblBest.ForeColor = [System.Drawing.Color]::Gray
            $lblTop.Text = 'overlay error (retrying)'
            $lblStatus.Text = [string]$_.Exception.Message
            $lblStatus.ForeColor = [System.Drawing.Color]::Red
        }
        Start-Sleep -Milliseconds 300
    }
} finally {
    $form.Dispose()
}
