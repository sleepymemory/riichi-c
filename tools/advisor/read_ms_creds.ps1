$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.Encoding]::UTF8
$key=[Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Software\CatfoodStudio\雀魂麻將')
function Dec($v) {
  if ($null -eq $v) { return '' }
  if ($v -is [byte[]]) { return [Text.Encoding]::UTF8.GetString($v).TrimEnd([char]0) }
  return ([string]$v).TrimEnd([char]0)
}
$acct=$null; $pwd=$null
foreach ($n in $key.GetValueNames()) {
  if ($n -like 'steamaccount_*') { $acct=$key.GetValue($n) }
  elseif ($n -like 'steampassword_*') { $pwd=$key.GetValue($n) }
}
$obj=[ordered]@{
  account=[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes((Dec $acct)));
  password=[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes((Dec $pwd)))
}
$obj | ConvertTo-Json -Compress
