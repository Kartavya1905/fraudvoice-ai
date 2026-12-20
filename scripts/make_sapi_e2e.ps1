# End-to-end test set: the English test scripts read by the voices built into
# Windows (System.Speech), an AI engine the detector never saw in training.
# Usage: powershell -NoProfile -File scripts/make_sapi_e2e.ps1 <scripts.json> <out_dir>
param([Parameter(Mandatory = $true)][string]$ScriptsJson, [Parameter(Mandatory = $true)][string]$OutDir)
Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$items = (Get-Content -Raw -Encoding UTF8 $ScriptsJson | ConvertFrom-Json).scripts | Where-Object { $_.language -eq "en" }
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voices = @($synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name })
$i = 0
foreach ($it in $items) {
  $name = $voices[$i % $voices.Count]
  $synth.SelectVoice($name)
  $synth.Rate = 0
  $path = Join-Path $OutDir ("sapi_{0}.wav" -f $it.id)
  $synth.SetOutputToWaveFile($path, $fmt)
  $synth.Speak($it.text)
  $synth.SetOutputToNull()
  $i++
}
$synth.Dispose()
Write-Output ("clips: " + (Get-ChildItem $OutDir -Filter sapi_*.wav).Count)
