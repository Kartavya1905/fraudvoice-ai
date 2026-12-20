# Dataset D6: clips spoken by the voices built into Windows (System.Speech),
# a TTS engine the AI-voice detector never sees in training. Free and local.
# Usage: powershell -NoProfile -File scripts/make_sapi_clips.ps1 <out_dir>
param([Parameter(Mandatory = $true)][string]$OutDir)
Add-Type -AssemblyName System.Speech
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$lines = @(
  "Hello, this is a quick call about your account.",
  "I'm running late, I'll be there in twenty minutes.",
  "Please call me back when you get a chance.",
  "Your appointment is confirmed for Tuesday morning.",
  "Can you send me the address one more time?",
  "We noticed a payment on your card this afternoon.",
  "Thanks for your help today, I really appreciate it.",
  "The package was left at the front door.",
  "Let's talk about the plan tomorrow over lunch.",
  "I need you to read me the code from the text message."
)
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
foreach ($v in $synth.GetInstalledVoices()) {
  $name = $v.VoiceInfo.Name
  $tag = ($name -split ' ')[1].ToLower()
  $synth.SelectVoice($name)
  $i = 0
  foreach ($rate in @(-1, 1)) {
    foreach ($line in $lines) {
      $synth.Rate = $rate
      $path = Join-Path $OutDir ("sapi_{0}_{1:d2}.wav" -f $tag, $i)
      $synth.SetOutputToWaveFile($path, $fmt)
      $synth.Speak($line)
      $synth.SetOutputToNull()
      $i++
    }
  }
}
$synth.Dispose()
Write-Output ("clips: " + (Get-ChildItem $OutDir -Filter *.wav).Count)
