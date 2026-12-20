# Generate a synthetic demonstration with sentence boundaries from the audio itself.
$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$voice=New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice.Rate=-1
$lines=@(
"Good morning, everyone. Thanks for making the time to be here.",
"Six months ago, we asked a simple question. Why does scheduling a meeting take so many emails?",
"Today, I'm thrilled to introduce our new scheduling tool.",
"It finds a time that works for your whole team, even across time zones.",
"In our pilot, we cut the average wait from three days to just twenty minutes.",
"That means fewer interruptions, and more time for the work that matters.",
"Let's take a look at how it works."
)
$pcm=New-Object System.IO.MemoryStream
$rows=@()
foreach($line in $lines){
  $voice.Rate=if($rows.Count -eq 2){-4}elseif($rows.Count -eq 4){2}else{-1}
  $memory=New-Object System.IO.MemoryStream
  $format=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,16,1)
  $voice.SetOutputToAudioStream($memory,$format)
  $voice.Speak($line)
  $voice.SetOutputToNull()
  $start=$pcm.Length/32000
  $bytes=$memory.ToArray()
  $pcm.Write($bytes,0,$bytes.Length)
  $rows+=@{start=$start;end=$pcm.Length/32000;text=$line}
}
[IO.File]::WriteAllBytes("$PWD/../demo.raw",$pcm.ToArray())
$rows | ConvertTo-Json | Set-Content -Encoding ASCII frontend/src/sample.json
ffmpeg -loglevel error -y -f s16le -ar 16000 -ac 1 -i ../demo.raw -b:a 64k frontend/public/sample.mp3
