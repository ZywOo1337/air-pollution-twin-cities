$ErrorActionPreference='Stop'
$taskFolder=Join-Path (Get-Location) 'tmp/progress_meeting_review/final'
New-Item -ItemType Directory -Path $taskFolder -Force | Out-Null
$taskFile=(Get-Item -LiteralPath 'outputs/汇报材料_20261118/长沙与北京复合污染研究阶段汇报_附图.docx').FullName
$taskPDF=Join-Path $taskFolder 'review.pdf'
$taskApp=New-Object -ComObject Word.Application
$taskApp.Visible=$false;$taskApp.DisplayAlerts=0
try { $taskDoc=$taskApp.Documents.Open($taskFile,$false,$true);$taskDoc.Repaginate();$taskDoc.ExportAsFixedFormat($taskPDF,17);$taskDoc.Close($false) }
finally { try {$taskApp.Quit()} catch {if(-not(Test-Path -LiteralPath $taskPDF)){throw}} }
pdftoppm -r 120 -png $taskPDF (Join-Path $taskFolder 'page')
if($LASTEXITCODE -ne 0){throw 'Page render failed'}
pdftotext -layout -enc UTF-8 $taskPDF (Join-Path $taskFolder 'review.txt')
pdfinfo $taskPDF | Select-String 'Pages:|Page size:'
