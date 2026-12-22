$ErrorActionPreference = 'Stop'
$taskReviewFolder = Join-Path (Get-Location) 'tmp/beijing_refinement_word_review/final1'
New-Item -ItemType Directory -Path $taskReviewFolder -Force | Out-Null
$taskInput = (Get-Item -LiteralPath 'outputs/beijing_refinement_20261118/result_summary/北京PM25模型继续优化结果.docx').FullName
$taskPDF = Join-Path $taskReviewFolder 'review.pdf'
$taskWord = New-Object -ComObject Word.Application
$taskWord.Visible = $false
$taskWord.DisplayAlerts = 0
try {
    $taskDoc = $taskWord.Documents.Open($taskInput, $false, $true)
    $taskDoc.Repaginate()
    $taskDoc.ExportAsFixedFormat($taskPDF, 17)
    $taskDoc.Close($false)
} finally {
    try { $taskWord.Quit() } catch { if (-not (Test-Path -LiteralPath $taskPDF)) { throw } }
}
pdftoppm -r 120 -png $taskPDF (Join-Path $taskReviewFolder 'page')
if ($LASTEXITCODE -ne 0) { throw 'Page rendering failed' }
pdftotext -layout -enc UTF-8 $taskPDF (Join-Path $taskReviewFolder 'review.txt')
pdfinfo $taskPDF | Select-String 'Pages:|Page size:'
