param([string]$ReviewFolder = 'tmp/beijing_word_review/v1')
$ErrorActionPreference = 'Stop'
$outputFolder = Join-Path (Get-Location) $ReviewFolder
$null = New-Item -Path $outputFolder -ItemType Directory -Force
$inputFile = (Get-Item -LiteralPath 'outputs/beijing_analysis_20261116/北京分析结果_按导师论文流程.docx').FullName
$pdfFile = Join-Path $outputFolder 'draft.pdf'
$wordApp = New-Object -ComObject Word.Application
$wordApp.Visible = $false
$wordApp.DisplayAlerts = 0
try {
    $paper = $wordApp.Documents.Open($inputFile, $false, $true)
    $paper.ExportAsFixedFormat($pdfFile, 17)
    $paper.Close($false)
} finally {
    try { $wordApp.Quit() } catch { if (-not (Test-Path -LiteralPath $pdfFile)) { throw } }
}
pdftoppm -r 120 -png $pdfFile (Join-Path $outputFolder 'page')
pdftotext -layout -enc UTF-8 $pdfFile (Join-Path $outputFolder 'draft.txt')
pdfinfo $pdfFile | Select-String 'Pages:|Page size:'
