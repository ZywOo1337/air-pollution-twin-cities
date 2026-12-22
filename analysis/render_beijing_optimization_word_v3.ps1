param([string]$ReviewFolder = 'tmp/beijing_optimization_word_review/v1')
$ErrorActionPreference = 'Stop'
$outputFolder = Join-Path (Get-Location) $ReviewFolder
$null = New-Item -Path $outputFolder -ItemType Directory -Force
$inputFile = (Get-Item -LiteralPath 'outputs/beijing_optimization_20261117/北京模型优化结果_历史验证与跨年对照.docx').FullName
$pdfFile = Join-Path $outputFolder 'draft.pdf'
$wordApp = New-Object -ComObject Word.Application
$wordApp.Visible = $false
$wordApp.DisplayAlerts = 0
try {
    $paper = $wordApp.Documents.Open($inputFile, $false, $true)
    $paper.Repaginate()
    $paper.ExportAsFixedFormat($pdfFile, 17)
    $paper.Close($false)
} finally {
    try { $wordApp.Quit() } catch { if (-not (Test-Path -LiteralPath $pdfFile)) { throw } }
}
pdftoppm -r 120 -png $pdfFile (Join-Path $outputFolder 'page')
if ($LASTEXITCODE -ne 0) { throw 'PDF page rendering failed' }
pdftotext -layout -enc UTF-8 $pdfFile (Join-Path $outputFolder 'draft.txt')
if ($LASTEXITCODE -ne 0) { throw 'PDF text extraction failed' }
pdfinfo $pdfFile | Select-String 'Pages:|Page size:'
