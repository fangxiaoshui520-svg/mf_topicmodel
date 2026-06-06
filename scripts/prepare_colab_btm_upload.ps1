param(
    [string]$OutputDir = "colab_upload"
)

$target = Join-Path (Get-Location) $OutputDir
New-Item -ItemType Directory -Force -Path $target | Out-Null

Copy-Item -LiteralPath "data\processed\reviews.csv" -Destination (Join-Path $target "reviews.csv") -Force
Copy-Item -LiteralPath "data\processed\train.csv" -Destination (Join-Path $target "train.csv") -Force
Copy-Item -LiteralPath "data\processed\item_mapping.csv" -Destination (Join-Path $target "item_mapping.csv") -Force

$zipPath = Join-Path (Get-Location) "colab_btm_input.zip"
if (Test-Path $zipPath) {
    Remove-Item -LiteralPath $zipPath -Force
}
Compress-Archive -Path (Join-Path $target "*") -DestinationPath $zipPath

Write-Host "Prepared Colab upload files in $target"
Write-Host "Prepared ZIP archive at $zipPath"
