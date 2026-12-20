param([int]$Port = 8506)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

$env:PYTHONPATH = "$PSScriptRoot\src;$PSScriptRoot\app;$PSScriptRoot"
$env:ALPR_PRODUCTION_RUNTIME = '1'
$env:YOLO_AUTOINSTALL = 'false'
$env:YOLO_OFFLINE = 'true'
$env:HF_HUB_OFFLINE = '1'

& "$PSScriptRoot\.venv\Scripts\python.exe" -m streamlit run "$PSScriptRoot\app\app.py" --server.port $Port --server.address 127.0.0.1 --server.maxUploadSize 20 --browser.gatherUsageStats false

exit $LASTEXITCODE
