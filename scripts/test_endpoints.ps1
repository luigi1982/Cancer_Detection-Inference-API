param (
    [string]$BaseUrl = "http://localhost:8080",
    [string]$ImagePath = "test_image.png"
)

Write-Host "Testing /health endpoint at $BaseUrl..."
curl.exe -X GET "$BaseUrl/health"

Write-Host "`nTesting /predict endpoint..."
curl.exe -X POST `
  -F "file=@$ImagePath" `
  "$BaseUrl/predict"

Write-Host "`n"