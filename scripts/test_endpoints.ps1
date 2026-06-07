$BaseUrl = "http://localhost:8080"
$ImagePath = "test_image.png"

Write-Host "Testing /health endpoint..."
curl.exe -X GET "$BaseUrl/health"

Write-Host "`nTesting /predict endpoint..."
curl.exe -X POST `
  -F "file=@$ImagePath" `
  "$BaseUrl/predict"

Write-Host ""