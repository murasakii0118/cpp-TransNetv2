# Test script for TransNet projects
Write-Host "Testing TransNet projects..." -ForegroundColor Green
Write-Host "================================" -ForegroundColor Green

$baseDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$installDir = "$baseDir\install"
$exampleDir = "$baseDir\example"
$testOutputDir = "$baseDir\test_output"
$modelDir = "$baseDir\models"

# Clean up previous test outputs
if (Test-Path $testOutputDir) {
    Remove-Item -Recurse -Force $testOutputDir
}

# Create test output directory
New-Item -ItemType Directory -Path $testOutputDir | Out-Null

Write-Host ""
Write-Host "1. Testing TransNet (external model)..." -ForegroundColor Yellow
$testDir1 = "$testOutputDir\transnet"
New-Item -ItemType Directory -Path $testDir1 | Out-Null
& "$installDir\TransNet.exe" "$exampleDir\test.mp4" "$testDir1"
if ($LASTEXITCODE -eq 0) {
    Write-Host "   ✓ TransNet test passed!" -ForegroundColor Green
} else {
    Write-Host "   ✗ TransNet test failed!" -ForegroundColor Red
}

Write-Host ""
Write-Host "2. Testing TransNet-embedding (embedded model)..." -ForegroundColor Yellow
$testDir2 = "$testOutputDir\transnet_emb"
New-Item -ItemType Directory -Path $testDir2 | Out-Null
& "$installDir\TransNet-embedding.exe" "$exampleDir\test.mp4" "$testDir2"
if ($LASTEXITCODE -eq 0) {
    Write-Host "   ✓ TransNet-embedding test passed!" -ForegroundColor Green
} else {
    Write-Host "   ✗ TransNet-embedding test failed!" -ForegroundColor Red
}

Write-Host ""
Write-Host "3. Testing video_splitter..." -ForegroundColor Yellow
$testDir3 = "$testOutputDir\video_splitter"
New-Item -ItemType Directory -Path $testDir3 | Out-Null
if (Test-Path "$testDir1\scenes.txt") {
    & "$installDir\video_splitter.exe" "$exampleDir\test.mp4" "$testDir1\scenes.txt" "$testDir3"
    if ($LASTEXITCODE -eq 0) {
        Write-Host "   ✓ video_splitter test passed!" -ForegroundColor Green
    } else {
        Write-Host "   ✗ video_splitter test failed!" -ForegroundColor Red
    }
} else {
    Write-Host "   ⚠ scenes.txt not available, skipping video_splitter test" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "4. Testing DLLs with test_dll.exe..." -ForegroundColor Yellow
Push-Location $installDir
& ".\test_dll.exe" "$exampleDir\test.mp4"
Pop-Location
if ($LASTEXITCODE -eq 0) {
    Write-Host "   ✓ DLL test passed!" -ForegroundColor Green
} else {
    Write-Host "   ✗ DLL test failed!" -ForegroundColor Red
}

Write-Host ""
Write-Host "All tests completed!" -ForegroundColor Green
Write-Host "Outputs saved to: $testOutputDir" -ForegroundColor Cyan
