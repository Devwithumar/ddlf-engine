# DDLF Backup Script
# Creates a timestamped backup of the distributed-dl-framework project

$source = "C:\Users\Ahmadudu\distributed-dl-framework"
$backupDir = "C:\Users\Ahmadudu\DDLF_Backups"
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$backupPath = Join-Path $backupDir "ddlf_backup_$timestamp.zip"

# Check if source exists
if (-not (Test-Path $source)) {
    Write-Host "Error: Source directory not found at $source" -ForegroundColor Red
    exit 1
}

# Create backup directory if it doesn't exist
if (-not (Test-Path $backupDir)) {
    New-Item -ItemType Directory -Path $backupDir | Out-Null
    Write-Host "Created backup directory: $backupDir" -ForegroundColor Green
}

# Create ZIP backup
Write-Host "Creating backup..." -ForegroundColor Yellow
try {
    Compress-Archive -Path $source -DestinationPath $backupPath -Force
    Write-Host "✓ Backup created successfully!" -ForegroundColor Green
    Write-Host "Location: $backupPath" -ForegroundColor Cyan
    
    # Show file size
    $fileSize = (Get-Item $backupPath).Length / 1MB
    Write-Host "Size: $([math]::Round($fileSize, 2)) MB" -ForegroundColor Cyan
} catch {
    Write-Host "Error creating backup: $_" -ForegroundColor Red
    exit 1
}

# Also create a full copy
$fullCopyPath = Join-Path $backupDir "ddlf_full_$timestamp"
Write-Host "Creating full copy..." -ForegroundColor Yellow
try {
    Copy-Item -Path $source -Destination $fullCopyPath -Recurse -Force
    Write-Host "✓ Full copy created successfully!" -ForegroundColor Green
    Write-Host "Location: $fullCopyPath" -ForegroundColor Cyan
} catch {
    Write-Host "Warning: Could not create full copy: $_" -ForegroundColor Yellow
}

Write-Host "`nBackup completed!" -ForegroundColor Green
