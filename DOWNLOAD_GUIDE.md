# How to Download and Save DDLF to Your PC

The framework is already on your PC at:
```
C:\Users\Ahmadudu\distributed-dl-framework
```

Here are several ways to save/backup/copy it:

## Method 1: Create a ZIP Archive (Easiest)

### Using Windows File Explorer:
1. Navigate to `C:\Users\Ahmadudu\`
2. Right-click on the `distributed-dl-framework` folder
3. Select "Send to" → "Compressed (zipped) folder"
4. A ZIP file will be created: `distributed-dl-framework.zip`
5. Move this ZIP file to wherever you want to save it

### Using PowerShell:
```powershell
# Navigate to parent directory
cd C:\Users\Ahmadudu

# Create ZIP file
Compress-Archive -Path distributed-dl-framework -DestinationPath distributed-dl-framework.zip

# Move to desired location (e.g., Desktop or Downloads)
Move-Item distributed-dl-framework.zip C:\Users\Ahmadudu\Downloads\
```

## Method 2: Copy to Another Location

### Using File Explorer:
1. Navigate to `C:\Users\Ahmadudu\`
2. Right-click `distributed-dl-framework` folder
3. Select "Copy"
4. Navigate to your desired location (e.g., Desktop, Documents, D:\ drive)
5. Right-click and select "Paste"

### Using PowerShell:
```powershell
# Copy to Desktop
Copy-Item -Path "C:\Users\Ahmadudu\distributed-dl-framework" -Destination "C:\Users\Ahmadudu\Desktop\distributed-dl-framework" -Recurse

# Copy to another drive
Copy-Item -Path "C:\Users\Ahmadudu\distributed-dl-framework" -Destination "D:\Projects\distributed-dl-framework" -Recurse
```

## Method 3: Initialize Git Repository (Recommended for Version Control)

### Initialize Git:
```powershell
cd C:\Users\Ahmadudu\distributed-dl-framework

# Initialize git repository
git init

# Add all files
git add .

# Create initial commit
git commit -m "Initial commit: Distributed Deep Learning Framework"
```

### Push to GitHub/GitLab:
```powershell
# Create a new repository on GitHub/GitLab first, then:

# Add remote repository
git remote add origin https://github.com/yourusername/distributed-dl-framework.git

# Push to remote
git branch -M main
git push -u origin main
```

### Clone from GitHub later:
```powershell
git clone https://github.com/yourusername/distributed-dl-framework.git
cd distributed-dl-framework
```

## Method 4: Use Git Archive (Create Tarball)

```powershell
cd C:\Users\Ahmadudu\distributed-dl-framework

# Create tar.gz archive (if git is installed)
git archive --format=tar.gz --output=../distributed-dl-framework.tar.gz HEAD

# Or create ZIP archive
git archive --format=zip --output=../distributed-dl-framework.zip HEAD
```

## Method 5: Copy Specific Files Only

If you only want the essential files:

```powershell
# Create a new directory
New-Item -ItemType Directory -Path "C:\Users\Ahmadudu\DDLF_Backup"

# Copy only Python files and important configs
Copy-Item -Path "C:\Users\Ahmadudu\distributed-dl-framework\ddlf" -Destination "C:\Users\Ahmadudu\DDLF_Backup\ddlf" -Recurse
Copy-Item -Path "C:\Users\Ahmadudu\distributed-dl-framework\*.md" -Destination "C:\Users\Ahmadudu\DDLF_Backup\"
Copy-Item -Path "C:\Users\Ahmadudu\distributed-dl-framework\*.txt" -Destination "C:\Users\Ahmadudu\DDLF_Backup\"
Copy-Item -Path "C:\Users\Ahmadudu\distributed-dl-framework\*.py" -Destination "C:\Users\Ahmadudu\DDLF_Backup\"
Copy-Item -Path "C:\Users\Ahmadudu\distributed-dl-framework\setup.py" -Destination "C:\Users\Ahmadudu\DDLF_Backup\"
```

## Quick Script to Create Backup

Save this as `backup_ddlf.ps1`:

```powershell
# backup_ddlf.ps1
$source = "C:\Users\Ahmadudu\distributed-dl-framework"
$backupDir = "C:\Users\Ahmadudu\DDLF_Backups"
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$backupPath = Join-Path $backupDir "ddlf_backup_$timestamp.zip"

# Create backup directory if it doesn't exist
New-Item -ItemType Directory -Force -Path $backupDir | Out-Null

# Create ZIP backup
Compress-Archive -Path $source -DestinationPath $backupPath -Force

Write-Host "Backup created at: $backupPath"
```

Run it:
```powershell
.\backup_ddlf.ps1
```

## Recommended: Complete Backup Script

Here's a comprehensive backup script:

```powershell
# complete_backup.ps1
$projectPath = "C:\Users\Ahmadudu\distributed-dl-framework"
$backupBase = "C:\Users\Ahmadudu\DDLF_Backups"
$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"

# Create backup directory
$backupDir = Join-Path $backupBase $timestamp
New-Item -ItemType Directory -Force -Path $backupDir | Out-Null

# Copy entire project
Copy-Item -Path $projectPath -Destination $backupDir -Recurse

# Also create ZIP
$zipPath = Join-Path $backupBase "ddlf_$timestamp.zip"
Compress-Archive -Path $projectPath -DestinationPath $zipPath -Force

Write-Host "Backup completed!"
Write-Host "Full copy: $backupDir"
Write-Host "ZIP file: $zipPath"
```

## Verify Your Backup

After creating a backup, verify it:

```powershell
# Check if backup exists
Test-Path "C:\Users\Ahmadudu\distributed-dl-framework.zip"

# List contents
Get-ChildItem "C:\Users\Ahmadudu\distributed-dl-framework.zip"

# Extract and verify (optional)
Expand-Archive -Path "C:\Users\Ahmadudu\distributed-dl-framework.zip" -DestinationPath "C:\Users\Ahmadudu\test_extract" -Force
```

## File Size Information

The project should be approximately:
- Source code only: ~500 KB - 1 MB
- With all files: ~1-2 MB
- As ZIP: ~200-500 KB

## Next Steps After Downloading

1. **Extract** (if you downloaded as ZIP):
   ```powershell
   Expand-Archive -Path "distributed-dl-framework.zip" -DestinationPath "C:\Your\Desired\Location"
   ```

2. **Install dependencies**:
   ```powershell
   cd distributed-dl-framework
   pip install -r requirements.txt
   pip install -e .
   ```

3. **Run tests**:
   ```powershell
   python test_simple.py
   pytest tests/
   ```

## Recommended Locations to Save

- **Desktop**: `C:\Users\Ahmadudu\Desktop\distributed-dl-framework`
- **Documents**: `C:\Users\Ahmadudu\Documents\Projects\distributed-dl-framework`
- **Downloads**: `C:\Users\Ahmadudu\Downloads\distributed-dl-framework`
- **External Drive**: `D:\Projects\distributed-dl-framework`
- **Cloud Storage**: OneDrive, Google Drive, Dropbox folder
