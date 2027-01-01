<#
.SYNOPSIS
    Install a trusted, freshly built BioVision folder for the current user.
.DESCRIPTION
    The default source is dist\BioVision beside this script. The destination is
    the current user's local Programs folder under BioVision. The shortcut is
    BioVision.lnk on the user's desktop. Neither destination may already exist.
    No application is launched. No network access or administrator rights are needed.
.PARAMETER SourceDirectory
    Absolute local path of the BioVision distribution. The leaf must be BioVision.
.PARAMETER CheckOnly
    Validate source, destinations and size without writing any files.
.EXAMPLE
    .\install_windows.ps1 -CheckOnly
.EXAMPLE
    .\install_windows.ps1
#>
[CmdletBinding()]
param(
    [string]$SourceDirectory = (Join-Path $PSScriptRoot 'dist\BioVision'),
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$maxBytes = [long]10000000000

function Assert-LocalPath([string]$Path) {
    if ($Path -notmatch '^[A-Za-z]:\\[^:/*?"<>|]+$' -or
        $Path -match '(^|\\)\.{1,2}(\\|$)|[. ](\\|$)|\\\\' -or
        [IO.Path]::GetFullPath($Path) -ne $Path) {
        throw "Expected an absolute, normalized local path: $Path"
    }
    $drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($Path))
    if ($drive.DriveType -ne [IO.DriveType]::Fixed) {
        throw "Use a local fixed drive: $Path"
    }
    $current = $drive.RootDirectory.FullName
    foreach ($component in $Path.Substring(3).Split('\')) {
        $current = [IO.Path]::Combine($current, $component)
        try {
            $flags = [IO.File]::GetAttributes($current)
        } catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] {
            break
        }
        if ($flags -band [IO.FileAttributes]::ReparsePoint) {
            throw "Reparse points are unsupported: $current"
        }
        if ($current -ne $Path -and -not ($flags -band [IO.FileAttributes]::Directory)) {
            throw "A parent is not a directory: $current"
        }
    }
}

function Assert-UnusedPath([string]$Path) {
    Assert-LocalPath $Path
    try {
        [void][IO.File]::GetAttributes($Path)
    } catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] {
        return
    }
    throw "Refusing to overwrite $Path"
}

function Test-BioVisionFiles([string]$Root) {
    $exe = Join-Path $Root 'BioVision.exe'
    $ico = Join-Path $Root '_internal\BioVision.ico'
    foreach ($file in @($exe, $ico)) {
        Assert-LocalPath $file
        if (-not [IO.File]::Exists($file)) { throw "Missing required file: $file" }
    }
    $reader = [IO.BinaryReader]::new([IO.File]::OpenRead($exe))
    try {
        if ($reader.ReadUInt16() -ne 0x5a4d) { throw 'Invalid executable header.' }
        $reader.BaseStream.Position = 60
        $reader.BaseStream.Position = $reader.ReadUInt32()
        if ($reader.ReadUInt32() -ne 0x4550) { throw 'Invalid Windows PE header.' }
    } finally {
        $reader.Dispose()
    }
    $reader = [IO.BinaryReader]::new([IO.File]::OpenRead($ico))
    try {
        if ($reader.ReadUInt32() -ne 65536) { throw 'Expected a Windows icon.' }
        $count = $reader.ReadUInt16()
        $seen = @{}
        for ($n = 0; $n -lt $count; $n++) {
            $width = [int]$reader.ReadByte()
            $height = [int]$reader.ReadByte()
            if ($width -ne $height) { throw 'Expected square icon entries.' }
            if ($width -eq 0) { $width = 256 }
            [void]$reader.ReadBytes(6)
            $length = [long]$reader.ReadUInt32()
            $offset = [long]$reader.ReadUInt32()
            if ($offset -lt (6 + 16 * $count) -or $length -lt 16 -or
                ($offset + $length) -gt $reader.BaseStream.Length) {
                throw 'Invalid icon directory entry.'
            }
            $seen[$width] = $true
        }
        foreach ($size in @(16,24,32,48,64,128,256)) {
            if (-not $seen.ContainsKey($size)) { throw "Missing icon size: $size" }
        }
    } finally {
        $reader.Dispose()
    }
}

$local = [Environment]::GetFolderPath('LocalApplicationData')
$desktop = [Environment]::GetFolderPath('DesktopDirectory')
if (-not $local -or -not $desktop) { throw 'LocalAppData or Desktop unavailable.' }
$programs = Join-Path $local 'Programs'
$target = Join-Path $programs 'BioVision'
$link = Join-Path $desktop 'BioVision.lnk'
$source = $SourceDirectory.TrimEnd('\')
Assert-LocalPath $source
if ([IO.Path]::GetFileName($source) -ne 'BioVision' -or
    -not [IO.Directory]::Exists($source)) { throw 'Expected a BioVision distribution folder.' }
Assert-UnusedPath $target
Assert-UnusedPath $link
foreach ($location in @($target, $link)) {
    if ($location.StartsWith(($source + '\'), [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Installation paths cannot be inside the source.'
    }
}
Test-BioVisionFiles $source

# Walk one level at a time so no nested junction is ever traversed.
$pending = [Collections.Generic.Stack[string]]::new()
$pending.Push($source)
$files = [Collections.Generic.List[string]]::new()
$total = [long]0
while ($pending.Count -gt 0) {
    $folder = $pending.Pop()
    Assert-LocalPath $folder
    foreach ($entry in [IO.DirectoryInfo]::new($folder).EnumerateFileSystemInfos()) {
        if ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Unsupported reparse point: $($entry.FullName)"
        }
        if ($entry.Name -match '[. ]$') { throw "Invalid file name: $($entry.Name)" }
        if ($entry.Attributes -band [IO.FileAttributes]::Directory) {
            $pending.Push($entry.FullName)
        } else {
            $total += $entry.Length
            if ($total -gt $maxBytes) { throw 'The distribution exceeds 10 GB.' }
            $files.Add($entry.FullName)
        }
    }
}
$drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($target))
if ($drive.AvailableFreeSpace -lt $total) { throw 'Insufficient installation space.' }
Write-Output "Verified $($files.Count) files, $total bytes. Target: $target. Shortcut: $link"
if ($CheckOnly) { return }

# Stage privately on the destination volume. No overwrite or recursive removal.
$id = [Guid]::NewGuid().ToString('N')
$stage = Join-Path $programs "BioVision-stage-$id"
$tempLink = Join-Path $desktop "BioVision-stage-$id.lnk"
Assert-UnusedPath $stage
Assert-UnusedPath $tempLink
try {
    [void][IO.Directory]::CreateDirectory($stage)
    $written = [long]0
    foreach ($file in $files) {
        Assert-LocalPath $file
        $relative = $file.Substring($source.Length + 1)
        $dest = [IO.Path]::GetFullPath([IO.Path]::Combine($stage, $relative))
        if (-not $dest.StartsWith(($stage + '\'), [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Invalid relative path.'
        }
        Assert-LocalPath $dest
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest))
        [IO.File]::Copy($file, $dest, $false)
        $written += [IO.FileInfo]::new($dest).Length
        if ($written -gt $maxBytes) { throw 'The copy exceeds 10 GB.' }
    }
    if ($written -ne $total) { throw 'Source size changed while copying.' }
    Test-BioVisionFiles $stage
    foreach ($relative in @('BioVision.exe', '_internal\BioVision.ico')) {
        $original = Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $source $relative)
        $copy = Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $stage $relative)
        if ($copy.Hash -ne $original.Hash) { throw "Copy mismatch: $relative" }
    }
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($tempLink)
    $shortcut.TargetPath = Join-Path $target 'BioVision.exe'
    $shortcut.WorkingDirectory = $target
    $shortcut.IconLocation = (Join-Path $target '_internal\BioVision.ico') + ',0'
    $shortcut.Description = 'BioVision - Offline animal and plant identification'
    $shortcut.Save()
    $saved = $shell.CreateShortcut($tempLink)
    if ($saved.TargetPath -ne $shortcut.TargetPath -or $saved.WorkingDirectory -ne $target -or
        $saved.IconLocation -ne $shortcut.IconLocation -or $saved.Arguments) {
        throw 'Shortcut verification failed.'
    }
    Assert-LocalPath $stage
    Assert-LocalPath $tempLink
    Assert-UnusedPath $target
    Assert-UnusedPath $link
    [IO.Directory]::Move($stage, $target)
    [IO.File]::Move($tempLink, $link)
    Write-Output "Installed BioVision. Start it from $link"
} catch {
    Write-Warning "Install interrupted. Inspect $target, $stage and $tempLink before retrying."
    throw
}
