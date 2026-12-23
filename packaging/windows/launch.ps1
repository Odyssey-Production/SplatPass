# Installs SplatPass in its own folder on the first run, then runs it. Writes nowhere else:
# not the user's Python, uv cache or PATH. ASCII only: PowerShell 5 misreads anything else.
param([string]$Action = 'run')
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
# Longest path the installed packages add to the folder of SplatPass.
$deepest = 160

function Stop-With($message) {
    Write-Host "error: $message" -ForegroundColor Red
    exit 1
}

function Get-Dropped {
    $line = $env:SPLATPASS_CMDLINE
    $found = [regex]::Match($line, '(?i)SplatPass\.bat"?')
    if (-not $found.Success) { return }
    $rest = $line.Substring($found.Index + $found.Length).TrimEnd()
    # cmd /c ""x.bat" a b" wraps the whole line in one more pair of quotes.
    if ($line -match '(?i)/c\s+""' -and $rest.EndsWith('"')) {
        $rest = $rest.Substring(0, $rest.Length - 1)
    }
    # Explorer quotes names with spaces, so a name without quotes has none.
    foreach ($one in [regex]::Matches($rest, '"([^"]*)"|[^\s"]+')) {
        if ($one.Groups[1].Success) { $one.Groups[1].Value } else { $one.Value }
    }
}

$videos = @()
if ($Action -eq 'run') { $videos = @(Get-Dropped) }
if ($env:SPLATPASS_DRY_RUN) {
    [Console]::OutputEncoding = [Text.Encoding]::UTF8
    $videos
}
if ($Action -eq 'run' -and -not $videos) {
    Stop-With 'drop a video, or a folder of pictures, on SplatPass.bat'
}
foreach ($video in $videos) {
    if (-not (Test-Path -LiteralPath $video)) { Stop-With "$video does not exist" }
}

$longPaths = $env:SPLATPASS_LONG_PATHS
if (-not $longPaths) {
    $key = 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem'
    $longPaths = (Get-ItemProperty $key).LongPathsEnabled
}
if ("$longPaths" -ne '1' -and $root.Length + $deepest -gt 259) {
    Stop-With "the path of this folder is too long for Windows: move SplatPass to a folder with a path under $(259 - $deepest) characters, such as C:\SplatPass"
}
try {
    $probe = Join-Path $root 'write_test'
    [IO.File]::WriteAllText($probe, '')
    Remove-Item -LiteralPath $probe
} catch {
    Stop-With "cannot write in $root : move SplatPass to a folder of yours, such as Documents"
}

# Gigabytes still to be written: a cut download leaves temporary folders that uv never takes up
# again, so they go, and what was downloaded completely is not asked for twice.
function Get-Room {
    Get-ChildItem (Join-Path $root '.uv\cache') -Filter '.tmp*' -Force -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    $here = Get-ChildItem (Join-Path $root '.uv') -Recurse -File -Force -ErrorAction SilentlyContinue |
        Measure-Object Length -Sum
    [Math]::Max(1, [Math]::Ceiling(10 - $here.Sum / 1GB))
}

if ($env:SPLATPASS_DRY_RUN) {
    if ($env:SPLATPASS_DRY_RUN -eq 'room') { "room $(Get-Room)" }
    exit 0
}

# Everything stays in this folder, and nothing of the user's Python is read.
$env:UV_CACHE_DIR = Join-Path $root '.uv\cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root '.uv\python'
$env:UV_PROJECT_ENVIRONMENT = Join-Path $root '.venv'
$env:UV_PYTHON = '3.13'
$env:UV_PYTHON_PREFERENCE = 'only-managed'
$env:UV_PYTHON_INSTALL_BIN = '0'
$env:UV_PYTHON_INSTALL_REGISTRY = '0'
$env:UV_NO_CONFIG = '1'
$env:SPLATPASS_CACHE = Join-Path $root '.cache'
$env:PYTHONNOUSERSITE = '1'
Remove-Item Env:PYTHONPATH, Env:PYTHONHOME, Env:VIRTUAL_ENV -ErrorAction SilentlyContinue
$env:PATH = (Join-Path $root 'ffmpeg\bin') + ';' + $env:PATH

$python = Join-Path $root '.venv\Scripts\python.exe'
$marker = Join-Path $root '.venv\installed'
$lock = (Get-FileHash -LiteralPath (Join-Path $root 'uv.lock')).Hash
if (-not (Test-Path -LiteralPath $marker) -or (Get-Content -LiteralPath $marker) -ne $lock) {
    Write-Host 'First run: about 3.8 GB to download (PyTorch is 3.6 GB), about 8 GB on disk, in'
    Write-Host "  $root"
    # Held while installing: another window would clear the folders of this download.
    try {
        $held = [IO.File]::Open((Join-Path $root 'installing'), 'OpenOrCreate', 'Write', 'None')
    } catch {
        Stop-With 'another window is installing SplatPass: wait for it'
    }
    $room = Get-Room
    $drive = New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($root))
    if ($drive.AvailableFreeSpace -lt $room * 1GB) {
        Stop-With "$room GB of free space are needed on $($drive.Name)"
    }
    $uv = Join-Path $root 'uv.exe'
    if (-not (Test-Path -LiteralPath $uv)) { $uv = 'uv' }
    & $uv sync --frozen --no-dev --project $root
    if ($LASTEXITCODE -ne 0) {
        Stop-With 'the installation did not finish: check the connection and run it again, what was downloaded completely is kept'
    }
    # The Microsoft C++ runtime goes beside the Python of this folder, for a machine without it.
    Get-ChildItem $env:UV_PYTHON_INSTALL_DIR -Directory -Filter 'cpython-*' -ErrorAction SilentlyContinue |
        ForEach-Object {
            foreach ($dll in Get-ChildItem (Join-Path $root 'vcredist') -ErrorAction SilentlyContinue) {
                $there = Join-Path $_.FullName $dll.Name
                if (-not (Test-Path -LiteralPath $there)) { Copy-Item -LiteralPath $dll.FullName $there }
            }
        }
    Set-Content -LiteralPath $marker -Value $lock
    $held.Close()
}

if ($Action -eq 'check') {
    & $python -m splatpass.cli check
    exit $LASTEXITCODE
}
$code = 0
foreach ($video in $videos) {
    $item = Get-Item -LiteralPath $video
    if ($item.PSIsContainer) {
        $name = $item.Name
        $beside = $item.Parent.FullName
    } else {
        $name = $item.BaseName
        $beside = $item.DirectoryName
    }
    $output = Join-Path $beside "${name}_passes"
    & $python -m splatpass.cli run $item.FullName.TrimEnd('\') $output
    if ($LASTEXITCODE -ne 0) { $code = $LASTEXITCODE }
}
exit $code
