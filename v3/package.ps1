param(
    [Parameter(Mandatory=$true)][string]$Destination,
    [Parameter(Mandatory=$true)][string]$ToolBundle
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot/..").Path
$source = (Resolve-Path $ToolBundle).Path
$destinationPath = [IO.Path]::GetFullPath($Destination)
if (Test-Path $destinationPath) { throw "Archive already exists: $destinationPath" }
$work = Join-Path $root ("tools-local/package-" + [guid]::NewGuid())
$lab = Join-Path $work 'lab'
$check = Join-Path $work 'check'
New-Item -ItemType Directory -Force "$lab/release", "$lab/v3", "$lab/tools-local", $check | Out-Null
foreach ($folder in 'avr','core','generated','reference','host','tests') {
    New-Item -ItemType Directory "$lab/$folder" | Out-Null
    git -C $root ls-files "$folder/*" | ForEach-Object { Copy-Item "$root/$_" "$lab/$folder/" }
}
Copy-Item "$root/release/v3" "$lab/release/" -Recurse
foreach ($file in 'build.ps1','HANDOFF.md','V3_RESULTS.md','NeuroCPU8-V3.atsln','NeuroCPU8-V3.cproj') {
    Copy-Item "$root/$file" $lab
}
foreach ($file in 'infer.c','dot.S','vectors.h','vectors.json','weights.h','UPLOAD.md') {
    Copy-Item "$PSScriptRoot/$file" "$lab/v3/"
}
tar -xf $source -C $lab tools-local
if ($LASTEXITCODE) { throw 'Extracting the V1 tool bundle failed' }
tar -a -cf $destinationPath -C $lab .
if ($LASTEXITCODE) { throw 'ZIP creation failed' }
tar -xf $destinationPath -C $check
if ($LASTEXITCODE) { throw 'ZIP extraction failed' }
Get-ChildItem "$check/tools-local/*.zip" | ForEach-Object {
    tar -xf $_.FullName -C "$check/tools-local"
    if ($LASTEXITCODE) { throw "Tool extraction failed: $($_.Name)" }
}
powershell -NoProfile -ExecutionPolicy Bypass -File "$check/build.ps1" -Transformer | Out-Null
if ($LASTEXITCODE) { throw 'Rebuild from archive failed' }
foreach ($image in 'diagnostic','final') {
    $file = "release/v3/$image.hex"
    $expected = (Get-FileHash "$root/$file").Hash
    if ((Get-FileHash "$check/$file").Hash -ne $expected) { throw "$image HEX mismatch" }
    "$image HEX reproduced $expected"
}
"ZIP SHA256 $((Get-FileHash $destinationPath).Hash)"
