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
New-Item -ItemType Directory -Force "$lab/release", "$lab/v3", "$lab/v31", "$lab/tools-local", $check | Out-Null
foreach ($folder in 'avr','core','generated','reference','host','tests') {
    New-Item -ItemType Directory "$lab/$folder" | Out-Null
    git -C $root ls-files "$folder/*" | ForEach-Object { Copy-Item "$root/$_" "$lab/$folder/" }
}
Copy-Item "$root/release/v31" "$lab/release/" -Recurse
foreach ($file in 'build.ps1','HANDOFF.md','V311_RELEASE_RESULTS.md','SUPPORTED_COMMANDS.md','NeuroCPU8-V31.atsln','NeuroCPU8-V31.cproj') {
    Copy-Item "$root/$file" $lab
}
Copy-Item "$root/v3/dot.S" "$lab/v3/"
foreach ($file in 'infer.c','expanded.c','trace.h','grammar.h','vectors.h','vectors.json','weights.h','UPLOAD.md','language.json','extra.json') {
    Copy-Item "$PSScriptRoot/$file" "$lab/v31/"
}
New-Item -ItemType Directory "$lab/v31/release_model" | Out-Null
Copy-Item "$PSScriptRoot/release_model/comparison.json" "$lab/v31/release_model/"
tar -xf $source -C $lab tools-local
if ($LASTEXITCODE) { throw 'Extracting the V1 tool bundle failed' }
Push-Location $lab
try {
    Get-ChildItem 'release/v31' -File | Get-FileHash | ForEach-Object {
        "$($_.Hash)  release/v31/$(Split-Path $_.Path -Leaf)"
    } | Set-Content -Encoding ascii SHA256SUMS.txt
} finally { Pop-Location }
tar -a -cf $destinationPath -C $lab .
if ($LASTEXITCODE) { throw 'ZIP creation failed' }
tar -xf $destinationPath -C $check
if ($LASTEXITCODE) { throw 'ZIP extraction failed' }
Get-ChildItem "$check/tools-local/*.zip" | ForEach-Object {
    tar -xf $_.FullName -C "$check/tools-local"
    if ($LASTEXITCODE) { throw "Tool extraction failed: $($_.Name)" }
}
powershell -NoProfile -ExecutionPolicy Bypass -File "$check/build.ps1" -Language | Out-Null
if ($LASTEXITCODE) { throw 'Rebuild from archive failed' }
foreach ($image in 'diagnostic','final') {
    $file = "release/v31/$image.hex"
    $expected = (Get-FileHash "$root/$file").Hash
    if ((Get-FileHash "$check/$file").Hash -ne $expected) { throw "$image HEX mismatch" }
    "$image HEX reproduced $expected"
}
"ZIP SHA256 $((Get-FileHash $destinationPath).Hash)"
