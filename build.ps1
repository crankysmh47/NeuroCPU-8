param([string]$Toolchain = "$PSScriptRoot/tools-local/avr/bin", [switch]$Acceptance, [switch]$Transformer, [switch]$Language, [switch]$Wide)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    function Invoke-Checked($program, $arguments) {
        & $program @arguments
        if ($LASTEXITCODE) { throw "$program exited with $LASTEXITCODE" }
    }
    $gcc = Join-Path $Toolchain 'avr-gcc.exe'
    $objcopy = Join-Path $Toolchain 'avr-objcopy.exe'
    $size = Join-Path $Toolchain 'avr-size.exe'
    $common = @('-mmcu=atmega328p','-DF_CPU=16000000UL','-Os','-g','-std=gnu11',
        '-Wall','-Wextra','-Werror','-ffunction-sections','-fdata-sections',
        '-Icore','-Igenerated','-Wl,--gc-sections')
    $sources = @('core/bytecode.c','core/compiler.c','core/ui.c','generated/model.c',
        'avr/board.c','avr/infer.S','avr/vm.S')
    $output = 'release'
    if ($Transformer) {
        $output = 'release/v3'
        New-Item -ItemType Directory -Force $output | Out-Null
        $common = @('-Iv3','-DNEURO_V3') + $common
        $sources = ($sources | Where-Object { $_ -ne 'avr/infer.S' }) + @('v3/infer.c','v3/dot.S')
    }
    if ($Language) {
        if ($Transformer) { throw 'Choose -Language or -Transformer, not both' }
        $output = 'release/v31'
        if ($Wide) { throw 'Research -Wide belongs to b3c04d5. Use the guarded -Language release.' }
        New-Item -ItemType Directory -Force $output | Out-Null
        $common = @('-Iv31','-DNEURO_V3','-DNEURO_V31') + $common
        $sources = ($sources | Where-Object { $_ -ne 'avr/infer.S' }) +
            @('v31/infer.c','v31/expanded.c','v3/dot.S')
    }
    foreach ($mode in 'final','diagnostic') {
        $base = "$output/$mode"
        $flags = @()
        if ($mode -eq 'diagnostic') { $flags += '-DDIAGNOSTIC' }
        Invoke-Checked $gcc ($common + $flags + $sources + @("-Wl,-Map=$base.map",'-o',"$base.elf"))
        Invoke-Checked $objcopy @('-O','ihex','-R','.eeprom',"$base.elf","$base.hex")
        Invoke-Checked $size @('-A',"$base.elf") | Tee-Object "$base.size.txt"
    }
    if ($Acceptance) {
        if (!(Test-Path host/target_cases.h)) { throw "Run python tests/test.py first." }
        Invoke-Checked $gcc ($common + @("-Ihost","tests/target.c","-o","tools-local/target.elf") +
            ($sources | Where-Object { $_ -notin "avr/board.c","core/ui.c" }))
    }
} finally { Pop-Location }
