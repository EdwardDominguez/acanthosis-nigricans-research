param(
    [Parameter(Mandatory)][string]$VerifiedCheckout,
    [Parameter(Mandatory)][string]$RuntimeAar,
    [Parameter(Mandatory)][string]$Sdk,
    [Parameter(Mandatory)][string]$Jdk
)
$ErrorActionPreference = 'Stop'

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with $LASTEXITCODE" }
}

$checkout = (Resolve-Path -LiteralPath $VerifiedCheckout).Path
$aar = (Resolve-Path -LiteralPath $RuntimeAar).Path
$commit = Invoke-Checked 'git' @('-C', $checkout, 'rev-parse', 'HEAD')
if ($commit -ne 'c9442307a63b2606baf20f7e1db89164dccfae78') {
    throw 'Select the verified AN-INFRA-001 checkout at c944230.'
}
$inventoryJson = Invoke-Checked 'git' @('-C', $checkout, 'show', 'HEAD:experiments/AN-INFRA-001.json')
$inventory = $inventoryJson | Out-String | ConvertFrom-Json
$build = (New-Item -ItemType Directory -Path (Join-Path $PSScriptRoot ('build/' + [guid]::NewGuid())) -Force).FullName
$tools = Join-Path $Sdk 'build-tools/35.0.0'
$android = Join-Path $Sdk 'platforms/android-34/android.jar'
$env:JAVA_HOME = $Jdk
$assets = New-Item -ItemType Directory -Path "$build/assets"
$classes = New-Item -ItemType Directory -Path "$build/classes"
$runtime = New-Item -ItemType Directory -Path "$build/runtime"

$models = [ordered]@{
    'mixed.onnx' = 'experiments/AN-E1-002/pc-int8-classifier-01/mobilenetv3-small-int8-qdq.onnx'
    'reference.ort' = 'experiments/AN-E1-002/mobile-prelim/fp32/mobilenetv3-small-fp32.with_runtime_opt.ort'
}
foreach ($name in $models.Keys) {
    $entry = $inventory.artifacts | Where-Object path -eq $models[$name]
    $source = Join-Path $checkout $models[$name]
    if (!$entry -or (Get-Item -LiteralPath $source).Length -ne $entry.bytes -or
        (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash -ne $entry.sha256) {
        throw "Model integrity check failed for $name."
    }
    Copy-Item -LiteralPath $source -Destination (Join-Path $assets.FullName $name)
}

$validation = Invoke-Checked 'git' @('-C', $checkout, 'show', 'HEAD:exploration/AnMobileValidation.java')
$validation = $validation -join [Environment]::NewLine
$harness = $validation.IndexOf('    private static long memory(', [StringComparison]::Ordinal)
if ($harness -lt 0) { throw 'Expected benchmark harness boundary is missing.' }
$validation = $validation.Substring(0, $harness) + '}'
foreach ($signature in @('float[] preprocess(', 'float[] infer(', 'int argmax(')) {
    $declaration = "private static $signature"
    if (!$validation.Contains($declaration)) { throw "Expected method missing: $signature" }
    $validation = $validation.Replace($declaration, "static $signature")
}
"package org.acantosis.capture;`n$validation" | Set-Content -LiteralPath "$build/AnMobileValidation.java" -Encoding utf8

Push-Location $runtime.FullName
try {
    Invoke-Checked "$Jdk/bin/jar.exe" @('xf', $aar)
} finally {
    Pop-Location
}
$sources = @(Get-ChildItem -LiteralPath $PSScriptRoot -Filter *.java -File | ForEach-Object FullName)
Invoke-Checked "$Jdk/bin/javac.exe" (@('--release', '8', '-encoding', 'UTF-8', '-classpath', "$android;$runtime/classes.jar",
    '-d', $classes.FullName, "$build/AnMobileValidation.java") + $sources)
Invoke-Checked "$Jdk/bin/jar.exe" @('cf', "$build/app.jar", '-C', $classes.FullName, '.')
Invoke-Checked "$tools/d8.bat" @('--min-api', '29', '--lib', $android, '--output', $build,
    "$build/app.jar", "$runtime/classes.jar")
Copy-Item -LiteralPath "$PSScriptRoot/AndroidManifest.xml" -Destination "$build/AndroidManifest.xml"
Push-Location $build
try {
    Invoke-Checked "$tools/aapt2.exe" @('link', '-I', $android, '--manifest', 'AndroidManifest.xml',
        '-A', 'assets', '-o', 'unsigned.apk')
    Invoke-Checked "$Jdk/bin/jar.exe" @('uf', 'unsigned.apk', 'classes.dex')
    Copy-Item -Recurse -LiteralPath "$runtime/jni" -Destination "$build/lib"
    Invoke-Checked "$Jdk/bin/jar.exe" @('uf', 'unsigned.apk', 'lib')
    Invoke-Checked "$tools/zipalign.exe" @('-f', '4', 'unsigned.apk', 'aligned.apk')
} finally {
    Pop-Location
}
$key = Join-Path $PSScriptRoot 'build/demo.keystore'
if (!(Test-Path -LiteralPath $key)) {
    Invoke-Checked "$Jdk/bin/keytool.exe" @('-genkeypair', '-keystore', $key, '-storepass', 'android',
        '-keypass', 'android', '-alias', 'demo', '-keyalg', 'RSA', '-validity', '365', '-dname', 'CN=AN-APP-004')
}
Invoke-Checked "$tools/apksigner.bat" @('sign', '--ks', $key, '--ks-pass', 'pass:android',
    '--out', "$build/an-app-004.apk", "$build/aligned.apk")
Invoke-Checked "$tools/apksigner.bat" @('verify', "$build/an-app-004.apk")
$apk = Join-Path $PSScriptRoot 'build/an-app-004.apk'
Copy-Item -LiteralPath "$build/an-app-004.apk" -Destination $apk -Force
Write-Output $apk

