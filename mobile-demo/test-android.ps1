param(
    [Parameter(Mandatory)][string]$Build,
    [Parameter(Mandatory)][string]$Sdk,
    [Parameter(Mandatory)][string]$Jdk,
    [Parameter(Mandatory)][string]$Serial,
    [int]$Port = 5038
)
$ErrorActionPreference = 'Stop'
$buildDir = (Resolve-Path -LiteralPath $Build).Path
$env:JAVA_HOME = $Jdk
$tools = Join-Path $Sdk 'build-tools/35.0.0'
$android = Join-Path $Sdk 'platforms/android-34/android.jar'
$adb = Join-Path $Sdk 'platform-tools/adb.exe'
$remote = '/data/local/tmp/an-app-smoke-' + [guid]::NewGuid().ToString('N')
$testDir = (New-Item -ItemType Directory -Path (Join-Path $buildDir 'smoke') -Force).FullName
function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with $LASTEXITCODE" }
}
function Invoke-Adb([string[]]$Arguments) {
    Invoke-Checked $adb (@('-P', "$Port", '-s', $Serial) + $Arguments)
}
Invoke-Checked "$Jdk/bin/javac.exe" @('--release', '8', '-encoding', 'UTF-8', '-classpath',
    "$android;$buildDir/app.jar", '-d', $testDir, "$PSScriptRoot/AndroidSmoke.java")
Invoke-Checked "$tools/d8.bat" @('--min-api', '29', '--lib', $android, '--classpath', "$buildDir/app.jar",
    '--output', "$testDir/smoke.jar", "$testDir/org/acantosis/demo/AndroidSmoke.class")
Invoke-Adb @('shell', 'mkdir', $remote)
$native = @('libonnxruntime.so', 'libonnxruntime4j_jni.so')
try {
    Invoke-Adb @('push', "$buildDir/acantosis-demo.apk", "$remote/app.apk")
    Invoke-Adb @('push', "$testDir/smoke.jar", "$remote/smoke.jar")
    foreach ($name in $native) {
        Invoke-Adb @('push', "$buildDir/runtime/jni/arm64-v8a/$name", "$remote/$name")
    }
    Invoke-Adb @('shell', "LD_LIBRARY_PATH=$remote CLASSPATH=${remote}/app.apk:${remote}/smoke.jar app_process /system/bin org.acantosis.demo.AndroidSmoke $remote $remote/app.apk")
} finally {
    Invoke-Adb (@('shell', 'rm', '-f', "$remote/app.apk", "$remote/smoke.jar") + @($native | ForEach-Object { "$remote/$_" }))
    Invoke-Adb @('shell', 'rmdir', $remote)
}
