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
$testDir = (New-Item -ItemType Directory -Path (Join-Path $buildDir 'smoke') -Force).FullName

function Invoke-Checked([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with $LASTEXITCODE" }
}
function Invoke-Adb([string[]]$Arguments) {
    Invoke-Checked $adb (@('-P', "$Port", '-s', $Serial) + $Arguments)
}

Invoke-Checked "$Jdk/bin/javac.exe" @('--release', '8', '-encoding', 'UTF-8', '-classpath',
    "$android;$buildDir/app.jar", '-d', $testDir, "$PSScriptRoot/tests/ImagePreparationSmoke.java")
Invoke-Checked "$tools/d8.bat" @('--min-api', '29', '--lib', $android, '--classpath', "$buildDir/app.jar",
    '--output', "$testDir/smoke.jar", "$testDir/org/acantosis/capture/ImagePreparationSmoke.class")
$packagePath = Invoke-Adb @('shell', 'pm', 'path', 'org.acantosis.capture')
if (!$packagePath -or !$packagePath.StartsWith('package:')) { throw 'Install AN-APP-004 before testing.' }
$apk = $packagePath.Trim().Substring(8)
$deviceHash = (Invoke-Adb @('shell', 'sha256sum', $apk)).Split(' ')[0]
if ($deviceHash -ne (Get-FileHash -LiteralPath "$buildDir/an-app-004.apk").Hash) { throw 'Installed APK differs from this build.' }
$remote = '/data/local/tmp/an-app-004-smoke-' + [guid]::NewGuid().ToString('N') + '.jar'
try {
    Invoke-Adb @('push', "$testDir/smoke.jar", $remote)
    Invoke-Adb @('shell', "CLASSPATH=${apk}:$remote app_process /system/bin org.acantosis.capture.ImagePreparationSmoke")
} finally {
    Invoke-Adb @('shell', 'rm', '-f', $remote)
}
