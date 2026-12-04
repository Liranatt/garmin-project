# One-time setup: creates the project's own role + database in a local PostgreSQL.
# Reads POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_DB from .env (never printed).
# psql will prompt for the password of the `postgres` superuser.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup_local_db.ps1
param(
    [string]$Psql = "",
    [string]$SuperUser = "postgres"
)

$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root ".env"
if (-not (Test-Path $envFile)) { throw ".env not found at $envFile" }

$vars = @{}
Get-Content $envFile | ForEach-Object {
    if ($_ -match '^\s*([A-Z_]+)\s*=\s*(.*)\s*$') { $vars[$Matches[1]] = $Matches[2] }
}
foreach ($k in "POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB") {
    if (-not $vars[$k]) { throw "$k missing in .env" }
}

if (-not $Psql) {
    $Psql = (Get-ChildItem "C:\Program Files\PostgreSQL\*\bin\psql.exe" -ErrorAction SilentlyContinue |
             Sort-Object { [int]$_.Directory.Parent.Name } -Descending | Select-Object -First 1).FullName
}
if (-not $Psql) { throw "psql.exe not found; pass -Psql <path>" }

$sql = @'
SELECT format('CREATE ROLE %I LOGIN PASSWORD %L', :'u', :'pw')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'u') \gexec
SELECT format('ALTER ROLE %I LOGIN PASSWORD %L', :'u', :'pw') \gexec
SELECT format('CREATE DATABASE %I OWNER %I', :'db', :'u')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'db') \gexec
'@

Write-Host "Creating role '$($vars.POSTGRES_USER)' and database '$($vars.POSTGRES_DB)'."
Write-Host "Enter the password of the '$SuperUser' user when psql asks for it."
# SQL goes through a temp file (not stdin) so psql's password prompt reads the keyboard.
$sqlFile = Join-Path ([IO.Path]::GetTempPath()) "garmin_setup_$PID.sql"
Set-Content -Path $sqlFile -Value $sql -Encoding ASCII
try {
    & $Psql -h localhost -U $SuperUser -d postgres -v ON_ERROR_STOP=1 -q -f $sqlFile `
        -v "u=$($vars.POSTGRES_USER)" -v "pw=$($vars.POSTGRES_PASSWORD)" -v "db=$($vars.POSTGRES_DB)"
    $code = $LASTEXITCODE
} finally {
    Remove-Item $sqlFile -ErrorAction SilentlyContinue
}
if ($code -ne 0) { throw "psql failed (exit $code)" }
Write-Host "Done. Local database is ready."
