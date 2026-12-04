# Moving the data from the Windows PC to the server

Source: local PostgreSQL 18 on Windows, database `garmin`, plus `data/raw/fit` (and photos, if any).
Target: the compose `db` service on the server (`~/health`, or wherever the repo is cloned).
Nothing here deletes anything on the PC. Do it once, before the first scheduled run.

## 0. On the server: stack up, empty

```bash
cd ~/health
ops/setup.sh init
ops/setup.sh garmin
ops/setup.sh up           # db, api, web
```

The api creates/updates its schema on first sync (`ensure_startup_schema`), but the restore below brings the
tables with it, so restore first.

## 1. On the PC: dump (PowerShell)

Custom format (`-Fc`), version 18 client so it matches the server (`postgres:18`):

```powershell
& "C:\Program Files\PostgreSQL\18\bin\pg_dump.exe" -h localhost -p 5432 -U <your_pg_user> -d garmin `
  -Fc --no-owner --no-privileges -f "$env:USERPROFILE\garmin.dump"
```

It asks for the local password (or set `PGPASSWORD` for this session only). Adjust the `18` path if installed elsewhere.
`*.dump` is in `.gitignore`: keep the file out of the repo.

## 2. Copy to the server

From the PC (OpenSSH is built into Windows):

```powershell
scp "$env:USERPROFILE\garmin.dump" liranserver.home:~/health/garmin.dump

# raw FIT files (strength sets are rebuilt from them) and any photos; trailing slashes matter with rsync,
# scp -r is fine too
scp -r data\raw\fit liranserver.home:~/health/data/raw/
# if data/photos exists on the PC:
scp -r data\photos liranserver.home:~/health/data/
# optional: the CSVs written by the --local mode
scp data\daily_metrics.csv data\activities.csv liranserver.home:~/health/data/
```

Make sure `~/health/data` is owned by the user that runs compose (`ls -ld ~/health/data`); the containers run as that uid.

## 3. On the server: restore into the compose db

The dump goes in through stdin, so `pg_restore` inside the container needs no extra mounts and the
password stays in the container's environment:

```bash
cd ~/health
export HEALTH_UID=$(id -u) HEALTH_GID=$(id -g)
docker compose exec -T db sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --no-owner --no-privileges --clean --if-exists --exit-on-error' < garmin.dump
```

`--clean --if-exists` makes it re-runnable (it replaces the objects it restores). Warnings about extensions that
do not exist are harmless; any other error stops the restore because of `--exit-on-error`.

## 4. Check

```bash
docker compose exec db sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "\dt" -c "select max(date) from daily_metrics"'
curl -s http://127.0.0.1:8098/api/v1/snapshot/latest | head -c 300; echo
```

Compare row counts with the PC (`select count(*) from daily_metrics;` on both). Then run one sync to close the gap:

```bash
ops/nightly.sh morning && tail -n 30 logs/$(date +%F)-morning.log
```

When it all matches, `rm ~/health/garmin.dump` (it holds all your health data) and delete the PC copy once you have a backup you trust.

## Later: backups

`docker compose exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" -Fc "$POSTGRES_DB"' > backups/garmin-$(date +%F).dump`
(create `backups/` first; it is not in git). The compose named volume is `health_pgdata`.
