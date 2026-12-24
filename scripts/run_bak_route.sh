#!/usr/bin/env bash
# One-command AdventureWorks2014 import via Microsoft's .bak and a local SQL Server container.
# Run from the SHARE2 folder:  bash scripts/run_bak_route.sh
# Needs: Docker Desktop running (Rosetta x86/amd64 emulation on), python3.12 (brew install python@3.12).
set -euo pipefail
cd "$(dirname "$0")/.."

docker info >/dev/null 2>&1 || { echo "Docker is not running. Open Docker Desktop and retry."; exit 1; }
PY=/opt/homebrew/opt/python@3.12/bin/python3.12
[ -x "$PY" ] || { echo "Python 3.12 missing. Run: brew install python@3.12"; exit 1; }

mkdir -p data/bak
BAK=data/bak/AdventureWorks2014.bak
if [ ! -s "$BAK" ] || [ "$(wc -c < "$BAK")" -lt 20000000 ]; then
  curl -fL --retry 3 -o "$BAK" "https://github.com/Microsoft/sql-server-samples/releases/download/adventureworks/AdventureWorks2014.bak"
fi
echo "backup size: $(du -h "$BAK" | cut -f1)"
[ "$(wc -c < "$BAK")" -gt 20000000 ] || { echo "Backup too small; download failed."; exit 1; }

export AW_SA_PASSWORD="Aw-$(openssl rand -hex 8)-9!"   # throwaway, lives only in this run
docker rm -f aw_sql >/dev/null 2>&1 || true
docker run --platform linux/amd64 -e ACCEPT_EULA=Y -e MSSQL_SA_PASSWORD="$AW_SA_PASSWORD" \
  -p 1433:1433 --name aw_sql -d mcr.microsoft.com/mssql/server:2022-latest >/dev/null

echo "waiting for SQL Server (up to 10 min)..."
for i in $(seq 1 300); do
  if docker logs aw_sql 2>&1 | grep -q "ready for client connections"; then break; fi
  sleep 2
  if [ "$i" = 300 ]; then echo "SQL Server did not start. Last log lines:"; docker logs aw_sql 2>&1 | tail -15; exit 1; fi
done

docker exec aw_sql mkdir -p /var/opt/mssql/backup
docker cp "$BAK" aw_sql:/var/opt/mssql/backup/AdventureWorks2014.bak

[ -d venv312 ] || "$PY" -m venv venv312
venv312/bin/pip install --quiet pymssql pandas pyarrow
venv312/bin/python scripts/export_adventureworks_from_bak.py
status=$?

docker rm -f aw_sql >/dev/null 2>&1 || true
echo "done (exit $status). Report: data/adventureworks_bak/export_report.md"
