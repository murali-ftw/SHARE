# AdventureWorks2014 via the Microsoft .bak (fallback)

Use only if the CTU server cannot be reached. Needs Docker Desktop with "Use Rosetta for x86/amd64
emulation" turned on (Apple Silicon). Run in Terminal from the SHARE2 folder, with a Python 3.12 venv.

    mkdir -p data/bak && curl -L -o data/bak/AdventureWorks2014.bak \
      https://github.com/Microsoft/sql-server-samples/releases/download/adventureworks/AdventureWorks2014.bak
    export AW_SA_PASSWORD='choose-your-own-throwaway-password-1!'
    docker run --platform linux/amd64 -e ACCEPT_EULA=Y -e MSSQL_SA_PASSWORD="$AW_SA_PASSWORD" \
      -p 1433:1433 --name aw_sql -d mcr.microsoft.com/mssql/server:2022-latest
    sleep 30
    docker exec aw_sql mkdir -p /var/opt/mssql/backup
    docker cp data/bak/AdventureWorks2014.bak aw_sql:/var/opt/mssql/backup/
    pip install pymssql pandas pyarrow
    python scripts/export_adventureworks_from_bak.py
    docker rm -f aw_sql
