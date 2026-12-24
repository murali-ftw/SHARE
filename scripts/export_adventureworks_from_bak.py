"""Fallback import: restore Microsoft's AdventureWorks2014.bak in a local SQL Server container,
then export every base table plus the exact foreign keys to parquet under data/adventureworks_bak/.

Use this only if the CTU MySQL server (relational.fel.cvut.cz:3306) cannot be reached.
The SA password comes from the environment (AW_SA_PASSWORD); nothing is hard-coded here.
Steps are in scripts/README_bak_route.md. Nothing outside data/ is written.
"""
import os
import pathlib
import sys

import pandas as pd
import pymssql

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "adventureworks_bak"
BAK = "/var/opt/mssql/backup/AdventureWorks2014.bak"
DB = "AdventureWorks2014"
EXPECT_TABLES, EXPECT_ROWS = 71, 754_248  # CTU page, for comparison only
SKIP_TYPES = ("geography", "geometry", "hierarchyid", "xml")  # not serialisable to parquet here


def connect(database: str, autocommit: bool = False):
    return pymssql.connect(server="127.0.0.1", user="sa", password=os.environ["AW_SA_PASSWORD"],
                           database=database, autocommit=autocommit)


def restore() -> None:
    conn = connect("master", autocommit=True)
    cur = conn.cursor()
    cur.execute(f"RESTORE FILELISTONLY FROM DISK = '{BAK}'")
    rows = cur.fetchall()  # LogicalName, PhysicalName, Type, ...
    data = next(r[0] for r in rows if r[2] == "D")
    log = next(r[0] for r in rows if r[2] == "L")
    cur.execute(
        f"RESTORE DATABASE [{DB}] FROM DISK = '{BAK}' "
        f"WITH MOVE '{data}' TO '/var/opt/mssql/data/{DB}.mdf', "
        f"MOVE '{log}' TO '/var/opt/mssql/data/{DB}_log.ldf', REPLACE"
    )
    while cur.nextset():
        pass
    conn.close()
    print(f"restored {DB}")


def export() -> int:
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    conn = connect(DB)
    fk = pd.read_sql(
        """SELECT fk.name AS fk_name,
                  OBJECT_SCHEMA_NAME(fk.parent_object_id) + '.' + OBJECT_NAME(fk.parent_object_id) AS child_table,
                  COL_NAME(fkc.parent_object_id, fkc.parent_column_id) AS child_column,
                  OBJECT_SCHEMA_NAME(fk.referenced_object_id) + '.' + OBJECT_NAME(fk.referenced_object_id) AS parent_table,
                  COL_NAME(fkc.referenced_object_id, fkc.referenced_column_id) AS parent_column
           FROM sys.foreign_keys fk JOIN sys.foreign_key_columns fkc ON fk.object_id = fkc.constraint_object_id
           ORDER BY child_table, fk_name""", conn)
    fk.to_parquet(OUT / "_foreign_keys.parquet", index=False)

    tabs = pd.read_sql("SELECT TABLE_SCHEMA, TABLE_NAME FROM INFORMATION_SCHEMA.TABLES "
                       "WHERE TABLE_TYPE = 'BASE TABLE' ORDER BY 1, 2", conn)
    total_rows, total_cols, lines = 0, 0, []
    for _, t in tabs.iterrows():
        s, n = t["TABLE_SCHEMA"], t["TABLE_NAME"]
        cols = pd.read_sql(
            "SELECT COLUMN_NAME, DATA_TYPE FROM INFORMATION_SCHEMA.COLUMNS "
            f"WHERE TABLE_SCHEMA = '{s}' AND TABLE_NAME = '{n}' ORDER BY ORDINAL_POSITION", conn)
        keep = [f"[{c.COLUMN_NAME}]" for c in cols.itertuples() if c.DATA_TYPE not in SKIP_TYPES]
        skipped = [c.COLUMN_NAME for c in cols.itertuples() if c.DATA_TYPE in SKIP_TYPES]
        df = pd.read_sql(f"SELECT {', '.join(keep)} FROM [{s}].[{n}]", conn)
        df.to_parquet(OUT / "tables" / f"{s}.{n}.parquet", index=False)
        total_rows += len(df)
        total_cols += len(df.columns)
        lines.append(f"| {s}.{n} | {len(df):,} | {len(df.columns)} | {', '.join(skipped)} |")
    ok_t = len(tabs) == EXPECT_TABLES
    ok_r = abs(total_rows - EXPECT_ROWS) <= 0.01 * EXPECT_ROWS
    head = [
        "# AdventureWorks2014 (.bak route) export report", "",
        f"- tables: {len(tabs)} (CTU page: {EXPECT_TABLES}) {'OK' if ok_t else 'MISMATCH'}",
        f"- rows: {total_rows:,} (CTU page: {EXPECT_ROWS:,}) {'OK' if ok_r else 'MISMATCH'}",
        f"- columns exported: {total_cols} (CTU page: 486; skipped types are listed per table)",
        f"- foreign key column mappings: {len(fk)}", "",
        "| table | rows | columns | skipped columns |", "|---|---|---|---|",
    ]
    (OUT / "export_report.md").write_text("\n".join(head + lines) + "\n")
    print("\n".join(head))
    conn.close()
    return 0 if (ok_t and ok_r) else 2


if __name__ == "__main__":
    if "AW_SA_PASSWORD" not in os.environ:
        sys.exit("set AW_SA_PASSWORD to the SA password you gave the container")
    restore()
    sys.exit(export())
