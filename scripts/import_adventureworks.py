"""Download the FULL CTU AdventureWorks2014 database (71 tables) into data/adventureworks/.

Run from the SHARE2 folder on a machine that can reach relational.fel.cvut.cz:3306:
    python scripts/import_adventureworks.py

The ctu-relational package carries the repository's public read-only guest login itself,
so no credential is typed or stored here. Output (all inside SHARE2):
    data/adventureworks/tables/<Table>.parquet   one file per table, original columns
    data/adventureworks/schema.json              per table: rows, columns, pkey, fkeys, time column
    data/adventureworks/import_report.md         counts to compare with the CTU page
Nothing is modified outside data/.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "adventureworks"
TABLES = OUT / "tables"
EXPECT_TABLES, EXPECT_ROWS = 71, 754_248  # from the CTU repository page


def main() -> int:
    from ctu_relational.datasets import ctu_datasets

    TABLES.mkdir(parents=True, exist_ok=True)
    ds = ctu_datasets.AdventureWorks(cache_dir=str(ROOT / "data" / "_cache"))
    db = ds.get_db(upto_test_timestamp=False)  # all rows, no time cut

    schema, total_rows, total_cols, n_fk = {}, 0, 0, 0
    for name, tbl in sorted(db.table_dict.items()):
        df = tbl.df
        df.to_parquet(TABLES / f"{name}.parquet", index=False)
        fk = {str(k): str(v) for k, v in (tbl.fkey_col_to_pkey_table or {}).items()}
        schema[name] = {
            "rows": int(len(df)),
            "columns": [str(c) for c in df.columns],
            "pkey_col": None if tbl.pkey_col is None else str(tbl.pkey_col),
            "fkey_col_to_pkey_table": fk,
            "time_col": None if tbl.time_col is None else str(tbl.time_col),
        }
        total_rows += len(df)
        total_cols += len(df.columns)
        n_fk += len(fk)

    (OUT / "schema.json").write_text(json.dumps(schema, indent=2))
    ok_t = len(schema) == EXPECT_TABLES
    ok_r = abs(total_rows - EXPECT_ROWS) <= 0.01 * EXPECT_ROWS
    lines = [
        "# AdventureWorks2014 import report",
        "",
        f"- tables: {len(schema)} (CTU page: {EXPECT_TABLES}) {'OK' if ok_t else 'MISMATCH'}",
        f"- rows: {total_rows:,} (CTU page: {EXPECT_ROWS:,}) {'OK' if ok_r else 'MISMATCH'}",
        f"- columns: {total_cols} (CTU page: 486)",
        f"- foreign keys found by the package: {n_fk}",
        "- target on the CTU page: SalesOrderHeader.TotalDue (regression), id CustomerID, time OrderDate",
        "",
        "| table | rows | columns | fkeys | time col |",
        "|---|---|---|---|---|",
    ]
    for n, s in schema.items():
        lines.append(f"| {n} | {s['rows']:,} | {len(s['columns'])} | {len(s['fkey_col_to_pkey_table'])} | {s['time_col'] or ''} |")
    (OUT / "import_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))
    return 0 if (ok_t and ok_r) else 2


if __name__ == "__main__":
    sys.exit(main())
