"""执行一个 .sql 文件，逐条打印结果。

用法（在项目根目录）：python -m src.run_sql sql/m1_metrics.sql
文件里每条查询以 "-- # 标题" 开头。
"""
import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.load_data import DB_PATH


def split_queries(text):
    """把文件按 "-- # 标题" 切成 [(标题, SQL)]，只有注释的段落跳过。"""
    queries = []
    for block in re.split(r"^-- # ", text, flags=re.MULTILINE)[1:]:
        title, _, sql = block.partition("\n")
        if re.sub(r"--.*", "", sql).strip():
            queries.append((title.strip(), sql))
    return queries


def connect():
    """以只读方式打开数据库，写错 SQL 也不会改坏数据。"""
    if not DB_PATH.exists():
        sys.exit("还没有数据库，先运行：python -m src.load_data")
    return closing(sqlite3.connect(f"{DB_PATH.resolve().as_uri()}?mode=ro", uri=True))


def main(path):
    queries = split_queries(Path(path).read_text(encoding="utf-8"))
    if not queries:
        sys.exit(f"{path} 里还没有可执行的 SQL")
    pd.set_option("display.unicode.east_asian_width", True, "display.width", 160, "display.max_columns", 30)
    with connect() as con:
        for title, sql in queries:
            print(f"\n{title}\n{pd.read_sql_query(sql, con).to_string(index=False)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("用法：python -m src.run_sql <sql 文件>")
    main(sys.argv[1])
