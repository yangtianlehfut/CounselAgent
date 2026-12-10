"""用法：
    python build_law_names_db.py
    python build_law_names_db.py -i law_names.csv -o law_names_level.db

读取 law_names.csv（列：law_name, level），生成 SQLite 库 law_names_level.db。
level：0-3，数字越小代表法律越常用。
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CSV = BASE_DIR / "law_names.csv"
DEFAULT_DB = BASE_DIR / "law_names_level.db"

CREATE_TABLE_SQL = """
CREATE TABLE law_name_level (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    law_name TEXT    NOT NULL UNIQUE,
    level    INTEGER NOT NULL CHECK (level BETWEEN 0 AND 3)
)
"""


def load_rows(csv_path: Path) -> list[tuple[str, int]]:
    """读取并校验 CSV，返回 [(law_name, level), ...]。"""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV 不存在：{csv_path}")

    rows: list[tuple[str, int]] = []
    seen: set[str] = set()
    errors: list[str] = []

    # utf-8-sig 兼容 Excel 导出的 BOM 头
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        missing = {"law_name", "level"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV 缺少列：{', '.join(sorted(missing))}")

        for line_no, record in enumerate(reader, start=2):
            name = (record.get("law_name") or "").strip()
            raw_level = (record.get("level") or "").strip()

            if not name:
                errors.append(f"第 {line_no} 行：law_name 为空")
                continue
            if raw_level == "":
                errors.append(f"第 {line_no} 行：{name} 的 level 为空")
                continue
            try:
                level = int(float(raw_level))
            except ValueError:
                errors.append(f"第 {line_no} 行：{name} 的 level 非数字（{raw_level}）")
                continue
            if not 0 <= level <= 3:
                errors.append(f"第 {line_no} 行：{name} 的 level 超出 0-3（{level}）")
                continue
            if name in seen:
                errors.append(f"第 {line_no} 行：{name} 重复")
                continue

            seen.add(name)
            rows.append((name, level))

    if errors:
        raise ValueError("CSV 校验失败：\n" + "\n".join(errors))
    if not rows:
        raise ValueError("CSV 没有有效数据")
    return rows


def build_db(rows: list[tuple[str, int]], db_path: Path) -> None:
    """（重）建库并写入数据。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()  # 每次全量重建，避免残留旧数据

    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute(CREATE_TABLE_SQL)
            conn.executemany(
                "INSERT INTO law_name_level (law_name, level) VALUES (?, ?)",
                rows,
            )
            conn.execute("CREATE INDEX idx_level ON law_name_level (level)")
    finally:
        conn.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="由 law_names.csv 生成 law_names_level.db")
    parser.add_argument("-i", "--csv", type=Path, default=DEFAULT_CSV, help="输入 CSV 路径")
    parser.add_argument("-o", "--db", type=Path, default=DEFAULT_DB, help="输出 DB 路径")
    args = parser.parse_args()

    try:
        rows = load_rows(args.csv)
        build_db(rows, args.db)
    except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
        print(f"[失败] {exc}", file=sys.stderr)
        return 1

    dist = {level: sum(1 for _, item_level in rows if item_level == level) for level in range(4)}
    print(f"[完成] 共写入 {len(rows)} 条 -> {args.db}")
    print("层级分布：" + "，".join(f"level {k}: {v} 部" for k, v in dist.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())