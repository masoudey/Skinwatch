from __future__ import annotations

import argparse
from pathlib import Path

import psycopg

from backend.api.app.settings import Settings


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_settings(root: Path) -> Settings:
    env_path = root / ".env"
    if env_path.exists():
        return Settings(_env_file=env_path, _env_file_encoding="utf-8")
    return Settings()


def _normalize_db_url(url: str) -> str:
    for suffix in ("+psycopg", "+psycopg2", "+asyncpg"):
        prefix = f"postgresql{suffix}://"
        if url.startswith(prefix):
            return url.replace(prefix, "postgresql://", 1)
    return url


def _load_statements(schema_path: Path) -> list[str]:
    raw = schema_path.read_text(encoding="utf-8")
    lines = [line for line in raw.splitlines() if not line.strip().startswith("--")]
    cleaned = "\n".join(lines)
    return [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]


def apply_schema(database_url: str, schema_path: Path) -> int:
    statements = _load_statements(schema_path)
    if not statements:
        raise ValueError(f"No SQL statements found in {schema_path}")
    with psycopg.connect(database_url, autocommit=True) as conn:
        with conn.cursor() as cur:
            for stmt in statements:
                cur.execute(stmt)
    return len(statements)


def main() -> None:
    root = _project_root()
    parser = argparse.ArgumentParser(description="Apply backend/db/init.sql using psycopg.")
    parser.add_argument("--schema", default=str(root / "backend" / "db" / "init.sql"))
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args()

    schema_path = Path(args.schema)
    if not schema_path.exists():
        raise FileNotFoundError(f"Schema file not found: {schema_path}")

    settings = _load_settings(root)
    db_url = args.database_url or settings.database_url
    db_url = _normalize_db_url(db_url)
    count = apply_schema(db_url, schema_path)
    print(f"Applied {count} statements from {schema_path}")


if __name__ == "__main__":
    main()
