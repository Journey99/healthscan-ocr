from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    Integer,
    String,
    UniqueConstraint,
    create_engine,
    select,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


DB_PATH = Path(__file__).resolve().parent / "healthscan.db"


class Base(DeclarativeBase):
    pass


class LabResult(Base):
    __tablename__ = "lab_results"
    __table_args__ = (UniqueConstraint("exam_date", "item", name="uq_exam_date_item"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    exam_date: Mapped[datetime.date] = mapped_column(Date, nullable=False, index=True)

    category: Mapped[str] = mapped_column(String, nullable=False, index=True)
    item: Mapped[str] = mapped_column(String, nullable=False, index=True)
    item_ko: Mapped[str | None] = mapped_column(String, nullable=True)

    value: Mapped[float | None] = mapped_column(Float, nullable=True)
    value_display: Mapped[str] = mapped_column(String, nullable=False)
    unit: Mapped[str | None] = mapped_column(String, nullable=True)

    reference_min: Mapped[float | None] = mapped_column(Float, nullable=True)
    reference_max: Mapped[float | None] = mapped_column(Float, nullable=True)

    status: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    is_numeric: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


def _engine():
    return create_engine(f"sqlite:///{DB_PATH}", future=True)


def init_db() -> None:
    """Create SQLite DB file and tables if missing."""

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    engine = _engine()
    Base.metadata.create_all(engine)


def _coerce_float(x: Any) -> float | None:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip()
    if s == "" or s.lower() in {"none", "null", "nan"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def save_results(items: list[dict]) -> None:
    """Upsert OCR+LLM parsed items into `lab_results` table.

    Upsert key is (exam_date, item). Incoming row overwrites existing values.

    Args:
        items: List of dicts that match the parsing output schema.
    """

    init_db()
    engine = _engine()

    now = datetime.now(timezone.utc)
    rows: list[dict[str, Any]] = []
    for it in items:
        rows.append(
            {
                "exam_date": pd.to_datetime(it["exam_date"]).date(),
                "category": str(it.get("category") or "기타"),
                "item": str(it.get("item") or "").strip(),
                "item_ko": (str(it.get("item_ko")).strip() if it.get("item_ko") else None),
                "value": _coerce_float(it.get("value")),
                "value_display": str(it.get("value_display") or it.get("value") or "").strip(),
                "unit": (str(it.get("unit")).strip() if it.get("unit") else None),
                "reference_min": _coerce_float(it.get("reference_min")),
                "reference_max": _coerce_float(it.get("reference_max")),
                "status": (str(it.get("status")).strip() if it.get("status") else None),
                "is_numeric": bool(it.get("is_numeric", False)),
                "created_at": now,
            }
        )

    rows = [r for r in rows if r["item"] and r["value_display"] and r["exam_date"]]
    if not rows:
        return

    # Same batch / multiple images can repeat (exam_date, item); keep last row.
    dedup: dict[tuple[Any, Any], dict[str, Any]] = {}
    for r in rows:
        dedup[(r["exam_date"], r["item"])] = r
    rows = list(dedup.values())

    stmt = sqlite_insert(LabResult).values(rows)
    update_cols = {
        c.name: getattr(stmt.excluded, c.name)
        for c in LabResult.__table__.columns
        if c.name not in {"id"}
    }
    stmt = stmt.on_conflict_do_update(
        index_elements=["exam_date", "item"],
        set_=update_cols,
    )

    with Session(engine) as session:
        session.execute(stmt)
        session.commit()


def _to_df(rows: Iterable[LabResult]) -> pd.DataFrame:
    data = [
        {
            "id": r.id,
            "exam_date": r.exam_date,
            "category": r.category,
            "item": r.item,
            "item_ko": r.item_ko,
            "value": r.value,
            "value_display": r.value_display,
            "unit": r.unit,
            "reference_min": r.reference_min,
            "reference_max": r.reference_max,
            "status": r.status,
            "is_numeric": r.is_numeric,
            "created_at": r.created_at,
        }
        for r in rows
    ]
    df = pd.DataFrame(data)
    if not df.empty:
        df["exam_date"] = pd.to_datetime(df["exam_date"]).dt.date
    return df


def load_results() -> pd.DataFrame:
    """Load all results as a pandas DataFrame."""

    init_db()
    engine = _engine()
    with Session(engine) as session:
        rows = session.scalars(select(LabResult).order_by(LabResult.exam_date, LabResult.category, LabResult.item)).all()
    return _to_df(rows)


def load_by_item(item: str) -> pd.DataFrame:
    """Load results filtered by `item` (exact match) as a pandas DataFrame."""

    init_db()
    engine = _engine()
    with Session(engine) as session:
        rows = session.scalars(
            select(LabResult).where(LabResult.item == item).order_by(LabResult.exam_date)
        ).all()
    return _to_df(rows)


def get_all_items() -> list[str]:
    """Return distinct item list (sorted)."""

    df = load_results()
    if df.empty:
        return []
    return sorted(df["item"].dropna().astype(str).unique().tolist())


def get_categories() -> list[str]:
    """Return distinct category list (sorted)."""

    df = load_results()
    if df.empty:
        return []
    return sorted(df["category"].dropna().astype(str).unique().tolist())
