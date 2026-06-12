"""RunSafe project CLI.

Operational entry points (`serve`, `train`, `seed`, `db`) plus developer
scaffolding (`scaffold route <name>`) that generates components conforming
to the project architecture.
"""

from __future__ import annotations

import random
from pathlib import Path

import typer

app = typer.Typer(
    name="runsafe", help="RunSafe — injury-risk prediction service.", no_args_is_help=True
)
db_app = typer.Typer(help="Database migration commands.")
scaffold_app = typer.Typer(help="Generate components conforming to the architecture.")
app.add_typer(db_app, name="db")
app.add_typer(scaffold_app, name="scaffold")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind address (use 0.0.0.0 in containers)"),
    port: int = typer.Option(8000),
    reload: bool = typer.Option(False, help="Auto-reload for development"),
    workers: int = typer.Option(1),
) -> None:
    """Run the API server."""
    import uvicorn

    uvicorn.run(
        "runsafe.api.app:create_app",
        factory=True,
        host=host,
        port=port,
        reload=reload,
        workers=workers,
    )


@app.command()
def train() -> None:
    """Train the foundational XGBoost model from labelled logs in the database."""
    import pandas as pd
    from sqlalchemy import select

    from runsafe.config import get_settings
    from runsafe.db.engine import get_engine
    from runsafe.db.models import DailyLog, User
    from runsafe.ml.features import TARGET_COLUMN
    from runsafe.ml.foundational import train_foundational_model

    stmt = (
        select(
            User.age,
            User.foot_morphology,
            User.medical_history,
            User.average_weekly_mileage,
            DailyLog.previous_week_km,
            DailyLog.trailing_week_km,
            DailyLog.mileage_spike_pct,
            DailyLog.average_rpe,
            DailyLog.max_pain_score,
            DailyLog.injury_risk_level.label(TARGET_COLUMN),
        )
        .join(User, DailyLog.user_id == User.id)
        .where(DailyLog.injury_risk_level.is_not(None))
    )
    df = pd.read_sql(stmt, get_engine())
    metrics = train_foundational_model(df, get_settings().model_dir)
    typer.echo(
        f"Trained. accuracy={metrics['test_accuracy']:.4f} f1={metrics['test_f1_macro']:.4f}"
    )


@app.command()
def seed(
    n_users: int = typer.Option(1000, help="Number of synthetic athletes"),
    create_schema: bool = typer.Option(
        True, help="Create tables first (use migrations in production)"
    ),
) -> None:
    """Generate the synthetic bootstrap dataset (replaces existing data)."""
    from runsafe.db.engine import get_engine, session_scope
    from runsafe.db.models import Base
    from runsafe.ml.synthetic import generate_synthetic_data

    if create_schema:
        Base.metadata.create_all(get_engine())
    with session_scope() as session:
        users, logs_count = generate_synthetic_data(session, n_users=n_users)
    typer.echo(f"Seeded {users} users / {logs_count} logs.")


@app.command()
def simulate(
    days: int = typer.Option(60),
    baseline_weekly_km: float = typer.Option(21.0),
    n1_interval: int = typer.Option(5),
) -> None:
    """Simulate an athlete's journey through ACWR backfill phase-out."""
    from runsafe.domain.acwr import CHRONIC_WINDOW_DAYS, compute_acwr

    typer.echo("=" * 60)
    typer.echo(f"RUNSAFE {days}-DAY SIMULATION  (baseline {baseline_weekly_km} km/week)")
    typer.echo("=" * 60)

    daily_loads: list[float] = []
    active_runs = 0
    for day in range(1, days + 1):
        distance = 0.0 if random.random() < 0.3 else random.uniform(2.0, 6.0)
        if distance > 0:
            active_runs += 1
        daily_loads.append(distance)

        result = compute_acwr(daily_loads, baseline_weekly_km)
        if result.backfill_active:
            context = f"Backfill: {result.baseline_blend_weight:.0%} baseline"
        else:
            context = "100% actual data"

        if day <= 7 or day % 7 == 0 or day == CHRONIC_WINDOW_DAYS:
            typer.echo(f"Day {day:02d} | {distance:4.1f} km | ACWR {result.acwr:4.2f} | {context}")
        if day == CHRONIC_WINDOW_DAYS:
            typer.echo(">>> Day 28: backfill phase-out complete.")
        if distance > 0 and active_runs % n1_interval == 0:
            typer.echo(f"  -> N=1 fine-tuning would trigger (run #{active_runs})")


@db_app.command("upgrade")
def db_upgrade(revision: str = typer.Argument("head")) -> None:
    """Apply database migrations."""
    from alembic import command
    from alembic.config import Config

    command.upgrade(Config("alembic.ini"), revision)
    typer.echo(f"Database upgraded to {revision}.")


@db_app.command("revision")
def db_revision(message: str = typer.Option(..., "--message", "-m")) -> None:
    """Autogenerate a migration from model changes."""
    from alembic import command
    from alembic.config import Config

    command.revision(Config("alembic.ini"), message=message, autogenerate=True)


_ROUTE_TEMPLATE = '''"""{title} routes."""

from __future__ import annotations

from fastapi import APIRouter

from runsafe.api.deps import DbDep

router = APIRouter(prefix="/{name}", tags=["{name}"])


@router.get("")
def list_{name}(db: DbDep) -> dict[str, str]:
    """TODO: implement."""
    return {{"status": "not implemented"}}
'''

_TEST_TEMPLATE = '''"""Tests for the {name} routes."""


def test_list_{name}(client):
    response = client.get("/api/v1/{name}")
    assert response.status_code == 200
'''


@scaffold_app.command("route")
def scaffold_route(name: str) -> None:
    """Generate a new API route module + test conforming to the architecture."""
    name = name.lower().replace("-", "_")
    route_path = Path("src/runsafe/api/routes") / f"{name}.py"
    test_path = Path("tests/api") / f"test_{name}.py"
    if route_path.exists():
        typer.echo(f"{route_path} already exists.", err=True)
        raise typer.Exit(1)
    route_path.write_text(_ROUTE_TEMPLATE.format(name=name, title=name.title()))
    test_path.write_text(_TEST_TEMPLATE.format(name=name))
    typer.echo(
        f"Created {route_path} and {test_path}.\n"
        f"Register the router in src/runsafe/api/app.py:\n"
        f"  app.include_router({name}.router, prefix=settings.api_v1_prefix)"
    )


if __name__ == "__main__":
    app()
