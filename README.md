# NFL-API

The data and model service behind everything NFL on nickknows.net: a FastAPI app
over PostgreSQL, with a React dashboard. Live at https://nfl-api.nickknows.net
(dashboard at `/dashboard/`, every endpoint at `/docs`).

- **Data:** nflverse schedules, rosters, stats, depth charts, snaps and
  play-by-play since 1999, loaded nightly.
- **Projections:** weekly FanDuel points from the
  [nfl-data-py](https://github.com/Gin-G/nfl-data-py) model, scored against
  what happened every day.
- **Analysis:** player, coach and team grades, trench and coverage matchups,
  opportunity trends, points allowed by position.
- **DFS:** a FanDuel lineup optimizer, targets and consistency.

Reading is open to anyone; writing needs an `X-API-Token` header.

`app/` is the API and its jobs (`app/scripts/`), `frontend/` the dashboard,
`helm/` what gets deployed. Pushing to `main` tests, builds and deploys.
[AGENTS.md](AGENTS.md) has how to run the tests, and the traps.
