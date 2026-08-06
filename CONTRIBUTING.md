# Contributing

Thanks for taking a look. This is a portfolio project, so the bar for merging is
"does it keep the claims honest" more than "does it add features."

## Ground rules

**Every performance number in this repo is measured, not estimated.** If you
change something that affects latency, memory, or image size, re-run the
benchmark and update the figure:

```bash
cd backend
python scripts/benchmark.py --image tests/fixtures/golden/bus.jpg --iterations 100
```

An earlier version of `app/ml/registry.py` shipped *guessed* speed multipliers
(2.5×, 6×). The real costs were 3.3× and 10×. Guessing is worse than saying
nothing, because a wrong number looks exactly like a right one.

**If you change either detection pipeline, regenerate the parity fixtures.**
The Python and TypeScript implementations are verified against each other on the
same tensor. That test is the only thing stopping the two from silently drifting.

```bash
cd backend
python scripts/generate_parity_fixtures.py
cd ../frontend && npx vitest run tests/parity.test.ts
```

## Before opening a PR

```bash
# Backend
cd backend
ruff check . && ruff format --check . && mypy app
pytest tests -q                      # ~27 tests need `docker compose up -d`

# Frontend
cd frontend
npx tsc --noEmit && npx eslint .
npx vitest run
npx playwright test                  # needs the stack running
```

CI runs all of this. It will not merge red.

## Things that will get a PR sent back

- **A number without a measurement behind it.** See above.
- **Removing a test to make a change pass.** If the test was wrong, say why in
  the PR description and fix the test deliberately.
- **Silencing a linter without explanation.** `# noqa` and `# type: ignore` need
  a comment saying what is being suppressed and why it is safe.
- **Catching an exception without handling it.** Bare `except:` and empty
  `catch {}` hide the failures you most need to see.
- **Adding a metric label with unbounded cardinality.** Anything derived from a
  UUID, a filename, or user input will eventually take Prometheus down. There is
  a test asserting no UUID ever reaches a label; do not weaken it.

## Architecture decisions

Significant decisions live in [`docs/adr/`](docs/adr/) with the reasoning and the
tradeoff written out. If you are changing something one of them covers, update
the ADR in the same PR — a stale ADR is worse than no ADR, because people trust
it.

## Licensing

This project is **AGPL-3.0**, inherited from the Ultralytics YOLOv8 weights.
Contributions are accepted under the same licence. If you need a permissive
licence, see the note in the README about swapping the model behind the
`Detector` protocol.
