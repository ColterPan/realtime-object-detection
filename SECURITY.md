# Security

## Reporting a vulnerability

Open a [private security advisory](../../security/advisories/new) rather than a
public issue. I'll respond as soon as I reasonably can — this is a personal
project, not a staffed product, so please set expectations accordingly.

## Intended deployment posture

Read this before putting it on the public internet. **As shipped, this stack is
configured for local development**, and several defaults are deliberately
convenient rather than safe:

| Default | Why it is fine locally | What it needs in production |
|---|---|---|
| `POSTGRES_PASSWORD=detection` | Nothing is exposed beyond localhost | A real secret. `validate_runtime()` **refuses to start** with a well-known password when `APP_ENV=production` |
| `JWT_SECRET_KEY` placeholder | Auth is not implemented yet (Phase 4) | Likewise rejected at startup in production |
| No authentication on any endpoint | Single user, local machine | Put it behind auth or a private network |
| Postgres and Redis ports published to the host | Convenient for `psql` / `redis-cli` | Remove the `ports:` mappings; the services reach each other on the Compose network |
| Grafana `admin` / `admin` | Local dashboards only | Set `GRAFANA_PASSWORD` |

The production guards are real, not advisory — see
`Settings.validate_runtime()` in `backend/app/core/config.py`. Setting
`APP_ENV=production` with a placeholder secret raises at startup rather than
booting insecurely.

## What is already defended

These are implemented and tested, not aspirational:

- **Upload content is verified by magic bytes**, not by the file extension or
  the `Content-Type` header — both are attacker-controlled. A `.exe` renamed to
  `.jpg` is rejected. (`app/utils/validators.py`)
- **Decompression bombs are rejected from the header alone.** A 4 KB PNG
  declaring 60000×60000 pixels would expand to ~10 GB; dimensions are read
  before any pixels are decoded, so nothing is allocated.
- **Stored filenames are generated, never derived from user input.** Path
  traversal, NUL bytes, and Windows reserved names are unreachable by
  construction rather than filtered by a blocklist.
- **Model names are allowlisted**, because the name reaches a filesystem path.
- **Request size is capped while streaming**, not after buffering.
- **Inference is admission-controlled.** A flood is shed with `503` +
  `Retry-After` instead of exhausting memory. See
  [ADR-0002](docs/adr/0002-bounded-concurrency.md).
- **Error responses never leak internals.** Exception context is logged
  server-side; clients get a stable error code and a request ID.
- **Metrics labels have bounded cardinality.** A test asserts no UUID ever
  reaches a Prometheus label.

## Known limitations

Stated plainly rather than left for you to discover:

- **No authentication or authorisation.** Anyone who can reach the API can use
  it and can read or delete any detection.
- **The rate limiter trusts `X-Forwarded-For`.** That is only sound because
  nginx sits in front and overwrites it. Exposing the API container directly
  makes the limiter trivially bypassable.
- **Uploaded files are written to a shared volume** and deleted after
  processing. They are not encrypted at rest.
- **No malware scanning.** The validators defend the *decoder*; they do not
  claim a stored file is safe for some other system to open.
