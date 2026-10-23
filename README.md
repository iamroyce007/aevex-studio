# AEVEX Studio

AI-assisted video transformation and CGI studio covering:

- cosmetic facial edits (skin, under-eye, acne/scars, skin marks, eyebrows, eyelashes, firmness, hair, eyes, neck);
- reference-guided de-aging from authorized historical footage;
- DSP voice rejuvenation;
- 3D accessories (glasses, hats).

> **Status: under active development.** Only features listed as *verified* in
> [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) have been demonstrated by tests.
> Everything else is either in progress or explicitly marked experimental/unavailable.

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design, media engine, processing graph, reference/voice engines, security |
| [docs/REPOSITORY_EVALUATION.md](docs/REPOSITORY_EVALUATION.md) | Evaluation of 10 open-source repos, licence/compatibility matrix, integration decisions |
| [docs/IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Phased plan with honest per-feature status |
| [docs/MODELS_AND_LICENSES.md](docs/MODELS_AND_LICENSES.md) | Every model/dependency, licence, acquisition steps |
| [docs/PRIVACY_AND_CONSENT.md](docs/PRIVACY_AND_CONSENT.md) | Consent workflow, encryption, retention, deletion, provenance |
| [docs/ACCEPTANCE_MATRIX.md](docs/ACCEPTANCE_MATRIX.md) | What is tested, how, what is not; evaluation metrics and thresholds |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Plan for specs 9–15: stability and skin realism fixes, cheek contouring, selective rendering, 3D face reconstruction, body editing, audit |

## Run

**Local development**
```bash
cp .env.example .env    # optional: AEVEX_GEMINI_API_KEY for generative references
cd backend && uv venv && uv pip install -e ".[dev]" && .venv/bin/aevex models download && .venv/bin/aevex serve --reload
cd frontend && npm install && npm run dev    # http://localhost:3000
```

**Day to day:** `./aevex.sh start` runs the API and the editor detached from the terminal or app that started
them, so renders and analyses keep going when that window closes. Use `./aevex.sh status` to see the servers
and running jobs, `./aevex.sh logs` to follow the API log, and `./aevex.sh stop` to stop them; stop refuses
while jobs are running unless you pass `--force`.

**Docker Compose** (API, Celery worker, Redis and the editor; one shared data volume)
```bash
cp .env.example .env
docker compose up --build                                                  # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build  # NVIDIA GPU for the worker
```

The Compose files have not been run on the development machine, which has no Docker.

**Tests**: `cd backend && .venv/bin/python -m pytest -q`. Clips in `testdata/media` and the downloaded models
enable the real-footage tests.

## Layout

```
backend/    FastAPI + Celery + media engine + CV/DSP pipelines (Python 3.11)
frontend/   Next.js editor
services/   isolated inference services (torch-based models, separate environments)
datasets/   local, git-ignored character datasets (manifest-based ingestion)
docs/
```

## Ethics and authorization

AEVEX is for authorized cosmetic and de-aging work on footage you have rights to.

- Reference-guided de-aging, character training and any voice conversion require an active
  consent record of the matching scope. This is enforced by the API and by the workers.
- Characters are runtime data. No real person is hard-coded anywhere in the system.
- Character-specific adapters are isolated and can be deleted. They never modify the base models.
