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
