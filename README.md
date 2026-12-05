# NeuralLab

An interactive AI learning platform built with TanStack Start, React, TypeScript and Tailwind CSS. The CNN laboratory computes educational matrix operations locally; final Rocket / Airplane / Car classification is available only from an external, trained FastAPI + PyTorch service.

## Frontend development

```sh
bun install
bun run dev
bun run test
```

To enable live inference, copy `.env.example` to `.env.local` and set `VITE_API_BASE_URL` to the deployed reference backend's public base URL, without a trailing slash. Restart the development server after changing it.

```text
VITE_API_BASE_URL=http://localhost:8000
```

Without this setting, NeuralLab remains in **Demo Mode · Local Math**. It never generates substitute predictions or class scores. With a configured service, the header reports live, degraded, offline or invalid-contract status from `GET /api/health`.

## Model service

The deployable Python reference implementation is in [`backend/`](backend/). It includes:

- strict contract-v1 endpoints: `GET /api/health`, `GET /api/models`, `POST /api/cnn/predict`;
- fail-closed ResNet-18 loading with no random-weight fallback;
- reproducible training and Open Images V7 dataset-preparation scripts;
- preprocessing, schema and startup tests.

See [`backend/README.md`](backend/README.md) for dataset verification, licensing, training, deployment and environment variables. A trained checkpoint and its metadata are required for real predictions; neither is committed to this repository.

## Architecture

- `src/lib/cnn/` — deterministic local CNN mathematics and educational image processing.
- `src/lib/api/` — contract-v1 preprocessing, typed client and strict Zod response validation.
- `src/components/cnn/` — guided seven-step CNN laboratory.
- `src/modules/registry.ts` — single registry for current and future learning modules.
- `backend/` — external Python model-service reference; it does not run inside the web app.
