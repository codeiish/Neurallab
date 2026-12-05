# NeuralLab Roadmap

## Phase 1: Design System, Navigation, Landing & Labs Dashboard
- [x] Design tokens (deep navy/near-black, electric blue & cyan accents, grid texture, Space Grotesk / Inter / JetBrains Mono)
- [x] Root shell with navigation, live/demo backend status badge, and font links
- [x] Module registry (`src/modules/registry.ts`) with CNN active + 7 coming-soon modules
- [x] Landing page (`/`) with animated neural-network canvas, featured CNN interactive preview, How It Works, learning paths & categories
- [x] Labs dashboard (`/labs`) with CNN active card and 7 coming-soon cards
- [x] Initial stub route for `/labs/cnn` so routing resolves cleanly
- [x] Phase 1 verification & tests

> Current scope: Phases 1–5 frontend & reference backend complete; real trained inference awaits vetted supplemental Rocket data and a deployed PyTorch service URL.

## Phase 2: CNN Math Engine, Image Pipeline, Lab Shell & Steps 1–2
- [x] Pure typed CNN engine: cross-correlation, true convolution, valid/same padding, stride, output shapes, ReLU, configurable max pooling, flatten, statistics and numerical safety
- [x] Sobel X/Y, edge, sharpen, blur presets and custom kernel editor
- [x] Local PNG/JPEG/WebP upload, white alpha composite, luminance grayscale, aspect-preserving maximum 64-pixel matrix, replace and reset
- [x] Interactive lab with input/output/ReLU/pooling canvas maps, zoom/scroll, shapes/statistics and exact selected-cell products
- [x] Numerical and image pipeline tests, existing test regression, automatic type/build checks and desktop/mobile browser verification

## Phase 3: Feature Maps, ReLU, Max Pooling & Fully Connected Layer
- [x] Step 3 (Feature Maps: multiple real filters executed independently, heatmaps, click-any-cell calculation modal/panel)
- [x] Step 4 (ReLU: max(0,x) curve, side-by-side input/output matrices with highlighted zeroed negatives)
- [x] Step 5 (Max Pooling: 2x2 stride 2, sliding window highlight, max selection, input/output dimensions incl. odd floor rule)
- [x] Step 6 (Fully Connected Layer: interactive SVG network, animated forward propagation, permanent "Illustrative weights" badge & comparison explainer)
- [x] Phase 3 verification & tests

## Phase 4: External FastAPI/PyTorch Integration, Contract v1 & Reference Backend
- [x] Contract v1 preprocessing pipeline (256 shortest-side bilinear resize, 224x224 center crop, alpha-on-white RGB PNG base64)
- [x] Typed API client (`GET /api/health`, `GET /api/models`, `POST /api/cnn/predict`) + strict Zod validation
- [x] Global live/demo status hook (`useBackendStatus`)
- [x] Step 7 (Classification: Rocket/Airplane/Car live predictions with server vs round-trip timing, demo-mode fallback with zero invented scores, invalid-response handling)
- [x] API & Classification UI Vitest tests (offline, timeout, 503, malformed JSON, bad sum, argmax mismatch, contract mismatch, non-finite timing)
- [x] Python FastAPI + PyTorch reference backend (`backend/`) with Open Images V7 dataset prep & Rocket threshold script, reproducible `train.py`, `app/main.py`, `pytest` suite & README
- [x] Reference verification: 47 frontend tests and 37 Python tests passed; build OK; official dataset CSVs audited and documented
- [ ] Real trained inference verification (blocked: only 102 eligible Open Images Rocket training candidates vs required 400; needs vetted supplemental data, trained artifacts and deployed service URL)

## Phase 5: Responsive Optimization, Animation Polish & Browser Verification
- [x] Responsive layout pass (desktop 1280px, tablet 768px header & inspector, mobile 390px step rail, footer & SVG network, single `<main>` landmark)
- [x] Motion polish (`MotionConfig reducedMotion="user"`, step transitions, reduced-motion guard in live preview)
- [x] Playwright browser verification across `/`, `/labs`, `/labs/cnn` (all 7 steps, zero overflow, zero console/page errors)
- [x] Final frontend test run (47/47 Vitest passed) and `build-errors.log` OK check