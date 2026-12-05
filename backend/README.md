# NeuralLab external model service

Standalone Python 3.11–3.13 FastAPI / PyTorch reference. It does **not** run in
the TanStack web app. No dataset or trained weights are bundled, and the service
cannot produce a classification until a valid trained artifact is supplied.

## Install and test

From `backend/` on Linux x86_64:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-dev.txt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

The pinned CPU wheels are for Linux x86_64. On macOS or other architectures,
install matching PyTorch 2.6.0 / torchvision 0.21.0 wheels using the official
PyTorch instructions instead of the `+cpu` entries. Keep the remaining pins.

## Dataset: verified blocker, not a ready training set

See [DATASET.md](DATASET.md) for official source URLs, exact class identifiers,
measured counts, filtering, licensing and the explicit NASA fallback strategy.
The previous estimate of **638 Rocket training images is confirmed**, but only
**102** pass the defined annotation filters, even before license/download checks
and perceptual deduplication. The required **400** usable Rocket training crops
therefore cannot come from the specified Open Images subset alone.

The Open Images preparation script deliberately stops rather than substituting
Missile, lowering the threshold, or relabeling unrelated objects. NASA is a
candidate supplemental collection, not an already vetted three-class dataset.
Manual labeling, rights review and split-by-launch-event are prerequisites; the
current preparation/training scripts accept **Open Images only** and intentionally
do not quietly ingest NASA data. A reviewed mixed-source manifest/importer is
required before training on the fallback.

## Preparation and reproducible training

Obtain official box CSVs and `oidv7-class-descriptions-boxable.csv` from DATASET.md.
Download licensed originals to `raw/{train,validation,test}/{ImageID}.jpg`; retain
an attribution CSV with `ImageID,OriginalURL,Author,License`. Confirm each image's
rights at its original source before running the script (presence of a license
string alone is not rights verification).

```sh
python -m scripts.audit_openimages --classes raw/classes.csv \
  --train-boxes raw/train-boxes.csv --validation-boxes raw/validation-boxes.csv \
  --test-boxes raw/test-boxes.csv

python -m scripts.prepare_openimages --classes raw/classes.csv --source raw \
  --attribution raw/attribution.csv --output data/verified \
  --train-boxes raw/train-boxes.csv --validation-boxes raw/validation-boxes.csv \
  --test-boxes raw/test-boxes.csv --cap 2000 --phash-distance 6

# Run only after data passes all gates; the currently measured subset cannot.
python train.py --data data/verified --output artifacts/release-1 \
  --version release-1 --seed 2025 --epochs 10 --batch-size 32 --lr 0.0001
```

Fine-tune ImageNet-1K V1 **pretrained** ResNet-18, replacing its head with three
outputs in alphabetical order `airplane,car,rocket`. All layers train with
AdamW and cross entropy on CPU. Fixed Python/NumPy/Torch seeds, deterministic
algorithms, one CPU thread, zero loader workers, fixed preprocessing and pinned
dependencies make a repeat run reproducible on the same platform and data.
Training drops an incomplete final batch to avoid singleton BatchNorm; evaluation
retains every row. Select the earliest epoch with best validation accuracy; test
the selected state once on the untouched test split. No synthetic metrics are used.

Output is atomically published as `model.pt`, `model_meta.json` and
`training_config.json`. Metadata includes measured validation/test accuracy,
timestamp, seed, dataset digest and checkpoint digest. The service verifies the
complete metadata, SHA-256 and finite state tensors before strict state loading.
`weights=None` initializes only the architecture **after** artifact validation;
it is never used as a random-weight prediction fallback. Do not load artifacts
from untrusted parties. Metadata is provenance, not proof of model quality:
review per-class performance and source-domain bias before deployment.

## Run / deploy

```sh
MODEL_PATH=artifacts/release-1/model.pt \
CORS_ORIGINS=http://localhost:8080 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

`model_meta.json` must be adjacent to the checkpoint. One startup load per worker,
CPU eval/no-grad inference, and a lock serialize model calls. Missing/corrupt
artifacts leave a healthy HTTP process in degraded state; there are no startup
downloads, request-time retries or invented probabilities. Restart after replacing
artifacts. For production, use an external Python host with HTTPS, a private
artifact mount, exact `CORS_ORIGINS` for the deployed web app, request timeouts,
rate/concurrency limits, and logs. CORS is not authentication; this reference API
is public and contains no user/private data. Add access controls before private use.

Set the web app's `VITE_API_BASE_URL` to this service's base URL. That value is a
public address, not a secret. No model hosting or real training has been performed
by adding these reference files.

## Contract v1 (exact machine schemas)

FastAPI publishes `/openapi.json` and `/docs`, generated from `app/contracts.py`.
All request fields are required, unknown fields are rejected, strings are not
coerced, and numerical response fields reject NaN/Infinity.

### `GET /api/health`

No request body. HTTP 200:

```json
{"status":"degraded","model_loaded":false,"model_version":null,"contract_version":"1"}
```

`status` is `ok` with a loaded model, otherwise `degraded`; `model_version` is a
nonempty string only when loaded, otherwise null.

### `GET /api/models`

No request body. HTTP 200: `{"models":[]}` when unavailable. Otherwise one object:

```text
models: [{
  id: "cnn_classifier", architecture: "resnet18", version: nonempty string,
  classes: ["airplane","car","rocket"],
  input: {width:224,height:224,channels:3,format:"png",
          mean:[0.485,0.456,0.406],std:[0.229,0.224,0.225]},
  metrics: {val_accuracy:number[0,1],test_accuracy:number[0,1]},
  trained_at: ISO-8601 string with timezone
}]
```

### `POST /api/cnn/predict`

Content-Type `application/json`; exact request:

```text
{image: base64 PNG string WITHOUT data URL prefix,
 model: "cnn_classifier", contract_version: "1"}
```

`image` must decode to a single-frame **224×224 RGB** PNG, at most **5 MiB**.
Opaque browser-encoded RGBA PNG is accepted as RGB-equivalent; other alpha is
composited on white. Grayscale, JPEG, WebP, wrong dimensions, APNG and malformed
base64 are rejected. Input/request byte limits apply before decoding/JSON parsing.

The browser composites transparency on white, resizes the shortest side to 256,
rounds each resized dimension, and center crops 224 with floored crop offsets.
Training performs the same geometry once using Pillow bilinear. Browser canvas
`low` smoothing requests bilinear; rasterizer-dependent pixel differences remain,
so byte-identical resampling across browsers is **not** claimed. Train/API tensor
equivalence is tested for the same prepared PNG. API decoding **does not resize or
crop again**. It converts to float32 [0,1], applies `(x-mean)/std` per RGB channel
and produces NCHW `[1,3,224,224]`. PNG EXIF orientation is not applied server-side;
training sources should be stored in the intended visual orientation.

HTTP 200 (types, not a fabricated example prediction):

```text
{predicted_class: "airplane"|"car"|"rocket", confidence: number[0,1],
 probabilities: {airplane:number[0,1],car:number[0,1],rocket:number[0,1]},
 model:"cnn_classifier", model_version:nonempty string, contract_version:"1",
 timing:{preprocess_ms:finite nonnegative number,
         inference_ms:finite nonnegative number,total_ms:finite nonnegative number}}
```

Probabilities sum to 1 (server tolerance 1e-5); confidence equals the largest
probability; ties choose the first class in the fixed class ordering.
`preprocess_ms`: handler start through validation, decoding and normalization.
`inference_ms`: waiting for the model lock, forward pass and softmax.
`total_ms`: handler start through those stages, before response serialization.
It excludes HTTP/JSON parsing, network and browser preprocessing. The UI's browser
round-trip timer additionally includes image preparation, network and validation.

Errors contain **only** `{"error":{"code":CODE,"message":STRING}}`:

| Status | Code | Meaning |
|---|---|---|
| 400 | invalid_image | Invalid request JSON/schema or image |
| 413 | image_too_large | Request or decoded image exceeds limits |
| 404 | unknown_model | Model ID unsupported |
| 409 | contract_mismatch | Version unsupported |
| 503 | model_not_loaded | No valid trained model |
| 500 | internal | Safe public error; details logged |

`POST /api/cnn/analyze` is **not implemented in release 1**. Earlier steps use
the independent browser math engine and never invoke model inference.

## Verification limits

The suite tests real HTTP handlers in degraded mode, exact schemas, CORS/body
limits, artifact rejection, geometry, normalization, dataset filters and fixed
seeds. It does not train a model or substitute test/random weights for real
classification. A successful real image → trained prediction → UI flow remains
blocked by the vetted supplemental dataset, trained artifacts and deployed URL.