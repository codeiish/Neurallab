# Dataset verification — 2026-12-02 (UTC)

## Official identifiers

Verified directly against the official [V7 boxable class CSV](https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv):

| UI / output class | Official label | Exact identifier |
|---|---|---|
| airplane | Fixed-wing aircraft | `/m/0cmf2` |
| car | Car | `/m/0k4j` |
| rocket | Rocket | `/m/09rvcxw` |

The airplane identifier was correct in the plan, but its official label is
**Fixed-wing aircraft**, not the literal string Airplane. The verifier explicitly
checks this mapping. Missile `/m/04ylt` is a separate class and is never substituted.

## Official CSV scan

The [V7 download page](https://storage.googleapis.com/openimages/web/download_v7.html)
links to these bounding-box files (V7 reuses earlier box annotations):

- Train: https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv
- Validation: https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv
- Test: https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv

All three complete CSV streams were scanned, retaining rows for the three exact
IDs. Counts below are **unique images**, not box counts or search results.
Eligible means human `xclick`, Confidence 1, no group/depiction/truncation,
finite normalized coordinates and box area ≥10%; images containing more than one
target class are excluded. These are upper bounds before media availability,
individual rights review and perceptual deduplication.

| Split | Aircraft raw / eligible | Car raw / eligible | Rocket raw / eligible |
|---|---:|---:|---:|
| Train | 12,003 / 4,541 | 89,465 / 20,614 | **638 / 102** |
| Validation | 758 / 525 | 5,095 / 3,524 | 15 / 3 |
| Test | 2,456 / 1,712 | 15,288 / 10,664 | 55 / 17 |

Raw boxes respectively: train 21,285 / 248,075 / 918; validation 1,032 / 9,924 / 16;
test 3,306 / 30,153 / 91. The previous third-party 638 estimate is now officially
confirmed, but it is **not** the usable training count.

SHA-256 of retained target-row streams (original order, no header):

```text
train       27290b676a013322bda91bf82cf7e136d4baf0ddc38d917523690b02a1e640df
validation  d0d1595b67cc30e537b73a902d941a3a95d51628eb8fd94d9d952696799036f6
test        5c6d6986c88b52b0b899258b55add35aa6e2f11de55e5b02565a0761d46642da
```

Reproduce using `python -m scripts.audit_openimages` against the complete official
CSVs. Its `--filtered-no-header` option also accepts those retained streams.

## Filtering / split strategy

Retain the largest eligible box per image, adding a 10% box-width/height margin
on each side, clipped to image bounds. Save RGB PNG. Preserve official splits;
process test then validation then train so holdouts win duplicate ties. Deduplicate
ImageIDs and perceptual hashes across **all** classes/splits (default pHash Hamming
distance ≤6). Cap each class in each split at 2,000. Keep author/source/license and
crop modifications in `ATTRIBUTION.csv`; hash source CSVs and resulting dataset.
Require ≥400 distinct Rocket training crops and at least one row of every class
in each holdout. That minimum holdout gate is a technical sanity check, **not** a
statistically adequate evaluation set; increase holdouts before claiming quality.

**Conclusion: Open Images alone is insufficient for the approved filters.**
Aircraft and Car have ample annotation candidates; Rocket has at most 102 train
candidates, and its holdouts are also too small. The preparation script must stop.
No weights have been trained and no dataset is claimed to be fully license-vetted.

## Licensing

The official [facts and figures / licenses](https://storage.googleapis.com/openimages/web/factsfigures_v7.html#licenses)
state annotations are **CC BY 4.0** (Google LLC) and images are listed as **CC BY
2.0**, without warranties about each image's license. Verify each original source,
retain author, source URL and license URL, record modifications, and attribute the
annotations separately. Do not assume the annotation license licenses the photos.

## Explicit alternative: NASA Image and Video Library

A suitable **candidate source collection** for real space-launch rockets is the
[NASA Image and Video Library](https://images.nasa.gov/) and its documented
[search API](https://images-api.nasa.gov/search?q=rocket&media_type=image&page_size=100).
The live query returned **47,121 hits** on this audit date; these are broad search
hits, **not** 47,121 labeled or usable Rocket images. Examples include
`KSC-20230526-PH-RKL01_0003` (TROPICS Rocket Launch) and
`KSC-20230518-PH-RKL01_0001` (TROPICS Rocket Photos). This is not a drop-in
three-class benchmark or evidence that the 400-image requirement has been met.

Before adopting it:

1. Review originals and manually label visible real launch vehicles, excluding
   engines alone, missiles, toy models, diagrams, close-up smoke-only shots and
   unrelated search hits. Record bounding boxes and reviewer decisions.
2. Verify each asset's credit and rights against [NASA media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/).
   NASA-produced material is generally not copyright-protected in the US, but
   third-party credited images are not automatically reusable; exclude them or
   obtain permission. Acknowledge NASA; do not imply endorsement or misuse insignia.
3. Deduplicate against Open Images and within NASA using source identifiers,
   original hashes and pHash; group burst frames by launch event/vehicle/source
   sequence. Split by event **before** crop generation to prevent leakage.
4. Build a reviewed mixed-source manifest with ≥400 usable training rockets plus
   meaningful validation/test samples, preserving aircraft/car order. Avoid a
   model that merely recognizes NASA watermarks or launch smoke; include varied
   vehicles, settings, non-launch rockets and source-domain holdout evaluation.
5. Add an explicit reviewed importer and extend dataset validation for this
   provenance. Do not bypass the current Open Images-only check or count
   augmented copies as new distinct training images.

Fallback curation and real model training remain pending. This limitation is
intentional and visible; no category has been silently changed.