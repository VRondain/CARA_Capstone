# Monitoring Plan

A basic monitoring plan for the Hotel Booking Cancellation API, as required
by Step 8 (MLOps practices). This describes what *should* be monitored in a
production deployment; the API currently exposes the hooks needed to build
this (structured logging, `/health`, model version hash), but a full
metrics/alerting stack (e.g. Prometheus + Grafana) is out of scope for the
local deployment deliverable.

## What to monitor

### 1. Service health
- `/health` endpoint — poll every 30-60s. Alert if `model_loaded: false` or
  the endpoint stops responding.
- Container-level: Docker `HEALTHCHECK` is already configured in the
  `Dockerfile` and will mark the container unhealthy if `/health` fails.

### 2. Prediction/request metrics
- Request volume and latency per `/predict` call (log timestamp + response
  time; every request is already logged via Python's `logging` module).
- Error rate: proportion of requests returning 4xx (bad input) vs 5xx
  (inference failure).

### 3. Prediction drift
- Track the distribution of `cancellation_probability` over time (e.g.
  daily mean/median). A sustained shift from the validation-set baseline
  (~mean probability reflecting a 23,892/86,406 ≈ 27.6% historical
  cancellation rate) suggests the input population has changed.
- Track the proportion of predictions flipping between 0/1 over time.

### 4. Feature/data drift
- Since inputs are PCA components, monitor the distribution (mean, std) of
  each `PC_1`...`PC_33` value in incoming requests vs. the training-set
  distribution. A significant shift means the upstream feature pipeline (or
  the population of bookings) has changed in a way the model wasn't trained
  on.
- Practically: log incoming feature vectors (sampled, not every request, to
  control storage) and periodically batch-compare against
  `data/processed/train_reduced_pca.csv` statistics.

### 5. Model quality over time
- If ground-truth outcomes (actual cancellations) become available after
  the fact, periodically recompute Accuracy/Precision/Recall/F1/AUC on
  recent predictions and compare against the validation baseline in
  `models/training_metrics.json`:
  - Accuracy: 0.814, Precision: 0.713, Recall: 0.548, F1: 0.620, AUC: 0.850
  - A meaningful drop here is the strongest signal that retraining is
    needed.

## Alerting thresholds (suggested starting points)

| Signal | Warning | Action |
|---|---|---|
| `/health` failures | 3 consecutive failed checks | Restart container / page on-call |
| 5xx error rate | > 1% of requests over 15 min | Investigate logs, check model file integrity |
| Mean prediction probability | Shifts > 10 percentage points from 27.6% baseline over a week | Investigate input drift, consider retraining |
| Recall on labeled feedback | Drops > 5 points below 0.548 baseline | Schedule retraining |

## Versioning & rollback

See `DEPLOYMENT.md` → "Versioning & rollback plan" for the operational
procedure (model file swap, hash verification, Docker image tags).

## Future improvements (out of scope for this deliverable)

- Structured JSON logging shipped to a log aggregator (e.g. ELK, CloudWatch)
- Prometheus metrics endpoint (`/metrics`) + Grafana dashboard
- Automated drift detection (e.g. `evidently` library) with scheduled
  batch jobs comparing recent request distributions to training data
- A feedback loop capturing actual booking outcomes to compute live
  precision/recall
