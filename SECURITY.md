# Security Policy

## What this repository contains

This is a single-GPU inference engineering portfolio: benchmark code, result
tables, a report, and two small model packages. It runs locally; it does not
operate a hosted service.

## Secrets

**No credentials are committed.** `.gitignore` blocks `.env*`, `*.key`, `*.pem`,
`*_api_key.txt`, `.secrets/`, `credentials.json` and `token.txt`.

If you fork this and add a serving endpoint, keep the API token outside the
repository (environment variable or a local file that is git-ignored).

## Model weights

Weights are **not** in this repository. They are published separately on
ModelScope, and the checksums in `SHA256SUMS.txt` let you verify a download:

```bash
sha256sum -c SHA256SUMS.txt
```

## Known limitations (please read before deploying)

- **Evaluated on a single RTX 4060 Laptop (8 GB).** Numbers do not transfer to
  other hardware.
- **The distilled models are task-specialised.** On a held-out set of unseen
  prompt templates they score ~67% (vs 65.7% for the base model), i.e. most of
  the in-distribution gain does not transfer. See report section 12.10.
- **No safety fine-tuning.** The models inherit Qwen2.5-Instruct behaviour and
  its limitations; do not expose them to untrusted users without a moderation
  layer.
- **Grafana dev credentials.** `deploy/docker-compose*.yml` sets
  `GF_SECURITY_ADMIN_PASSWORD: admin` for local development. Change it before
  exposing the container.

## Reporting a problem

If you find a security issue (a leaked credential, a vulnerable dependency, or
unsafe default), please open a private advisory rather than a public issue, or
contact the maintainer directly.
