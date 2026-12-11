# Production readiness checklist

- [ ] Keep provider keys in environment variables or a secret manager; rotate
  keys if they have appeared in screenshots, logs, or chat.
- [ ] Require authentication and authorize every API route before deployment.
- [ ] Restrict CORS origins, set request/body limits, and configure rate limits
  for the expected traffic and provider quota.
- [ ] Use durable vector storage and a managed database; back up and test restore.
- [ ] Add timeouts, bounded retries, cancellation, and graceful shutdown around
  provider requests.
- [ ] Redact prompts, personal data, and credentials from logs; set retention and
  access policies for traces and evaluation datasets.
- [ ] Monitor latency percentiles, error rates, token/cost usage, retrieval quality,
  and evaluation regressions.
- [ ] Run tests against the exact deployed Python/dependency versions and protect
  deployment secrets from build logs.
