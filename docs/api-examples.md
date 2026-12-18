# API examples (v1)

Base URL: `http://localhost:8000` · Auth: `Authorization: Bearer $DEMO_TOKEN` (local demo) · Idempotency via `Idempotency-Key`.

## Upload a document

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -H "Authorization: Bearer $DEMO_TOKEN" \
  -H "Idempotency-Key: upload-policy-v1" \
  -F "file=@tests/fixtures/policy-v1.pdf" \
  -F "source_key=synthetic-policy" \
  -F "title=Synthetic Policy"
# → 202 {"document_id":"…","version_id":"…","job_id":"…","status":"QUEUED","exact_reuse":false}
# Re-uploading identical bytes/source/fingerprints → 200 {…,"exact_reuse":true}
```

New revision with optimistic concurrency:

```bash
curl -X POST http://localhost:8000/api/v1/documents/$DOC_ID/versions \
  -H "Authorization: Bearer $DEMO_TOKEN" \
  -F "file=@tests/fixtures/policy-v2.pdf" \
  -F "expected_active_version_id=$ACTIVE_VERSION_ID"
```

## Inspect

```bash
curl http://localhost:8000/api/v1/documents -H "Authorization: Bearer $DEMO_TOKEN"
curl http://localhost:8000/api/v1/documents/$DOC_ID -H "Authorization: Bearer $DEMO_TOKEN"
curl http://localhost:8000/api/v1/jobs/$JOB_ID -H "Authorization: Bearer $DEMO_TOKEN"
curl "http://localhost:8000/api/v1/documents/$DOC_ID/versions/$V2/diff?against=$V1" -H "Authorization: Bearer $DEMO_TOKEN"
curl http://localhost:8000/api/v1/documents/$DOC_ID/versions/$V2/duplicates -H "Authorization: Bearer $DEMO_TOKEN"
curl http://localhost:8000/api/v1/documents/$DOC_ID/versions/$V2/chunks -H "Authorization: Bearer $DEMO_TOKEN"
```

## Ask

```bash
curl -X POST http://localhost:8000/api/v1/queries \
  -H "Authorization: Bearer $DEMO_TOKEN" -H "Content-Type: application/json" \
  -d '{"question":"What is the notice period in the current synthetic policy?","mode":"adaptive","include_trace":true}'
# 200 {"run_id":"…","status":"completed","mode":"adaptive","selected_path":"advanced_fast",
#      "answer":"The notice period is 45 days. [E1]",
#      "citations":[{"label":"E1","evidence_id":"…","document_title":"Synthetic Policy",…}],
#      "limitations":[],"usage":{…},"trace_id":"…","trace":{…sanitized decisions only…}}
```

Historical query (explicit retained version):

```bash
curl -X POST http://localhost:8000/api/v1/queries -H "Authorization: Bearer $DEMO_TOKEN" -H "Content-Type: application/json" \
  -d '{"question":"What was the notice period in version 1?","historical":true,"version_ids":["'$V1'"],"mode":"adaptive"}'
```

## Evidence + SSE

```bash
curl http://localhost:8000/api/v1/queries/$RUN_ID -H "Authorization: Bearer $DEMO_TOKEN"
curl -N http://localhost:8000/api/v1/queries/$RUN_ID/events -H "Authorization: Bearer $DEMO_TOKEN"   # event: progress/final/done
curl http://localhost:8000/api/v1/evidence/$RUN_ID/$EVIDENCE_ID -H "Authorization: Bearer $DEMO_TOKEN"
curl -OJ http://localhost:8000/api/v1/evidence/$RUN_ID/$EVIDENCE_ID/artifact -H "Authorization: Bearer $DEMO_TOKEN"
```

## System

```bash
curl http://localhost:8000/health/live
curl http://localhost:8000/health/ready
curl http://localhost:8000/api/v1/capabilities -H "Authorization: Bearer $DEMO_TOKEN"
curl http://localhost:8000/api/v1/metrics -H "Authorization: Bearer $DEMO_TOKEN"
curl http://localhost:8000/api/v1/evaluation/latest -H "Authorization: Bearer $DEMO_TOKEN"
```

Error envelope example (422):

```json
{"error":{"code":"VALIDATION_ERROR","message":"question: String should have at least 1 character","request_id":"…","retryable":false}}
```
