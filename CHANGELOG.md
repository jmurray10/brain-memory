# Changelog

## Unreleased

### Breaking

- **Model names come only from the environment.** Set `VOYAGE_MODEL`, `TYPESAFE_MODEL` and `ANSWER_MODEL`. There
  is no default in code any more. With `BRAIN_OFFLINE=0`, a missing one stops the service (and the worker) at start
  with an error that names the variable. With `BRAIN_OFFLINE=1` none is needed. The values the measured results
  used were `voyage-4-lite`, `jev-1.13.0` and `claude-haiku-5-5`. This is security and configuration hardening, so
  CONTRIBUTING rule 2 (behaviour behind a setting, off by default) does not apply: a setting that brought back
  code defaults would defeat it. Reason: two services must not drift on a pin, and a default hides a mismatch.
- **Forget and restore need `may_forget`.** It is a key flag apart from write scope, and `memory_forget` and
  `memory_restore` (MCP), `/v1/forget`, `/v1/restore` and the CLI all refuse without it (`forget_not_allowed`). Migration 016 gives it to existing admin keys and keys
  that speak as the user, and takes it from every other existing key. Grant it again with
  `python -m brain.cli admin may-forget NAME`. New keys default to off; an account's first key and a key made by
  `setup` have it. Least privilege is the point, so (as with the model names) there is no setting to bring back
  open forget.

### Added

- **Review state on the episode** (migration 016): `unreviewed` or `confirmed`, with `confirmed_by` (an outside id),
  `confirmed_at` and `external_ref`. Set only at capture, only by a key with the new `may_confirm` flag (the
  operator key has it; give it to no agent or squad key), never over MCP, and fixed afterwards. Claims filed from an
  episode carry the state. Capturing as confirmed into an existing unreviewed episode with the same
  `idempotency_key` is a 409 (`review_conflict`); every deduped answer reports the stored `review_state`. Erasing
  an episode also clears `confirmed_by` and `external_ref` (migration 017). Recall returns it with every passage and accepts `confirmed_only`. Export and the
  account export carry it. `brain.cli admin may-confirm NAME` grants the flag; `brain.cli recall --confirmed-only`.

### Fixed

- `review.external_ref` is accepted only with `state: confirmed` (which needs `may_confirm`); with `unreviewed` the
  capture is refused with a 422. Before, any write key could store and export one.
- `scripts/readers.py` (the haiku reader), `scripts/claims_eval.py` and `scripts/no_memory_eval.py` read the answer
  model from `ANSWER_MODEL` and stop with an error naming it when it is unset (`require_models`, which now takes
  `only=` for a script that needs one name). The Sonnet and Opus reader names and the Opus auditor stay in code:
  they are evaluation tools, not the service's pins.

### Docs

- SECURITY.md: `confirmed_by` is asserted, not verified, and integration keys come from `admin create-client`.

### Known leftovers

- Question for the owner: deleting directives and `resolve_conflict` still need only write scope. Should they need
  their own flag too?
- Migration 016's backfill of `may_forget` is not idempotent (it would reset flags if run again). It runs once,
  recorded in `schema_migrations`, so it stays as committed.
- `scripts/route_eval*.py` now stop with a clear message if `TYPESAFE_MODEL` is not set.
- `live-eval/config.py` still holds model names in code (a separate harness, not the service), and the Sonnet and Opus
  reader names in `service/scripts/readers.py` and the Opus auditor in `claims_eval.py` still name models. The service itself reads names
  only from the environment.
- The CLI `capture` command cannot set the review state; only REST can.
- A key restored from a backup older than migration 016 has no `may_forget` until an admin grants it.

## 0.1.0 (first public release)

The brain as measured in [RESULTS.md](RESULTS.md).

- REST, MCP (streamable HTTP and a stdio proxy) and a CLI over one core.
- Capture with client-sent claims, checked in code and by Jev; the ledger (entities, slots, supersession,
  corrections, disputes); current, history, count, when, preference and assistant routes; the context pack.
- Nightly pass: settle links, resolve disputes, stability audit, hardening, preference promotion, pages, backup.
- Accounts with row-level security, one key per client, rate limit and spend recorded per account, an optional
  per-account daily spend cap.
- Forget (archive), restore, and confirmed erase; export.
- Replies that explain themselves: each recalled passage names the client that wrote it, and the tool
  descriptions say what the scores, `screened` and `claims_received` mean.
- A daily report, including each client's claims sent, kept and dropped (which connected model extracts
  poorly, with no model inside the brain).
- Built and off by default, each behind a setting and with its measurement in the design documents: the when
  route, the memory check, the cold tier, slot merging, wider packs, cross-name comparison at write time.
- The booster (a small trained model in front of Jev) is not wired in.
