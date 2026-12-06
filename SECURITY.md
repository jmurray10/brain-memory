# Security

## Reporting

Please report a vulnerability privately through GitHub's "Report a vulnerability" on this repository (Security
tab), not in a public issue. Include what you did, what happened and what you expected.

## What the service does to protect a memory

- Every call needs a bearer key. Keys are stored hashed and shown once. One key per client; a key carries the
  namespaces it may read and write.
- Each account's rows are kept apart by Postgres row-level security: every request runs as a role that can see
  only its account, even if a query forgets a filter.
- What memory returns is treated as untrusted text. Retrieved passages are screened for prompt injection before
  they are handed to a model, and standing directives a client proposes stay pending until the user confirms
  them with an admin key.
- A turn written by a key that has not been allowed to speak as the user is stored as reported by an agent and
  files no claims.
- Forget and restore both need their own key flag, `may_forget`, apart from write scope (a key that could restore
  could undo a forget or an erase it did not make). **Breaking (this release):** an existing key
  keeps it only if it is an admin key or speaks as the user; every other existing key loses forget until an
  admin runs `python -m brain.cli admin may-forget NAME`. New keys start without it. An account's first key and the
  key `setup` makes for a client keep it by design: they are the owner's own keys.
- A turn can be marked `confirmed` (with who confirmed it and an outside reference) only at capture, only by a key
  with `may_confirm`, and never over MCP. The mark cannot change afterwards. Give `may_confirm` to the operator's
  gateway key only, never to an agent or squad key. Recall can return only confirmed passages (`confirmed_only`).
- Forget archives and can be undone. Erasing for good needs an admin key and an explicit confirmation, and is
  not available as an MCP tool, so a model cannot erase by mistake.
- `confirmed_by` and `external_ref` are asserted by the calling service's key and are not verified by the brain: the
  brain trusts that a key with `may_confirm` really confirmed what it says it did. `external_ref` is accepted only
  together with a confirmed state. Create integration keys with `python -m brain.cli admin create-client` (every
  right off, then grant only what the integration needs), not with `setup.connect`: `setup.connect` makes an owner's
  own key, and that key keeps `may_forget`.
- Rate limits and spend are kept per account; an optional per-account daily spend cap sits inside the service's.

## What you must do when you run it

- Keep `BRAIN_ADMIN_KEY`, the database URL and provider keys out of the repository and out of any model's
  context. The pre-commit hook refuses commits that look like they contain one.
- Text you store is sent to the providers you configure (embeddings and Jev's typed questions) to be processed.
- Backups hold original text. An erase removes text from the database at once; existing backups keep it until
  they rotate out.
