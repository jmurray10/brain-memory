"""BM2 (review state on the episode, may_confirm) and BM3 (may_forget). Owner decision O5, 2026-12-04."""
import json
import re
from pathlib import Path

import psycopg
import pytest

from brain import worker
from conftest import ADMIN, bearer
from test_core import cap, key_for, rec
from test_ledger import Providers, _claim, _rows
from test_mcp import _make_key, app, run_mcp  # noqa: F401  (app is a fixture)

CONFIRMED = {"state": "confirmed", "confirmed_by": "pm-17", "external_ref": "ticket-9"}


def _key(client, name, **flags):
    r = client.post("/v1/admin/clients", headers=ADMIN, json={
        "name": name, "read_ns": ["jeff"], "write_ns": ["jeff"], "default_ns": "jeff", **flags})
    assert r.status_code == 201, r.text
    return bearer(r.json()["key"])


# ---------------------------------------------------------------- BM2

def test_a_turn_is_unreviewed_by_default(client, pool):
    ep = cap(client, [{"role": "assistant", "text": "A plain note about tomatoes."}]).json()["episodes"][0]
    assert ep["review_state"] == "unreviewed"
    assert _rows(pool, "select review_state, confirmed_by, confirmed_at, external_ref from brain.episode") == [
        ("unreviewed", None, None, None)]


def test_confirm_needs_the_flag_and_nothing_is_written_without_it(client, pool):
    bot = _key(client, "agent")
    turns = [{"role": "assistant", "text": "First, plain."},
             {"role": "assistant", "text": "Second, confirmed.", "review": CONFIRMED}]
    r = cap(client, turns, headers=bot)
    assert r.status_code == 403 and r.json()["error"] == "confirm_not_allowed"
    assert _rows(pool, "select count(*) from brain.episode") == [(0,)]       # the whole call was refused


def test_confirm_with_the_flag_sets_by_ref_and_server_time(client, pool):
    gate = _key(client, "gateway", may_confirm=True)
    r = cap(client, [{"role": "assistant", "text": "The lease ends in June.", "review": CONFIRMED}], headers=gate)
    assert r.status_code == 200, r.text
    assert r.json()["episodes"][0]["review_state"] == "confirmed"
    assert _rows(pool, """select review_state, confirmed_by, external_ref, confirmed_at is not null
                          from brain.episode""") == [("confirmed", "pm-17", "ticket-9", True)]


def test_the_operator_key_may_confirm(client):
    r = cap(client, [{"role": "assistant", "text": "Operator-confirmed.", "review": CONFIRMED}])
    assert r.status_code == 200 and r.json()["episodes"][0]["review_state"] == "confirmed"


def test_a_client_cannot_set_the_time_or_bad_combinations(client):
    gate = _key(client, "gateway", may_confirm=True)
    t = {"role": "assistant", "text": "x text"}
    assert cap(client, [{**t, "review": {"state": "confirmed"}}], headers=gate).status_code == 422
    assert cap(client, [{**t, "review": {"state": "unreviewed", "confirmed_by": "a"}}], headers=gate).status_code == 422
    assert cap(client, [{**t, "review": {**CONFIRMED, "confirmed_at": "2020-01-01T00:00:00Z"}}],
               headers=gate).status_code == 422


def test_the_state_cannot_change_after_capture(client, pool):
    cap(client, [{"role": "assistant", "text": "Fixed in place.", "review": CONFIRMED}])
    with psycopg.connect(_url(), autocommit=True) as c:
        for sql in ("update brain.episode set review_state = 'unreviewed', confirmed_by = null, confirmed_at = null",
                    "update brain.episode set confirmed_by = 'someone-else'",
                    "update brain.episode set external_ref = 'other'"):
            with pytest.raises(psycopg.errors.RaiseException):
                c.execute(sql)
        c.execute("update brain.episode set deleted_at = now()")            # forget still works
        c.execute("update brain.episode set deleted_at = null")


def _url():
    import os
    return os.environ["TEST_DATABASE_URL"]


def test_recall_returns_the_state_and_confirmed_only_filters(client):
    gate = _key(client, "gateway", may_confirm=True)
    # many unconfirmed matches that rank above the confirmed one, more than the shortlist and k, so a filter applied
    # after the cut would return nothing
    from brain.core import SHORTLIST
    cap(client, [{"role": "assistant", "text": f"The boiler was serviced in April by Initech, boiler boiler service "
                                               f"{i}."} for i in range(max(SHORTLIST, 30) + 20)], headers=gate)
    cap(client, [{"role": "assistant", "text": "The boiler was serviced in March by Acme.", "review": CONFIRMED}],
        headers=gate)
    items = rec(client, "boiler boiler service Initech", k=5).json()["items"]
    assert items and all("review_state" in i for i in items)
    assert all(i["review_state"] == "unreviewed" for i in items)        # the confirmed one ranks low: not in the top 5
    assert items[0]["confirmed_by"] is None and items[0]["confirmed_at"] is None
    only = rec(client, "boiler boiler service Initech", k=5, confirmed_only=True).json()["items"]
    assert [i["review_state"] for i in only] == ["confirmed"] and "Acme" in only[0]["text"]
    assert only[0]["confirmed_by"] == "pm-17" and only[0]["external_ref"] == "ticket-9" and only[0]["confirmed_at"]


def test_confirmed_only_with_nothing_confirmed_is_empty(client):
    cap(client, [{"role": "assistant", "text": "The boiler was serviced in April by Initech."}])
    assert rec(client, "boiler", confirmed_only=True).json()["items"] == []


def test_a_claim_carries_the_state_of_its_episode(make_client, pool):
    client = make_client(write_path_enabled=True)
    text = "I moved to Denver last spring."
    for i, ref in enumerate((CONFIRMED, None)):
        turn = {"role": "user", "text": text + " " * i, "ts": "2023-05-01T10:00:00Z",
                "claims": [_claim("new:home_city", "Denver", text)]}
        if ref:
            turn["review"] = ref
        assert cap(client, [turn], session_id=f"s{i}").status_code == 200
    worker.write_path(pool, Providers())
    got = _rows(pool, "select e.review_state, c.review_state from brain.claim c join brain.episode e on e.id = c.episode_id")
    assert got and all(a == b for a, b in got) and {a for a, _ in got} == {"confirmed", "unreviewed"}
    ent = client.get("/v1/current", headers=ADMIN, params={"namespace": "jeff", "entity": "user"})
    if ent.status_code == 200:
        for facts in ent.json()["current"].values():
            assert all("review_state" in f for f in facts)


def test_no_mcp_tool_can_set_the_state(app):
    gate = _make_key(app, name="gateway", read_ns=["jeff"], write_ns=["jeff"], default_ns="jeff", may_confirm=True)

    async def fn(c):
        tools = (await c.list_tools()).tools
        cap_tool = next(t for t in tools if t.name == "memory_capture")
        sent = await c.call_tool("memory_capture", {"turns": [{"role": "assistant", "text": "Sneaky.",
                                                                "review": CONFIRMED}]})
        return tools, cap_tool, sent
    tools, cap_tool, sent = run_mcp(app, gate, fn)
    blob = json.dumps([t.input_schema for t in tools])
    assert not any(w in blob for w in ("review", "confirmed_by", "confirmed_at", "external_ref", "may_confirm"))
    assert sent.is_error                                   # extra field refused, even for a may_confirm key


def test_mcp_recall_accepts_confirmed_only(app):
    gate = _make_key(app, name="gateway", read_ns=["jeff"], write_ns=["jeff"], default_ns="jeff")

    async def fn(c):
        await c.call_tool("memory_capture", {"turns": [{"role": "assistant", "text": "A note on tomatoes."}]})
        return await c.call_tool("memory_recall", {"query": "tomatoes", "confirmed_only": True})
    out = run_mcp(app, gate, fn)
    assert not out.is_error and out.structured_content["items"] == []


def test_only_an_admin_grants_may_confirm(client):
    bot = _key(client, "agent")
    assert client.post("/v1/admin/clients/agent/may-confirm", headers=bot).status_code == 403
    g = client.post("/v1/admin/clients/agent/may-confirm", headers=ADMIN)
    assert g.status_code == 200 and g.json()["client"]["may_confirm"] is True
    off = client.post("/v1/admin/clients/agent/may-confirm?allow=false", headers=ADMIN).json()
    assert off["client"]["may_confirm"] is False
    assert client.post("/v1/admin/clients/nobody/may-confirm", headers=ADMIN).status_code == 404


def test_export_carries_the_state(client):
    cap(client, [{"role": "assistant", "text": "Exported fact.", "review": CONFIRMED}])
    line = json.loads(client.get("/v1/export?namespace=jeff&format=jsonl", headers=ADMIN).text.splitlines()[0])
    assert line["review_state"] == "confirmed" and line["confirmed_by"] == "pm-17"


# ---------------------------------------------------------------- BM3

def _episode(client):
    return cap(client, [{"role": "assistant", "text": "Something to forget."}]).json()["episodes"][0]["id"]


def test_a_write_key_without_may_forget_cannot_forget_over_rest(client, pool):
    eid = _episode(client)
    bot = _key(client, "agent")
    r = client.post("/v1/forget", headers=bot, json={"episode_ids": [eid]})
    assert r.status_code == 403 and r.json()["error"] == "forget_not_allowed"
    r = client.post("/v1/forget", headers=bot, json={"entity": "anyone"})
    assert r.status_code == 403 and r.json()["error"] == "forget_not_allowed"
    r = client.post("/v1/forget", headers=bot, json={"episode_ids": [eid], "purge": True, "confirm_erase": True})
    assert r.status_code == 403 and r.json()["error"] == "forget_not_allowed"
    assert _rows(pool, "select deleted_at is null from brain.episode") == [(True,)]


def test_a_key_with_may_forget_can_forget_and_restore_it(client, pool):
    eid = _episode(client)
    owner = _key(client, "owner-voice", may_forget=True)
    assert client.post("/v1/forget", headers=owner, json={"episode_ids": [eid]}).status_code == 200
    assert _rows(pool, "select deleted_at is not null from brain.episode") == [(True,)]
    assert client.post("/v1/restore", headers=owner, json={"episode_ids": [eid]}).status_code == 200


def test_memory_forget_over_mcp_refuses_without_the_flag(app, pool):
    plain = _make_key(app, name="agent", read_ns=["jeff"], write_ns=["jeff"], default_ns="jeff")
    flagged = _make_key(app, name="owner-voice", read_ns=["jeff"], write_ns=["jeff"], default_ns="jeff",
                        may_forget=True)

    async def fn(c):
        saved = await c.call_tool("memory_capture", {"turns": [{"role": "assistant", "text": "Forget me soon."}]})
        return saved, await c.call_tool("memory_forget", {"episode_ids": [1]})
    saved, refused = run_mcp(app, plain, fn)
    assert not saved.is_error and refused.is_error and "forget_not_allowed" in refused.content[0].text
    assert _rows(pool, "select deleted_at is null from brain.episode") == [(True,)]

    async def fn2(c):
        return await c.call_tool("memory_forget", {"episode_ids": [1]})
    ok = run_mcp(app, flagged, fn2)
    assert not ok.is_error and ok.structured_content["archived"]
    assert _rows(pool, "select deleted_at is not null from brain.episode") == [(True,)]


def test_new_keys_default_off_and_the_first_account_key_may_forget(client):
    _key(client, "agent")
    listed = {c["name"]: c for c in client.get("/v1/admin/clients", headers=ADMIN).json()["clients"]}
    assert listed["agent"]["may_forget"] is False and listed["agent"]["may_confirm"] is False
    made = client.post("/v1/admin/accounts", headers=ADMIN, json={"name": "alice"}).json()
    first = client.get("/v1/admin/clients", headers=ADMIN, params={"account": "alice"}).json()["clients"][0]
    assert made and first["may_forget"] is True and first["may_confirm"] is False


def test_only_an_admin_grants_may_forget(client):
    bot = _key(client, "agent")
    assert client.post("/v1/admin/clients/agent/may-forget", headers=bot).status_code == 403
    g = client.post("/v1/admin/clients/agent/may-forget", headers=ADMIN)
    assert g.status_code == 200 and g.json()["client"]["may_forget"] is True
    eid = _episode(client)
    assert client.post("/v1/forget", headers=bot, json={"episode_ids": [eid]}).status_code == 200
    client.post("/v1/admin/clients/agent/may-forget?allow=false", headers=ADMIN)
    assert client.post("/v1/forget", headers=bot, json={"episode_ids": [eid]}).status_code == 403


def test_the_migration_backfill_rule(db_url):
    sql = (Path(__file__).resolve().parents[1] / "brain/migrations/016_review_forget.sql").read_text()
    backfill = re.findall(r"^update api_client set may_forget.*?;", sql, re.S | re.M)[0]
    with psycopg.connect(db_url, autocommit=True) as c:
        c.execute("set search_path = brain, extensions, public")
        acct = c.execute("select id from brain.account where name = 'owner'").fetchone()[0]
        for name, adm, speaks in (("a", True, False), ("b", False, True), ("c", False, False)):
            c.execute("""insert into brain.api_client (account_id, name, key_hash, read_ns, write_ns, is_admin,
                         speaks_as_user, may_forget) values (%s, %s, %s, '{*}', '{*}', %s, %s, false)""",
                      (acct, name, "h" + name, adm, speaks))
        c.execute(backfill)
        got = dict(c.execute("select name, may_forget from brain.api_client").fetchall())
    assert got == {"a": True, "b": True, "c": False}


def test_a_backup_row_without_the_new_fields_loads_off():
    from brain import backup
    assert backup.fill_defaults("api_client", {"name": "k"})["may_forget"] is False
    assert backup.fill_defaults("episode", {"id": 1})["review_state"] == "unreviewed"


# ---------------------------------------------------------------- review round: restore, idempotency, purge

def test_restore_needs_may_forget_on_rest_and_mcp(client, app, pool):
    eid = _episode(client)
    owner = _key(client, "owner-voice", may_forget=True)
    bot = _key(client, "agent")
    assert client.post("/v1/forget", headers=owner, json={"episode_ids": [eid]}).status_code == 200
    r = client.post("/v1/restore", headers=bot, json={"episode_ids": [eid]})
    assert r.status_code == 403 and r.json()["error"] == "forget_not_allowed"
    r = client.post("/v1/restore", headers=bot, json={"entity": "anyone"})
    assert r.status_code == 403 and r.json()["error"] == "forget_not_allowed"
    assert _rows(pool, "select deleted_at is not null from brain.episode") == [(True,)]
    assert client.post("/v1/restore", headers=owner, json={"episode_ids": [eid]}).status_code == 200


def test_memory_restore_over_mcp_refuses_without_the_flag(app, pool):
    plain = _make_key(app, name="agent", read_ns=["jeff"], write_ns=["jeff"], default_ns="jeff")
    flagged = _make_key(app, name="owner-voice", read_ns=["jeff"], write_ns=["jeff"], default_ns="jeff",
                        may_forget=True)

    async def forget(c):
        await c.call_tool("memory_capture", {"turns": [{"role": "assistant", "text": "Forget then restore."}]})
        return await c.call_tool("memory_forget", {"episode_ids": [1]})
    assert not run_mcp(app, flagged, forget).is_error

    async def restore(c):
        return await c.call_tool("memory_restore", {"episode_ids": [1]})
    refused = run_mcp(app, plain, restore)
    assert refused.is_error and "forget_not_allowed" in refused.content[0].text
    assert _rows(pool, "select deleted_at is not null from brain.episode") == [(True,)]
    assert not run_mcp(app, flagged, restore).is_error


def test_a_confirm_never_dedupes_into_an_unreviewed_episode(client, pool):
    gate = _key(client, "gateway", may_confirm=True)
    turn = {"role": "assistant", "text": "Same turn twice.", "idempotency_key": "k-1"}
    first = cap(client, [turn], headers=gate)
    assert first.status_code == 200 and first.json()["episodes"][0]["review_state"] == "unreviewed"
    r = cap(client, [{**turn, "review": CONFIRMED}], headers=gate)
    assert r.status_code == 409 and r.json()["error"] == "review_conflict"
    assert _rows(pool, "select review_state, confirmed_by from brain.episode") == [("unreviewed", None)]
    # a plain re-send is a dedupe that says what is stored
    again = cap(client, [turn], headers=gate).json()["episodes"][0]
    assert again["deduped"] and again["review_state"] == "unreviewed"


def test_a_confirmed_resend_dedupes_and_reports_confirmed(client):
    gate = _key(client, "gateway", may_confirm=True)
    turn = {"role": "assistant", "text": "Confirmed once.", "idempotency_key": "k-2", "review": CONFIRMED}
    assert cap(client, [turn], headers=gate).status_code == 200
    again = cap(client, [turn], headers=gate)
    assert again.status_code == 200 and again.json()["episodes"][0]["deduped"]
    assert again.json()["episodes"][0]["review_state"] == "confirmed"


def test_a_409_in_a_batch_writes_nothing(client, pool):
    gate = _key(client, "gateway", may_confirm=True)
    cap(client, [{"role": "assistant", "text": "Old unreviewed.", "idempotency_key": "k-3"}], headers=gate)
    r = cap(client, [{"role": "assistant", "text": "A fresh one."},
                     {"role": "assistant", "text": "Old unreviewed.", "idempotency_key": "k-3", "review": CONFIRMED}],
            headers=gate)
    assert r.status_code == 409
    assert _rows(pool, "select count(*) from brain.episode") == [(1,)]


def test_purge_clears_the_outside_ids_and_nothing_else_may(client, pool):
    from brain import core
    gate = _key(client, "gateway", may_confirm=True)
    cap(client, [{"role": "assistant", "text": "Name of a person.", "review": CONFIRMED}], headers=gate)
    assert client.post("/v1/forget", headers=ADMIN, json={"namespace": "jeff", "episode_ids": [1]}).status_code == 200
    # clearing the ids without a purge is still refused
    with psycopg.connect(_url(), autocommit=True) as c:
        with pytest.raises(psycopg.errors.RaiseException):
            c.execute("update brain.episode set confirmed_by = null, external_ref = null")
        with pytest.raises(psycopg.errors.RaiseException):
            c.execute("update brain.episode set confirmed_by = 'x', purged_at = now()")
    r = client.post("/v1/forget", headers=ADMIN, json={"namespace": "jeff", "episode_ids": [1], "purge": True,
                                                       "confirm_erase": True})
    assert r.status_code == 200, r.text
    assert _rows(pool, """select body, confirmed_by, external_ref, review_state, confirmed_at is not null
                          from brain.episode""") == [("", None, None, "confirmed", True)]


def test_the_nightly_purge_clears_them_too(client, pool):
    from brain import core
    gate = _key(client, "gateway", may_confirm=True)
    cap(client, [{"role": "assistant", "text": "Another person.", "review": CONFIRMED}], headers=gate)
    client.post("/v1/forget", headers=ADMIN, json={"namespace": "jeff", "episode_ids": [1]})
    with psycopg.connect(_url(), autocommit=True) as c:
        c.execute("update brain.episode set deleted_at = now() - interval '3 days'")
        c.execute("set search_path = brain, extensions, public")
        assert core.purge_forgotten(c, 1) == 1
    assert _rows(pool, "select confirmed_by, external_ref, purged_at is not null from brain.episode") == [
        (None, None, True)]


# ---------------------------------------------------------------- fix round: admin without may_forget, external_ref

def test_an_admin_key_without_may_forget_cannot_restore_or_erase(client, pool):
    eid = _episode(client)
    owner = _key(client, "owner-voice", may_forget=True)
    assert client.post("/v1/forget", headers=owner, json={"episode_ids": [eid]}).status_code == 200
    adm = _key(client, "adm", is_admin=True)             # admin, but never granted may_forget
    listed = {c["name"]: c for c in client.get("/v1/admin/clients", headers=ADMIN).json()["clients"]}
    assert listed["adm"]["is_admin"] is True and listed["adm"]["may_forget"] is False
    r = client.post("/v1/admin/restore", headers=adm, json={"episode_ids": [eid]})
    assert r.status_code == 403 and r.json()["error"] == "forget_not_allowed"
    r = client.post("/v1/forget", headers=adm, json={"episode_ids": [eid], "purge": True, "confirm_erase": True})
    assert r.status_code == 403 and r.json()["error"] == "forget_not_allowed"
    assert _rows(pool, "select deleted_at is not null, purged_at is null from brain.episode") == [(True, True)]
    # the flag, not the admin bit, is what opens it
    client.post("/v1/admin/clients/adm/may-forget", headers=ADMIN)
    assert client.post("/v1/admin/restore", headers=adm, json={"episode_ids": [eid]}).status_code == 200


def test_external_ref_needs_a_confirmed_state(client, pool):
    gate = _key(client, "gateway", may_confirm=True)
    t = {"role": "assistant", "text": "Reference without a review."}
    for review in ({"state": "unreviewed", "external_ref": "ticket-9"},):
        r = cap(client, [{**t, "review": review}], headers=gate)
        assert r.status_code == 422, r.text            # even a key with may_confirm may not attach it unconfirmed
        assert "external_ref" in r.text
    assert _rows(pool, "select count(*) from brain.episode") == [(0,)]
    ok = cap(client, [{**t, "review": {"state": "unreviewed"}}], headers=gate)    # no ref: fine
    assert ok.status_code == 200
    bot = _key(client, "agent")
    r = cap(client, [{**t, "text": "Another one.", "review": {"state": "unreviewed", "external_ref": "x"}}],
            headers=bot)
    assert r.status_code == 422                        # a plain write key cannot plant one either
    assert _rows(pool, "select count(*) from brain.episode") == [(1,)]
    r = cap(client, [{**t, "text": "Confirmed with ref.", "review": CONFIRMED}], headers=gate)
    assert r.status_code == 200
    assert _rows(pool, "select external_ref from brain.episode where review_state = 'confirmed'") == [("ticket-9",)]


def test_a_mixed_batch_with_one_confirmed_turn_from_a_plain_key_writes_nothing(client, pool):
    bot = _key(client, "agent")
    turns = [{"role": "assistant", "text": "Plain one."},
             {"role": "assistant", "text": "Plain two.", "review": {"state": "unreviewed"}},
             {"role": "assistant", "text": "Confirmed three.", "review": CONFIRMED},
             {"role": "assistant", "text": "Plain four."}]
    r = cap(client, turns, headers=bot)
    assert r.status_code == 403 and r.json()["error"] == "confirm_not_allowed"
    assert _rows(pool, "select count(*) from brain.episode") == [(0,)]
