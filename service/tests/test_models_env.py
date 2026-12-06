"""BM1: model names come only from the environment. A missing name is an error that names the variable."""
import dataclasses

import pytest

from brain import settings as st
from brain.providers import make_providers
from brain.spend import MemorySpendStore, SpendMeter

VARS = {"VOYAGE_MODEL": "voyage_model", "TYPESAFE_MODEL": "jev_model", "ANSWER_MODEL": "answer_model"}


def _base(**kw):
    return st.Settings(database_url=None, admin_key=None, daily_cap_usd=5, offline=False, migrate_on_start=False,
                       voyage_key=None, jev_key=None, anthropic_key=None, **kw)


def _meter():
    return SpendMeter(MemorySpendStore(), 5.0)


@pytest.fixture
def clean_env(monkeypatch):
    for v in VARS:
        monkeypatch.delenv(v, raising=False)
    return monkeypatch


def test_no_default_in_code(clean_env):
    s = st.load()
    assert s.voyage_model is None and s.jev_model is None and s.answer_model is None
    assert all(f.default is None for f in dataclasses.fields(st.Settings) if f.name in VARS.values())


@pytest.mark.parametrize("var", list(VARS))
def test_missing_name_is_an_error_naming_the_variable(clean_env, var):
    for v in VARS:
        if v != var:
            clean_env.setenv(v, "x-" + v.lower())
    with pytest.raises(RuntimeError) as e:
        make_providers(dataclasses.replace(_base(), **{
            a: "x" for v, a in VARS.items() if v != var}), _meter())
    assert var in str(e.value)
    others = [v for v in VARS if v != var]
    assert not any(o in str(e.value) for o in others)


def test_all_missing_names_all_three(clean_env):
    with pytest.raises(RuntimeError) as e:
        make_providers(_base(), _meter())
    assert all(v in str(e.value) for v in VARS)


def test_names_load_from_env(clean_env):
    for v in VARS:
        clean_env.setenv(v, "n-" + v)
    s = st.load()
    assert (s.voyage_model, s.jev_model, s.answer_model) == ("n-VOYAGE_MODEL", "n-TYPESAFE_MODEL", "n-ANSWER_MODEL")
    p = make_providers(dataclasses.replace(s, offline=False), _meter())
    assert p.embedder.model == "n-VOYAGE_MODEL" and p.jev.model == "n-TYPESAFE_MODEL"
    assert p.haiku.model == "n-ANSWER_MODEL"


def test_empty_value_counts_as_missing(clean_env):
    clean_env.setenv("ANSWER_MODEL", "")
    assert st.load().answer_model is None


def test_offline_needs_no_names(clean_env):
    p = make_providers(dataclasses.replace(_base(), offline=True), _meter())
    assert p.offline


def test_require_models_can_ask_for_only_the_names_a_script_uses():
    only = _base(answer_model="m")
    st.require_models(only, only=("ANSWER_MODEL",))              # the other two are not needed
    with pytest.raises(RuntimeError, match="TYPESAFE_MODEL"):
        st.require_models(only, only=("TYPESAFE_MODEL",))


def test_a_haiku_reader_takes_its_model_from_the_environment_and_fails_loudly(clean_env):
    import readers
    meter = _meter()
    with pytest.raises(RuntimeError, match="ANSWER_MODEL"):
        readers.Reader("haiku", meter, "k")
    clean_env.setenv("ANSWER_MODEL", "env-answer-model")
    assert readers.Reader("haiku", meter, "k").model == "env-answer-model"
    assert readers.Reader("sonnet", meter, "k").model == "claude-sonnet-5-5"    # not the service's pin


def test_the_eval_scripts_name_no_service_model_in_code():
    from pathlib import Path
    for f in ("readers.py", "claims_eval.py", "no_memory_eval.py"):
        text = (Path(__file__).resolve().parents[1] / "scripts" / f).read_text()
        assert "claude-haiku" not in text, f
