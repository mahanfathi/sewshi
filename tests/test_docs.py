"""Every model in the registry is documented: step 8 of docs/adding-a-model.md. While a canary is in
the registry these fail on purpose: remove it, or document it, before the integration counts as done."""

import pytest

from sewshi.registry import REPO, load

REGISTRY = load()
ENTRY_POINTS = ("README.md", "AGENTS.md", "CLAUDE.md")
DOCS = {name: (REPO / name).read_text() for name in (*ENTRY_POINTS, "docs/validation.md")}


def test_agent_instructions_match():
    assert DOCS["AGENTS.md"] == DOCS["CLAUDE.md"]


@pytest.mark.parametrize("doc", ENTRY_POINTS)
@pytest.mark.parametrize("alias", REGISTRY.served)  # embedding models too
def test_every_model_has_a_row_in_the_models_tables(alias, doc):
    rows = [line for line in DOCS[doc].splitlines() if line.startswith(f"| `{alias}`")]
    assert rows, f"{doc} has no table row for `{alias}`: see docs/adding-a-model.md, step 8"


@pytest.mark.parametrize("alias", [m.alias for m in REGISTRY.models.values() if len(m.thinking) > 1])
def test_every_thinking_model_is_in_the_readme_thinking_table(alias):
    lines = DOCS["README.md"].split("### Thinking level", 1)[1].splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("|"))
    table = lines[start:start + next(i for i, line in enumerate(lines[start:]) if not line.startswith("|"))]
    assert any(f"`{alias}`" in row.split("|")[1] for row in table), f"README's thinking table lacks `{alias}`"


@pytest.mark.parametrize("alias", REGISTRY.served)
def test_every_model_is_in_the_validation_log(alias):
    assert f"`{alias}`" in DOCS["docs/validation.md"], f"docs/validation.md never names `{alias}`"


def test_the_recipe_is_linked_from_the_entry_points():
    for doc in ENTRY_POINTS:
        assert "docs/adding-a-model.md" in DOCS[doc], f"{doc} should point at the integration recipe"
