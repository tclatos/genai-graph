"""Location helpers for the bundled epistemic mixin LinkML schema."""

from pathlib import Path

EPISTEMIC_SCHEMA_PATH = Path(__file__).parent / "epistemic.yaml"


def epistemic_schema_path() -> Path:
    """Return the absolute path to the bundled epistemic mixin LinkML schema.

    Projects import the mixin from their own LinkML schemas or pass the path to
    `LinkMLSchemaCompiler` / `LinkMLGraphFactory`:

    ```yaml
    imports:
      - /abs/path/to/genai_graph/kg/schema/epistemic.yaml
    ```
    """
    return EPISTEMIC_SCHEMA_PATH
