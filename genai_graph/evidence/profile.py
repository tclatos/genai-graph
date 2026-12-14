"""Fact-extraction profiles defined in LinkML.

A profile tells the extractor *which* atomic facts to look for. It is a LinkML
schema whose ``fact_profile_attribute_enum`` annotation names an enum; each
permissible value is an attribute with a description and optional ``examples``
annotation, and the schema-level ``extraction_guidance`` annotation gives
domain rules (who speaks in a Q&A, how to keep units...).

The generic fact structure (statement, subject, value, unit, modality, speaker,
verbatim quote) is fixed in code; profiles only vary the attribute vocabulary.
This keeps a domain overlay small and reviewable, and lets the batch model use a
``Literal`` of attribute names so structured output cannot invent attributes.

Example:
    ```python
    profile = FactProfile.from_linkml(Path("generic_facts.yaml"), Path("rfq_pricing_facts.yaml"))
    batch_model = profile.batch_model()
    ```
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, create_model

GENERIC_PROFILE_PATH = Path(__file__).parent / "profiles" / "generic_facts.yaml"


class AttributeSpec(BaseModel):
    """One attribute that facts can be classified under."""

    name: str
    description: str = ""
    examples: str = ""


class FactProfile(BaseModel):
    """Attribute vocabulary and guidance for fact extraction."""

    name: str
    guidance: str = ""
    attributes: dict[str, AttributeSpec] = Field(default_factory=dict)

    @classmethod
    def from_linkml(cls, *paths: Path) -> FactProfile:
        """Load and merge one or more LinkML profile schemas (later files add or override attributes)."""
        names: list[str] = []
        guidance: list[str] = []
        attributes: dict[str, AttributeSpec] = {}
        for path in paths:
            schema = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            annotations = _annotations(schema)
            enum_name = annotations.get("fact_profile_attribute_enum")
            if not enum_name:
                raise ValueError(f"{path}: missing 'fact_profile_attribute_enum' schema annotation")
            enum = (schema.get("enums") or {}).get(enum_name)
            if not enum:
                raise ValueError(f"{path}: enum '{enum_name}' not found")
            for value, spec in (enum.get("permissible_values") or {}).items():
                spec = spec or {}
                attributes[str(value)] = AttributeSpec(
                    name=str(value),
                    description=str(spec.get("description", "")),
                    examples=str(_annotations(spec).get("examples", "")),
                )
            names.append(str(schema.get("name", path.stem)))
            if annotations.get("extraction_guidance"):
                guidance.append(str(annotations["extraction_guidance"]).strip())
        return cls(name="+".join(names), guidance="\n\n".join(guidance), attributes=attributes)

    @property
    def fingerprint(self) -> str:
        """Stable hash of the profile, used in extraction cache keys."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:12]

    def describe(self) -> str:
        """Render the attribute list for a prompt."""
        lines = []
        for spec in self.attributes.values():
            line = f"- {spec.name}: {spec.description}"
            if spec.examples:
                line += f" (e.g. {spec.examples})"
            lines.append(line)
        return "\n".join(lines)

    def batch_model(self) -> type[BaseModel]:
        """Build the structured-output model: a list of facts whose attribute is restricted to this profile."""
        attribute_type = Literal[tuple(self.attributes)]  # ty: ignore[invalid-type-form]
        fact_model = create_model(
            "ProposedFact",
            record_id=(str, Field(description="ID of the record the fact comes from, e.g. doc#0012")),
            attribute=(attribute_type, Field(description="Attribute from the profile list")),
            subject=(str, Field(default="", description="What the fact is about (service, site, item)")),
            value=(str, Field(description="The value, as short as possible (number, name, yes/no...)")),
            unit=(str, Field(default="", description="Unit and period, e.g. 'tickets/month', 'users', 'years'")),
            modality=(
                Literal["must", "should", "info", "assumption"],
                Field(default="info", description="must/should for requirements, info for facts"),
            ),
            speaker=(
                Literal["customer", "supplier", "internal", "unknown"],
                Field(default="unknown", description="Who states it"),
            ),
            statement=(str, Field(description="One self-contained sentence stating the fact")),
            quote=(str, Field(description="Exact verbatim span copied from the record text that supports the fact")),
        )
        return create_model("ProposedFactBatch", facts=(list[fact_model], Field(default_factory=list)))  # ty: ignore[invalid-type-form]


def _annotations(node: dict) -> dict[str, object]:
    """Return LinkML annotations as a flat dict (supports both ``k: v`` and ``k: {value: v}``)."""
    raw = node.get("annotations") or {}
    return {k: (v.get("value") if isinstance(v, dict) else v) for k, v in raw.items()}
