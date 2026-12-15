"""Fact-extraction profiles defined in LinkML.

A profile tells the extractor *which* atomic facts to look for. It is a LinkML
schema whose ``fact_profile_attribute_enum`` annotation names an enum; each
permissible value is an attribute with a description and optional ``examples``
annotation, and the schema-level ``extraction_guidance`` annotation gives
domain rules (who speaks in a Q&A, how to keep units...).

The generic fact structure (statement, subject, value, unit, modality, speaker,
verbatim quote) is fixed in code; profiles only vary the attribute vocabulary.
This keeps a domain overlay small and reviewable. Extracted attributes are
validated against the profile before facts are persisted.

Example:
    ```python
    profile = FactProfile.from_linkml(Path("generic_facts.yaml"), Path("rfq_pricing_facts.yaml"))
    ```
"""

from __future__ import annotations

from pathlib import Path

from genai_tk.extra.structured.linkml_contract import LinkMLContract, get_annotation_value
from genai_tk.utils.hashing import buffer_digest
from pydantic import BaseModel, Field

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
    schema_fingerprint: str = ""

    @classmethod
    def from_linkml(cls, *paths: Path) -> FactProfile:
        """Load and merge one or more LinkML profile schemas (later files add or override attributes)."""
        names: list[str] = []
        guidance: list[str] = []
        attributes: dict[str, AttributeSpec] = {}
        closures: list[str] = []
        for path in paths:
            contract = LinkMLContract(path)
            schema = contract.schemaview.schema
            if schema is None:
                raise ValueError(f"{path}: missing LinkML schema")
            schema_annotations = schema.annotations
            enum_name = get_annotation_value(schema_annotations, "fact_profile_attribute_enum")
            if not enum_name:
                raise ValueError(f"{path}: missing 'fact_profile_attribute_enum' schema annotation")
            enum = contract.schemaview.get_enum(str(enum_name))
            if not enum:
                raise ValueError(f"{path}: enum '{enum_name}' not found")
            values = enum.permissible_values or {}
            if not isinstance(values, dict):
                raise ValueError(f"{path}: enum '{enum_name}' has invalid permissible values")
            for value, spec in values.items():
                description = spec.get("description", "") if isinstance(spec, dict) else spec.description
                value_annotations = spec.get("annotations", {}) if isinstance(spec, dict) else spec.annotations
                attributes[str(value)] = AttributeSpec(
                    name=str(value),
                    description=str(description or ""),
                    examples=str(get_annotation_value(value_annotations, "examples") or ""),
                )
            names.append(str(schema.name or path.stem))
            profile_guidance = get_annotation_value(schema_annotations, "extraction_guidance")
            if profile_guidance:
                guidance.append(str(profile_guidance).strip())
            closures.append(contract.closure_hash)
        return cls(
            name="+".join(names),
            guidance="\n\n".join(guidance),
            attributes=attributes,
            schema_fingerprint=buffer_digest("|".join(closures).encode()),
        )

    @property
    def fingerprint(self) -> str:
        """Stable hash of the profile, used in extraction cache keys."""
        return buffer_digest(self.model_dump_json().encode())

    def describe(self) -> str:
        """Render the attribute list for a prompt."""
        lines = []
        for spec in self.attributes.values():
            line = f"- {spec.name}: {spec.description}"
            if spec.examples:
                line += f" (e.g. {spec.examples})"
            lines.append(line)
        return "\n".join(lines)
