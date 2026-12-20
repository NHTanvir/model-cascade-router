"""A JSON Schema subset: type, required, properties, items, enum, additionalProperties. Any other constraint raises, so nothing passes by being ignored."""

from __future__ import annotations

from typing import Any

SUPPORTED = {"type", "required", "properties", "items", "enum", "additionalProperties"}
ANNOTATIONS = {"title", "description", "default", "examples", "$schema", "$id", "$comment"}


class UnsupportedSchema(ValueError):
    pass


def _type_ok(value: Any, t: str) -> bool:
    if t == "string":
        return isinstance(value, str)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    if t == "null":
        return value is None
    raise UnsupportedSchema(f'unknown type "{t}"')


def validate(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Problems found, each with its path; an empty list means valid."""
    unknown = set(schema) - SUPPORTED - ANNOTATIONS
    if unknown:
        raise UnsupportedSchema(
            f"schema keyword(s) {sorted(unknown)} are not supported by the built-in validator; use backend='jsonschema' (pip install model-cascade-router[jsonschema])"
        )
    errors: list[str] = []
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_type_ok(value, x) for x in types):
            return [f"{path}: expected {'|'.join(types)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, dict):
        for r in schema.get("required", []):
            if r not in value:
                errors.append(f"{path}: missing required property '{r}'")
        props = schema.get("properties", {})
        for k, sub in props.items():
            if k in value:
                errors.extend(validate(value[k], sub, f"{path}.{k}"))
        ap = schema.get("additionalProperties", True)
        for k in value:
            if k not in props:
                if ap is False:
                    errors.append(f"{path}: unexpected property '{k}'")
                elif isinstance(ap, dict):
                    errors.extend(validate(value[k], ap, f"{path}.{k}"))
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    return errors
