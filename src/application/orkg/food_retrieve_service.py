from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Iterable

from src.config.settings import ORKG_FOOD_CLASS, ORKG_HOST, ORKG_OUTPUT_FILE
from src.infrastructure.clients.orkg_client import create_orkg_client
from src.infrastructure.clients.sparql_client import execute_sparql_query

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

FOOD_CLASS = ORKG_FOOD_CLASS
OUTPUT_FILE = ORKG_OUTPUT_FILE

DEFAULT_RESOURCE_IDS = ["R717607", "R723954", "R715068", "R721951"]


ORKG_CLIENT = create_orkg_client()


def extract_literal_value(value: Any) -> str:
    """Extract a readable value from an ORKG object."""
    if isinstance(value, dict):
        return value.get("label") or value.get("id") or ""
    return "" if value is None else str(value)


def _safe_float(value: Any) -> Any:
    """Convert value to float when possible, otherwise return original value."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return value


def _append_unique(items: list[str], value: str) -> None:
    if value:
        value = value.strip()
    if value and value not in items:
        items.append(value)


def _component_key(component: dict[str, Any]) -> tuple[str, str, str]:
    """Build a stable key to deduplicate components."""
    return (
        str(component.get("name", "")).strip().lower(),
        str(component.get("value", "")).strip(),
        str(component.get("unit", "")).strip().lower(),
    )


def _merge_components(
    primary_components: list[dict[str, Any]],
    extra_components: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge two component lists without duplicates while preserving order."""
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    for component in primary_components + extra_components:
        if not component.get("name"):
            continue

        key = _component_key(component)
        if key in seen:
            continue

        seen.add(key)
        merged.append(
            {
                "name": component.get("name", ""),
                "value": component.get("value"),
                "unit": component.get("unit"),
            }
        )

    return merged


def _get_statements(subject_id: str) -> list[dict[str, Any]]:
    try:
        response = ORKG_CLIENT.statements.get_by_subject(subject_id)
        return response.content or []
    except Exception as exc:
        LOGGER.warning("Could not load statements for %s: %s", subject_id, exc)
        return []


def _get_resource_label(resource_id: str) -> str:
    try:
        resource = ORKG_CLIENT.resources.get(resource_id)
        return resource.get("label", "")
    except Exception:
        return ""
    
def _is_resource_id(value: Any) -> bool:
    """Check if a value looks like an ORKG resource ID."""
    return isinstance(value, str) and value.lower().startswith("r") and value[1:].isdigit()


def fetch_components_via_sparql(resource_id: str) -> list[dict[str, Any]]:
    """Retrieve components for one food resource via SPARQL."""
    sparql_query = f"""
    PREFIX orkgr: <http://orkg.org/orkg/resource/>
    PREFIX orkgp: <http://orkg.org/orkg/predicate/>

    SELECT DISTINCT ?food_component_name ?food_component_numeric_value ?food_component_unit
    WHERE {{
        VALUES ?id_food {{ orkgr:{resource_id} }}

        ?id_food orkgp:P62073 ?food_component_id .
        ?food_component_id orkgp:P62093 ?food_component_name_id .
        ?food_component_name_id rdfs:label ?food_component_name .
        ?food_component_id orkgp:P5086 ?food_component_value_id .
        ?food_component_value_id orkgp:P45075 ?food_component_numeric_value .
        ?food_component_value_id orkgp:P45076 ?food_component_unit_id .
        ?food_component_unit_id rdfs:label ?food_component_unit .
    }}
    """

    components: list[dict[str, Any]] = []
    try:
        results = execute_sparql_query(sparql_query)
        components.extend(
            {
                "name": item.get("food_component_name", {}).get("value", ""),
                "value": _safe_float(
                    item.get("food_component_numeric_value", {}).get("value")
                ),
                "unit": item.get("food_component_unit", {}).get("value"),
            }
            for item in results.get("results", {}).get("bindings", [])
        )
    except Exception as exc:
        LOGGER.warning("SPARQL fallback failed for %s: %s", resource_id, exc)

    return components

def fetch_components_via_sparql_1(resource_id: str) -> list[dict[str, Any]]:
    """Second function to retrieve components for one food resource via SPARQL."""
    sparql_query = f"""
    PREFIX orkgr: <http://orkg.org/orkg/resource/>
    PREFIX orkgp: <http://orkg.org/orkg/predicate/>

    SELECT DISTINCT ?food_component_name ?value
    WHERE {{
        VALUES ?id_food {{ orkgr:{resource_id} }}

        ?id_food orkgp:P62073 ?food_component_name_id .
        ?food_component_name_id orkgp:P62093 ?food_component_name .
        ?food_component_name_id orkgp:P5086 ?value .
    }}
    """

    components: list[dict[str, Any]] = []
    component = {"name": "", "value": None, "unit": None}
    try:
        results = execute_sparql_query(sparql_query)
        for res in results.get("results", {}).get("bindings", []):
            component["name"] = res.get("food_component_name", {}).get("value", "")
            value_str = res.get("value", {}).get("value", "")
            parts = value_str.split()
            if len(parts) == 2:
                component["value"] = _safe_float(parts[0])
                component["unit"] = parts[1]
            else:
                component["value"] = _safe_float(value_str)
            components.append(component.copy())
    except Exception as exc:
        LOGGER.warning("SPARQL fallback failed for %s: %s", resource_id, exc)

    return components


def parse_component_statements(component_id: str) -> dict[str, Any]:
    """Parse a food component (nutrient) from ORKG statements."""
    statements = _get_statements(component_id)
    component = {"name": "", "value": None, "unit": None}

    for statement in statements:
        predicate = statement.get("predicate", {}).get("label", "")
        obj = statement.get("object", {})

        if predicate in  ["food component name"]:
            component["name"] = extract_literal_value(obj)
        elif predicate in ["value"]:  
            if _is_resource_id(obj.get("id")):
                # print("========NO============", obj)
                value_resource_id = obj.get("id")
                value_statements = _get_statements(value_resource_id)
                for value_statement in value_statements:
                    value_predicate = value_statement.get("predicate", {}).get("label", "")
                    value_obj = value_statement.get("object", {})
                    if value_predicate in {"numericValue", "numeric value"}:
                        component["value"] = extract_literal_value(value_obj)
                    elif value_predicate == "unit":
                        component["unit"] = extract_literal_value(value_obj)
            else:
                raw_value = extract_literal_value(obj)
                parts = raw_value.split()
                if len(parts) == 2:
                    component["value"] = float(parts[0])
                    component["unit"] = parts[1]
                else:
                    component["value"] = raw_value

    return component


def parse_ingredient_statements(ingredient_id: str) -> str:
    """Retrieve ingredient name, preferring 'common name'."""
    statements = _get_statements(ingredient_id)
    for statement in statements:
        obj = statement.get("object", {})
        predicate = statement.get("predicate", {}).get("label", "")
        if predicate in ["common name", "ingredient name", "food ingredient name"]:
            return extract_literal_value(obj)


def _infer_dataset_from_label(label: str) -> str | None:
    if "_" not in label:
        return None
    dataset = label.rsplit("_", 1)[-1].strip()
    return f"{dataset} dataset" if dataset else None


def parse_food_resource(resource_id: str) -> dict[str, Any]:
    """Reconstruct all information related to a single food resource."""
    food_data: dict[str, Any] = {
        "id": f"{ORKG_HOST}/resource/{resource_id}",
    }

    for statement in _get_statements(resource_id):
        predicate = statement.get("predicate", {}).get("label", "")
        obj = statement.get("object", {})
        value = extract_literal_value(obj)
        
        sparql_components = fetch_components_via_sparql(resource_id) or fetch_components_via_sparql_1(resource_id)

        if predicate in {"usda food name", "usda food class", "common name", "food name", "local name", "also known as", "food class", "scientific name"}:
            food_data["food_name_variation"] = food_data.get("food_name_variation", [])
            _append_unique(food_data["food_name_variation"], value)


        elif predicate == "description":
            food_data["description"] = value

        elif predicate in {"usda food ingredient", "ingredient", "has ingredient", "food ingredient"}:
            food_data["ingredients"] = food_data.get("ingredients", [])
            ingredient_id = obj.get("id")
            if _is_resource_id(ingredient_id):
                ingredient_name = parse_ingredient_statements(ingredient_id)
            else: 
                ingredient_name = value
            _append_unique(food_data["ingredients"], ingredient_name)

        elif predicate in {"usda link", "source", "link"}:
            food_data["usda_link"] = value

        elif predicate in {"food image", "image", "photo"}:
            food_data["image"] = food_data.get("image", [])
            _append_unique(food_data["image"], value)

        elif predicate in {"area", "origin", "region", "geographical area"}:
            food_data["areas"] = food_data.get("areas", [])
            _append_unique(food_data["areas"], value)

        elif predicate in {"food component", "usda food component"}:
            food_data["components"] = food_data.get("components", [])
            component_id = obj.get("id") if isinstance(obj, dict) else None
            if component_id:
                food_data["components"].append(parse_component_statements(component_id))

    if "components" in food_data:
        food_data["components"] = _merge_components(food_data["components"], sparql_components)
    food_data = {k: v for k, v in food_data.items() if v}
    return food_data


def _export_foods(records: Iterable[tuple[str, str]], output_file: str, limit: int | None = None) -> int:
    """Stream foods to JSON output file and return written count."""
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

    count = 0
    with open(output_file, "w", encoding="utf-8") as file:
        file.write("[")

        for resource_id, label in records:
            if limit is not None and count >= limit:
                break

            try:
                food_data = parse_food_resource(resource_id)
                print(label)
                if dataset_source := _infer_dataset_from_label(label):
                    food_data["extract_from"] = dataset_source
                    
                if food_data.keys() not in [{"id", "food_name_variation"}, {"id"}]:
                    if count > 0:
                        file.write(",\n")
                    file.write(json.dumps(food_data, ensure_ascii=False, indent=2))
                    file.flush()
                    count += 1

                LOGGER.info("Saved %s (%s) [%s]", label or "unknown", resource_id, count)
            except Exception as exc:
                LOGGER.error("Error processing %s (%s): %s", label or "unknown", resource_id, exc)

        file.write("]")

    LOGGER.info("Export finished: %s resources written to %s", count, output_file)
    return count


def fetch_foods_by_resource_ids(resource_ids: list[str], limit: int | None = None, output_file: str = OUTPUT_FILE) -> int:
    """Fetch food resources by explicit IDs and export to JSON."""
    records = [(resource_id, _get_resource_label(resource_id)) for resource_id in resource_ids]
    return _export_foods(records, output_file=output_file, limit=limit)


def fetch_and_stream_foods(
    limit: int | None = None,
    output_file: str = OUTPUT_FILE,
    class_ids: list[str] | None = None,
) -> int:
    """Fetch food resources from ORKG class filter and export to JSON."""
    target_classes = [item.strip() for item in (class_ids or _parse_class_ids_arg(None)) if item and item.strip()]
    if not target_classes:
        raise ValueError("Class ID is required in class mode. Use --class-ids CXXXX.")

    include_class = target_classes[0]
    required_classes = set(target_classes)

    foods = ORKG_CLIENT.resources.get_unpaginated(size=200, include=include_class)
    records: list[tuple[str, str]] = [
        (resource["id"], resource.get("label", ""))
        for resource in foods.content
        if required_classes.issubset(set(resource.get("classes", [])))
    ]
    return _export_foods(records, output_file=output_file, limit=limit)


def _parse_resource_ids_arg(raw_ids: str | None) -> list[str]:
    if not raw_ids:
        return DEFAULT_RESOURCE_IDS
    return [item.strip() for item in raw_ids.split(",") if item.strip()]


def _parse_class_ids_arg(raw_class_ids: str | None) -> list[str]:
    if not raw_class_ids:
        return [item.strip() for item in str(FOOD_CLASS).split(",") if item.strip()]
    return [item.strip() for item in raw_class_ids.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export food data from ORKG")
    parser.add_argument("--mode", choices=["ids", "class"], default="ids")
    parser.add_argument("--ids", help="Comma-separated resource IDs, used in ids mode")
    parser.add_argument(
        "--class-ids",
        help="Comma-separated ORKG class IDs used in class mode (e.g. C123036,C34019)",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=OUTPUT_FILE)
    args = parser.parse_args()

    LOGGER.info("Fetching food data from ORKG...")

    if args.mode == "ids":
        resource_ids = _parse_resource_ids_arg(args.ids)
        fetch_foods_by_resource_ids(resource_ids, limit=args.limit, output_file=args.output)
    else:
        fetch_and_stream_foods(
            limit=args.limit,
            output_file=args.output,
            class_ids=_parse_class_ids_arg(args.class_ids),
        )


if __name__ == "__main__":
    main()
