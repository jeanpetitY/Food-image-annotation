import requests

from src.config.settings import HEADERS, ORKG_SPARQL_ENDPOINT


def execute_sparql_query(query: str):
    """Send SPARQL query to ORKG and return result."""
    response = requests.get(f"{ORKG_SPARQL_ENDPOINT}?query={query}", headers=HEADERS)

    if response.status_code == 200:
        return response.json()

    # sourcery skip: raise-specific-error
    raise Exception(f"SPARQL error: {response.status_code}, {response.text}")
