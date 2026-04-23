import os
from dotenv import load_dotenv

load_dotenv()

EMAIL = os.getenv("EMAIL")
PASSWORD = os.getenv("PASSWORD")

ORKG_HOST = os.getenv("ORKG_HOST", "https://orkg.org")
ORKG_FOOD_CLASS = os.getenv("ORKG_FOOD_CLASS", "C34019, Contribution")
ORKG_OUTPUT_FILE = os.getenv("ORKG_OUTPUT_FILE", "food_from_scientific_paper.json")
ORKG_SPARQL_ENDPOINT = os.getenv("ORKG_SPARQL_ENDPOINT", "https://orkg.org/triplestore")

HEADERS = {"Accept": "application/sparql-results+json"}

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
