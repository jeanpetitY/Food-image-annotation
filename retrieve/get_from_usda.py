"""
USDA Food Data Enrichment Service

This module provides a complete pipeline for enriching
food classification datasets with nutritional information
retrieved from the USDA FoodData Central API.

The system integrates:
- Local JSON caching
- LLM-based semantic validation
- Automatic dataset enrichment
"""

import argparse
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

# Add project root to PYTHONPATH
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from openai import OpenAI
from pydantic import BaseModel
from transformers import  AutoTokenizer, pipeline
import torch

# ---------------------------------------------------------------------
# Environment Setup
# ---------------------------------------------------------------------

load_dotenv()

USDA_API_KEY = os.getenv("USDA_KEY")
USDA_BASE_URL = os.getenv("USDA_BASE_URL", "https://api.nal.usda.gov/fdc/v1")
BASE_IMAGE_URL = os.getenv("BASE_IMAGE_URL")


if USDA_API_KEY is None:
    raise EnvironmentError("USDA_KEY is missing in environment variables.")


load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

class Response(BaseModel):
    response: str
    
fruitveg81_labels = os.listdir("dataset/image/not_merged/fruitveg81/train")
food101_labels = os.listdir("dataset/image/not_merged/food101/train")
uecfood256_labels = os.listdir("dataset/image/not_merged/uecfood256/train")
afd_labels = os.listdir("dataset/image/not_merged/AFD/train")
    
def load_client(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return pipeline(
        "text-generation",
        model=model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        max_new_tokens=64,
        temperature=0.7,
        top_p=0.95,
        top_k=50,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id,
        use_cache=True,
    )

    

class AskFoodSearch:
    def __init__(self, model_name="tiiuae/Falcon3-7B-Instruct"):
        self.client =  OpenAI(api_key=OPENAI_API_KEY)
        self.model_name = model_name
    
    def choose_message(self, prompt, is_gpt=True):
        return (
            [
                {
                    "role": "system",
                    "content": "You are a food science assistant."
                    "Your task is to check whether two food labels refer to the same food item"
                    "Respond ONLY with a JSON object containing the key 'response'."
                    "The value MUST be either 'yes' or 'no'."
                    "Do not include explanations."
                },
                {"role": "user", "content": prompt},
            ]
            if is_gpt
            else [
                {
                    "role": "system",
                    "content": "You are a food science assistant."
                    "Your task is to check whether two food labels refer to the same food item"
                    # "Respond ONLY with a JSON object containing the key 'response'."
                    "The value MUST be either 'yes' or 'no'."
                    "Do not include explanations."
                },
                {"role": "user", "content": prompt},
            ]
        )
        
    def ask_if_food_is_fruit_or_vegetable(self, label):
        messages = [
            {
                "role": "system",
                "content": "You are a food science assistant."
                "Your task is to determine whether a given food label refers to a fruit or a vegetable."
                "Respond ONLY with a JSON object containing the key 'response'."
                "The value MUST be either 'fruit' or 'vegetable'."
                "Do not include explanations."
            },
            {"role": "user", "content": f"Is this food a fruit or vegetable? '{label}'"},
        ]
        if self.model_name in ["gpt-4o-mini", "gpt-3.5-turbo"]:
            completion = self.client.beta.chat.completions.parse(
                model=self.model_name,
                messages=messages,
                response_format=Response
            )
            return completion.choices[0].message.parsed.response
        else:
            pipe = load_client(self.model_name)
            response = pipe(messages)
            return response[0]['generated_text'][2]['content'].strip().strip('.')
    
    def use_gpt4(self, label_1: str, label_2: str):

        prompt = f"Are these two food labels semantically equivalent? '{label_1}' and '{label_2}'"
        completion = self.client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=self.choose_message(prompt),
            response_format=Response
        )
        return completion.choices[0].message.parsed.response
    
    def use_free_model(self, label_1: str, label_2: str):
        pipe = load_client(self.model_name)
        prompt = f"Are these two food labels semantically equivalent? '{label_1}' and '{label_2}'"
        messages = self.choose_message(prompt, is_gpt=False)
        response = pipe(messages)
        return response[0]['generated_text'][2]['content'].strip().strip('.')
    

    def update_food_file_with_food_type(
        self,
        input_file_path: str,
        output_file_path: str,
        label_field: str = "food_class",
        output_key: str = "food_type"
    ):
        """
        Stream-process a JSON file containing a list of food items,
        classify each food as fruit or vegetable using the LLM,
        and write each updated item immediately to the output file.
        """

        # 1. Load input file
        with open(input_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("Input JSON must be a list of food objects")

        # 2. Open output file and start JSON array
        with open(output_file_path, "w", encoding="utf-8") as out:
            out.write("[\n")

            first_item = True

            for item in data:
                if label := item.get(label_field):
                    try:
                        result = self.ask_if_food_is_fruit_or_vegetable(label)
                        print(f"[INFO] Classified '{label}' as '{result}'")
                        item[output_key] = result
                    except Exception as e:
                        print(f"[WARNING] Failed to classify '{label}': {e}")
                        item[output_key] = None
                else:
                    item[output_key] = None

                # Write comma if not the first element
                if not first_item:
                    out.write(",\n")
                else:
                    first_item = False

                # Write the item immediately
                json.dump(item, out, ensure_ascii=False, indent=2)

                # Force flush to disk (important for long runs)
                out.flush()

            # 3. Close JSON array
            out.write("\n]")

        print(f"File updated incrementally: {output_file_path}")


# ---------------------------------------------------------------------
# Main Service Class
# ---------------------------------------------------------------------

class USDAFoodEnrichmentService:
    """
    Service for enriching food labels with USDA nutritional data.

    Features:
    - Intelligent search with LLM validation
    - Local JSON cache
    - Automatic progress persistence
    - Image URL generation
    """

    def __init__(
        self,
        asker: AskFoodSearch,
        cache_file: str = "usda_cache.json"
    ) -> None:
        """
        Initialize the USDA enrichment service.

        Args:
            asker (AskFoodSearch): LLM validation client.
            cache_file (str): Path to local cache file.
        """

        self.asker = asker
        self.api_key = USDA_API_KEY
        self.base_url = USDA_BASE_URL

        self.cache_file = cache_file
        self.cache: Dict[str, dict] = self._load_cache()

        self.search_calls = 0
        self.detail_calls = 0

    # -----------------------------------------------------------------
    # Label Processing
    # -----------------------------------------------------------------

    @staticmethod
    def normalize_label(label: str) -> str:
        """
        Normalize a label for filenames and identifiers.

        Args:
            label (str): Raw food label.

        Returns:
            str: Normalized label.
        """

        label = label.lower().strip()
        label = label.replace("&", "and")

        label = re.sub(r"[ \-_/']", "_", label)
        label = re.sub(r"[^a-z0-9_]", "", label)
        label = re.sub(r"_+", "_", label)

        return label.strip("_")

    @staticmethod
    def format_query(label: str) -> str:
        """
        Convert label to USDA search format.

        Args:
            label (str): Dataset label.

        Returns:
            str: Formatted query.
        """

        return label.replace("_", " ").title()

    # -----------------------------------------------------------------
    # Image Handling
    # -----------------------------------------------------------------

    def build_image_url(
        self,
        label: str,
        base_url: Optional[str] = None
    ) -> str:
        """
        Build standardized image URL.

        Args:
            label (str): Food label.
            base_url (str): Image base path.

        Returns:
            str: Full image URL.
        """

        if base_url is None:
            base_url = f"{BASE_IMAGE_URL}/fruitveg81/"

        normalized = self.normalize_label(label)

        return f"{base_url}{normalized}.jpg"

    # -----------------------------------------------------------------
    # Cache Management
    # -----------------------------------------------------------------

    def _load_cache(self) -> Dict[str, dict]:
        """
        Load local cache.

        Returns:
            Dict[str, dict]: Cache dictionary.
        """

        if not os.path.exists(self.cache_file):
            return {}

        try:
            with open(self.cache_file, "r", encoding="utf-8") as file:
                return json.load(file)
        except json.JSONDecodeError:
            return {}

    def _save_cache(self) -> None:
        """
        Persist cache to disk.
        """

        with open(self.cache_file, "w", encoding="utf-8") as file:
            json.dump(
                self.cache,
                file,
                indent=2,
                ensure_ascii=False
            )

    # -----------------------------------------------------------------
    # USDA API Interaction
    # -----------------------------------------------------------------

    def search_food(
        self,
        query: str,
        is_fruit_veg: bool = False
    ) -> Optional[int]:
        """
        Search food using intelligent validation.

        Args:
            query (str): Search query.
            is_fruit_veg (bool): Enable raw food mode.

        Returns:
            Optional[int]: FDC ID if found.
        """

        if is_fruit_veg:
            query = f"{query}, raw"

        if query in self.cache:
            return self.cache[query].get("fdc_id")

        endpoint = f"{self.base_url}/foods/search"

        params = {
            "api_key": self.api_key,
            "query": query,
            "pageSize": 1,
        }

        response = requests.get(endpoint, params=params)

        self.search_calls += 1

        if response.status_code != 200:
            self.cache[query] = {"fdc_id": None}
            self._save_cache()
            return None

        foods = response.json().get("foods", [])

        if not foods:
            self.cache[query] = {"fdc_id": None}
            self._save_cache()
            return None

        top_food = foods[0]
        fdc_id = top_food["fdcId"]
        description = top_food.get("description")

        if is_fruit_veg:
            self.cache[query] = {
                "fdc_id": fdc_id,
                "name": description
            }
            self._save_cache()

            return fdc_id

        verdict = self.asker.use_gpt4(query, description)

        if verdict.lower() == "yes":

            self.cache[query] = {
                "fdc_id": fdc_id,
                "name": description
            }

            self._save_cache()

            return fdc_id

        self.cache[query] = {"fdc_id": None}
        self._save_cache()

        return None

    def get_food_details(self, fdc_id: int) -> Optional[Dict]:
        """
        Retrieve food nutritional details.

        Args:
            fdc_id (int): FoodData Central ID.

        Returns:
            Optional[Dict]: Food details.
        """

        endpoint = f"{self.base_url}/food/{fdc_id}"

        params = {"api_key": self.api_key}

        response = requests.get(endpoint, params=params)

        self.detail_calls += 1

        if response.status_code != 200:
            return None

        data = response.json()

        nutrients = [
            {
                "name": n["nutrient"].get("name"),
                "value": n.get("amount"),
                "unit": n["nutrient"].get("unitName"),
            }
            for n in data.get("foodNutrients", [])
            if "nutrient" in n
        ]

        if data.get("ingredients"):

            ingredients = [
                item.strip()
                for item in data["ingredients"].split(",")
            ]

        else:

            ingredients = [
                item.strip()
                for f in data.get("inputFoods", [])
                for item in f.get(
                    "ingredientDescription", ""
                ).split(",")
                if item.strip()
            ]

        return {
            "fdc_id": fdc_id,
            "portion": "100 g",
            "description": data.get("description"),
            "ingredients": ingredients,
            "nutrients": nutrients,
            "source_url": (
                f"https://fdc.nal.usda.gov/food-details/"
                f"{fdc_id}/nutrients"
            ),
        }

    # -----------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------

    @staticmethod
    def load_output(file_path: str) -> List[Dict]:
        """
        Load existing output file.

        Args:
            file_path (str): JSON path.

        Returns:
            List[Dict]: Loaded data.
        """

        if not os.path.exists(file_path):
            return []

        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def save_output(data: List[Dict], file_path: str) -> None:
        """
        Save enriched dataset.

        Args:
            data (List[Dict]): Dataset.
            file_path (str): Output path.
        """

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(
                data,
                file,
                indent=2,
                ensure_ascii=False
            )

    # -----------------------------------------------------------------
    # Data Construction
    # -----------------------------------------------------------------

    def build_food_entry(
        self,
        label: str,
        details: Dict,
        image_base_url: Optional[str]
    ) -> Dict:
        """
        Build standardized food entry.

        Args:
            label (str): Dataset label.
            details (Dict): USDA details.
            image_base_url (str): Image base URL.

        Returns:
            Dict: Food entry.
        """

        image_url = self.build_image_url(
            label,
            image_base_url
        )

        return {
            "food_class": label,
            "portion": details["portion"],
            "usda_name": details["description"],
            "description": details["description"],
            "ingredients": details["ingredients"],
            "nutrients": details["nutrients"],
            "usda_source": details["source_url"],
            "image": image_url,
        }

    # -----------------------------------------------------------------
    # Retrieval Pipeline
    # -----------------------------------------------------------------

    def retrieve_food(
        self,
        label: str,
        is_fruit_veg: bool
    ) -> Optional[Dict]:
        """
        Retrieve full food information.

        Args:
            label (str): Food label.
            is_fruit_veg (bool): Raw food mode.

        Returns:
            Optional[Dict]: Food details.
        """

        query = self.format_query(label)

        fdc_id = self.search_food(query, is_fruit_veg)

        if not fdc_id:
            return None

        return self.get_food_details(fdc_id)

    def process_dataset(
        self,
        labels: List,
        output_file: str,
        is_fruit_veg: bool = False,
        image_base_url: Optional[str] = None,
    ) -> None:
        """
        Process a dataset and enrich labels.

        Args:
            labels (List): Dataset labels.
            output_file (str): Output JSON file.
            is_fruit_veg (bool): Raw food mode.
            image_base_url (str): Image base path.
        """

        enriched = self.load_output(output_file)

        processed = {
            item["food_class"]
            for item in enriched
        }

        total = len(labels)

        print(f"Processing {total} food items...")

        for index, label in enumerate(labels, start=1):

            if label in processed:
                continue

            query = self.format_query(label)

            print(f"[{index}/{total}] {query}")

            details = self.retrieve_food(
                label,
                is_fruit_veg
            )

            if details is None:
                continue

            entry = self.build_food_entry(
                label,
                details,
                image_base_url
            )

            enriched.append(entry)

            self.save_output(enriched, output_file)

            time.sleep(0.5)

        print(f"Saved {len(enriched)} entries to {output_file}")


# ---------------------------------------------------------------------
# Application Entry Point
# ---------------------------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="USDA Food Dataset Enrichment Service"
    )

    # ---------------- Dataset Selection ----------------
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["uecfood256", "food101", "afd", "fruitveg81"],
        help="Predefined dataset to enrich"
    )

    parser.add_argument(
        "--food-labels",
        type=str,
        help="Path of the image dataset folder containing a list of food labels"
    )

    # ---------------- Output ----------------
    parser.add_argument(
        "--output-file",
        type=str,
        required=True,
        help="Path to output enriched JSON file"
    )

    parser.add_argument(
        "--cache-file",
        type=str,
        default="usda_cache.json",
        help="Path to local cache file"
    )

    parser.add_argument(
        "--image-base-url",
        type=str,
        default=None,
        help="Base URL for images"
    )

    parser.add_argument(
        "--fruit-veg",
        action="store_true",
        help="Enable raw fruit/vegetable mode"
    )

    args = parser.parse_args()

    # ---------------- Dataset Loading ----------------
    if args.dataset:
        if args.dataset == "uecfood256":
            labels = uecfood256_labels
        elif args.dataset == "food101":
            labels = food101_labels
        elif args.dataset == "afd":
            labels = afd_labels
        elif args.dataset == "fruitveg81":
            labels = fruitveg81_labels
        else:
            raise ValueError("Unsupported dataset.")
    elif args.food_labels:
        labels = os.listdir(args.food_labels)
    else:
        raise ValueError(
            "You must specify either --dataset or --food-labels"
        )

    # ---------------- Service Init ----------------
    asker = AskFoodSearch()

    service = USDAFoodEnrichmentService(
        asker=asker,
        cache_file=args.cache_file
    )

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    # ---------------- Run Pipeline ----------------
    service.process_dataset(
        labels=labels,
        output_file=args.output_file,
        is_fruit_veg=args.fruit_veg,
        image_base_url=args.image_base_url
    )

    print("\nEnrichment pipeline completed successfully.")
