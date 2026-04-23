# 🍽️ Experimentation for Semantic Image Annotation

This project focuses on **automatic semantic annotation of food images** and **nutritional knowledge augmentation** using multiple food datasets:

- **Food101**
- **FruitVeg81**
- **AFD**
- **UECFOOD256**

The pipeline supports:

- Food image classification  
- Nutrient prediction  
- Knowledge-augmented inference (RAG)  
- USDA-based nutritional enrichment  

---

# ⚙️ Requirements

To reproduce the experiments, we recommend the following hardware:

- **GPU**: NVIDIA RTX A3090 (24GB VRAM)
- **RAM**: 48 GB
- **CPU**: 12 cores

### Software

- **Python ≥ 3.10**

If Python is not installed:

👉 https://www.python.org/downloads/

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create your local environment file first:

```bash
cp .env.example .env
```

| Variable | Description | Default | Valid values |
|---|---|---|---|
| `EMAIL` | ORKG account email (used for authenticated ORKG client). | None | Valid email string |
| `PASSWORD` | ORKG account password (used with `EMAIL`). | None | Non-empty string |
| `ORKG_HOST` | ORKG API host URL. | `https://orkg.org` | Valid HTTP/HTTPS URL |
| `ORKG_FOOD_CLASS` | ORKG class filter(s) for food export and import. | `C34019, Contribution` | Comma-separated ORKG class IDs/labels |
| `ORKG_OUTPUT_FILE` | Output JSON path for ORKG export. | `food_from_scientific_paper.json` | Valid writable file path |
| `ORKG_SPARQL_ENDPOINT` | ORKG SPARQL endpoint URL. | `https://orkg.org/triplestore` | Valid HTTP/HTTPS URL |
| `USDA_KEY` | USDA FoodData Central API key. | None | Valid USDA API key |
| `USDA_BASE_URL` | USDA API base URL. | `https://api.nal.usda.gov/fdc/v1` | Valid HTTP/HTTPS URL |
| `BASE_IMAGE_URL` | Base URL prepended to image paths in USDA enrichment flow. | None | Valid HTTP/HTTPS URL |
| `OPENAI_API_KEY` | OpenAI API key for LLM-based matching/classification flows. | None | Valid OpenAI API key |
| `PINECONE_API_KEY` | Pinecone API key for vector index access. | None | Valid Pinecone API key |
| `HUB_TOKEN` | Hugging Face Hub token (push/login). | None | Valid Hugging Face token |
| `REPO_NAME` | Hugging Face repository name for publishing. | None | `<namespace>/<repo_name>` |

## Project Structure

```text
.
├── evaluation/                 # Evaluation scripts and metrics
├── finetuning/                 # Model training scripts
├── import/                     # Backward-compatible CLI entrypoints
├── inference/                  # Classification & nutrient prediction
├── push_to_hub/                # HuggingFace model publishing tools
├── retrieve/                   # Data retrieval entrypoints
├── src/
│   ├── application/            # Business logic (use cases)
│   │   └── orkg/
│   │       ├── food_import_service.py    # Import USDA-enriched data into ORKG
│   │       └── food_retrieve_service.py  # Retrieve/export food data from ORKG
│   ├── config/                 # Centralized settings/environment
│   │   ├── settings.py
│   │   ├── utils.py            # Compatibility wrapper
│   │   └── sparql_client.py    # Compatibility wrapper
│   └── infrastructure/         # External clients/adapters
│       └── clients/
│           ├── orkg_client.py
│           └── sparql_client.py
└── tools/                      # Utility functions
```

## Architecture Notes

- **Import pipeline** (USDA JSON -> ORKG) lives in `src/application/orkg/food_import_service.py`.
- **Retrieve pipeline** (ORKG -> JSON export) lives in `src/application/orkg/food_retrieve_service.py`.
- **Infrastructure code** (API clients) lives in `src/infrastructure/clients/`.
- **Configuration** is centralized in `src/config/settings.py`.

## Fine-Tuning
The finetuning folder contains the code used to fine-tune the food classification model.

You can launch the training process with the following command:

you can run the code by run this command in your terminal
```bash
python finetuning/train_classifier.py \
  --model_name microsoft/beit-base-patch16-384 \
  --data_dir dataset/image/merged \
  --output_dir ./model_saved/beit-food-389-v2 \
  --epochs 8 \
  --batch_size 32 \
  --lr 5e-5 \
  --weight_decay 0.01 \
  --warmup_ratio 0.05 \
  --fp16
```

## Inference
The inference folder contain to file: one for classify food image and the other to predict nutrient from food image.

### Inference for classify food image
To classify and evaluate our food images test dataset, you can run the following command

```bash
python inference/food_classifier.py \
  --model-dir ./path_to_model_name \
  --data-dir path_to_test_data \
  --result-dir results \
  --mode semantic
```
or 
```bash
python inference/food_classifier.py \
  --model-dir ./path_to_model_name \
  --data-dir dpath_to_test_data\
  --result-dir results \
  --limit 500
```
the mode argument can only take two values semantic(in case your dataset is UECFOOD) and strict for the other dataset.

### Inference for nutrient generation 
  - Without Knowledge augmentation
      ```bash
      python inference/nutrient_generator.py \
    --index-name icml-paper \
    --input-file dataset/multimodal/not_merged/test/fruitveg81_test.json \
    --output-file results/falcon/beit/not_rag/fruitveg81.csv \
    --mode no_rag \
    --selective
    ```
  - With Knowledge Augmentation
    ```bash
    python inference/nutrient_generator.py \
    --index-name icml-paper \
    --input-file dataset/multimodal/not_merged/test/fruitveg81_test.json \
    --output-file results/falcon/beit/rag/fruitveg81.csv \
    --mode rag \
    --selective
    ```
  - Case: Ablation Study
    ```bash
    python inference/nutrient_generator.py \
    --index-name icml-paper \
    --input-file dataset/multimodal/not_merged/test/fruitveg81_test.json \
    --output-file results/falcon/beit/40/fruitveg81.csv \
    --mode no_rag \
    --selective \
    --ablation \
    --rag-ratio 0.4
    ```

  - case: Baseline with clip-based approach(semantic searc)
    ```bash
    python inference/nutrient_generator.py \
    --index-name icml-paper \
    --input-file dataset/multimodal/not_merged/test/fruitveg81_test.json \
    --output-file results/falcon/beit/semantic_search/fruitveg81.csv \
    --mode semantic_search
    ```

## Retrieval
This folder contains one folder one fold to get nutrient data from USDA 

you can run this command to if you want to perform this task
```bash
python retrieve/get_from_usda.py \
  --dataset fruitveg81 \
  --output-file json/fruitveg81_usda.json \
  --fruit-veg \
  --image-base-url https://my-bucket/fruitveg81/
```

### ORKG retrieval/export

Use the retrieve entrypoint to export food resources from ORKG:

```bash
python retrieve/get_from_orkg.py --mode ids --ids R717607,R723954 --output food.json
```

or

```bash
python retrieve/get_from_orkg.py --mode class --class-ids C34019 --output food.json
```

### ORKG import

Use the import entrypoint to push USDA-enriched JSON data into ORKG:

```bash
python import/orkg_import.py
```

Note: default import dataset path and range are currently defined in `src/application/orkg/food_import_service.py`.
