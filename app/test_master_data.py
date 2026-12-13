import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = PROJECT_ROOT / "datasets" / "aureus_master_business_data.json"

with open(DATA_FILE, "r", encoding="utf-8") as file:
    data = json.load(file)

print("Company:", data["company"]["short_name"])
print("Products:", len(data["products"]))
print("Documents:", len(data["document_inventory"]))

print("\nProduct names:")

for product in data["products"]:
    print("-", product["product_name"])

print("\nFirst five documents:")

for document in data["document_inventory"][:5]:
    print(document["document_id"], "-", document["document_name"])