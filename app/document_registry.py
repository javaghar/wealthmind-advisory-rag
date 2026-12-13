import json
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

MASTER_DATA_PATH = (
    PROJECT_ROOT / "datasets" / "aureus_master_business_data.json"
)

KNOWLEDGE_BASE_PATH = PROJECT_ROOT / "knowledge_base"

OUTPUT_PATH = (
    PROJECT_ROOT / "datasets" / "document_registry.json"
)

# Known document-specific status overrides.
# Gamma documents are drafts, as indicated in their PDFs.

DOCUMENT_OVERRIDES = {
    "WM-PROD-007": {"status": "draft"},
    "WM-PROD-008": {"status": "draft"},
    "WM-PROD-009": {"status": "draft"},
}

RETRIEVABLE_STATUSES = {"active", "draft"}

def load_master_data():
    """Load the master business data JSON."""

    if not MASTER_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Master data file not found: {MASTER_DATA_PATH}"
        )

    with open(MASTER_DATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def find_document_pdf(document_id):
    """Find a PDF using its unique document ID."""

    matches = list(
        KNOWLEDGE_BASE_PATH.rglob(f"{document_id}*.pdf")
    )

    if len(matches) == 0:
        return None, "PDF missing"

    if len(matches) > 1:
        return None, "Duplicate PDFs found"

    return matches[0], None


def build_registry():
    """Build document registry from master data and PDF files."""

    master_data = load_master_data()

    document_control = master_data["company"]["document_control"]
    inventory = master_data["document_inventory"]

    registry = []
    issues = []

    for document in inventory:

        document_id = document["document_id"]

        pdf_path, error = find_document_pdf(document_id)

        override = DOCUMENT_OVERRIDES.get(document_id, {})

        status = override.get(
            "status",
            document_control["default_status"]
        )

        entry = {
            "document_id": document_id,
            "document_name": document["document_name"],
            "filename": pdf_path.name if pdf_path else None,
            "file_path": (
                str(pdf_path.relative_to(PROJECT_ROOT))
                if pdf_path else None
            ),
            "document_type": document["document_type"],
            "category": document["category"],
            "product": document["product"],
            "department": document["department"],
            "owner": document["owner"],
            "version": document_control["default_version"],
            "effective_date": document_control[
                "default_effective_date"
            ],
            "review_date": document_control[
                "default_review_date"
            ],
            "status": status,
            "confidentiality": "internal",
            "retrieval_enabled": (
                status in RETRIEVABLE_STATUSES
            ),
        }
        registry.append(entry)

        if error:
            issues.append(f"{document_id}: {error}")

    return registry, issues

def export_registry():
    """Save registry as a JSON file."""

    registry, issues = build_registry()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(registry, file, indent=4, ensure_ascii=False)

    print("\nWEALTHMIND DOCUMENT REGISTRY")
    print("-" * 40)
    print(f"Total documents: {len(registry)}")
    print(
        "Retrieval enabled:",
        sum(item["retrieval_enabled"] for item in registry)
    )

    print("\nDocument categories:")

    for category in [
        "product",
        "policy",
        "advisor_manual",
        "operations",
    ]:
        count = sum(
            item["document_type"] == category
            for item in registry
        )
        print(f"{category}: {count}")

    if issues:
        print("\nISSUES FOUND:")
        for issue in issues:
            print("-", issue)
    else:
        print("\nAll 30 PDF files were found exactly once.")

    print(f"\nRegistry saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    export_registry()
