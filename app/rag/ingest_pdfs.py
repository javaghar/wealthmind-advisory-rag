
import json
from pathlib import Path

from pypdf import PdfReader


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REGISTRY_PATH = PROJECT_ROOT / "datasets" / "document_registry.json"

OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "extracted_pages.jsonl"


# --------------------------------------------------
# TEXT EXTRACTION
# --------------------------------------------------

def extract_pdf_pages(pdf_path):
    """
    Extract text from a PDF page by page.

    Returns:
        List of dictionaries containing page number and text.
    """

    reader = PdfReader(str(pdf_path))

    if reader.is_encrypted:
        raise ValueError("PDF is encrypted and cannot be read.")

    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        # Basic cleanup
        text = text.replace("\x00", "")
        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        text = text.strip()

        extracted_pages.append({
            "page_number": page_number,
            "text": text,
            "character_count": len(text)
        })

    return extracted_pages


# --------------------------------------------------
# LOAD DOCUMENT REGISTRY
# --------------------------------------------------

def load_registry():

    if not REGISTRY_PATH.exists():
        raise FileNotFoundError(
            f"Registry not found: {REGISTRY_PATH}"
        )

    with open(REGISTRY_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# MAIN INGESTION FUNCTION
# --------------------------------------------------

def run_ingestion():

    registry = load_registry()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    total_documents = 0
    successful_documents = 0
    total_pages = 0
    empty_pages = 0
    failed_documents = []

    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:

        for document in registry:

            if not document.get("retrieval_enabled", False):
                continue

            total_documents += 1

            document_id = document["document_id"]

            pdf_path = PROJECT_ROOT / document["file_path"]

            print(f"\nProcessing: {document_id}")

            if not pdf_path.exists():
                failed_documents.append(
                    f"{document_id}: PDF file not found"
                )
                continue

            try:

                pages = extract_pdf_pages(pdf_path)

                if not pages:
                    failed_documents.append(
                        f"{document_id}: PDF has no pages"
                    )
                    continue

                successful_documents += 1

                for page in pages:

                    if not page["text"]:
                        empty_pages += 1

                    record = {
                        "document_id": document_id,
                        "document_name": document["document_name"],
                        "document_type": document["document_type"],
                        "category": document["category"],
                        "product": document["product"],
                        "department": document["department"],
                        "owner": document["owner"],
                        "version": document["version"],
                        "status": document["status"],
                        "confidentiality": document["confidentiality"],
                        "source_file": document["filename"],
                        "page_number": page["page_number"],
                        "text": page["text"],
                        "character_count": page["character_count"]
                    }

                    output.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )

                    total_pages += 1

                print(
                    f"  Extracted {len(pages)} pages successfully"
                )

            except Exception as error:

                failed_documents.append(
                    f"{document_id}: {str(error)}"
                )

                print(f"  ERROR: {error}")

    # --------------------------------------------------
    # INGESTION REPORT
    # --------------------------------------------------

    print("\n" + "=" * 45)
    print("WEALTHMIND PDF EXTRACTION REPORT")
    print("=" * 45)

    print(f"Documents in registry: {len(registry)}")
    print(f"Documents attempted: {total_documents}")
    print(f"Documents successful: {successful_documents}")
    print(f"Total pages extracted: {total_pages}")
    print(f"Pages with no extractable text: {empty_pages}")
    print(f"Failed documents: {len(failed_documents)}")

    if failed_documents:
        print("\nFAILED DOCUMENTS:")

        for error in failed_documents:
            print("-", error)

    print(f"\nOutput saved to: {OUTPUT_FILE}")


# --------------------------------------------------
# EXECUTION
# --------------------------------------------------

if __name__ == "__main__":
    run_ingestion()
