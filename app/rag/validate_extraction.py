
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime, timezone


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "extracted_pages.jsonl"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "cleaned_pages.jsonl"
)

REPORT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "extraction_quality_report.json"
)

EXPECTED_DOCUMENT_COUNT = 30
MIN_PAGE_CHARACTERS = 50

REQUIRED_FIELDS = [
    "document_id",
    "page_number",
    "text",
]

IMPORTANT_METADATA_FIELDS = [
    "document_name",
    "document_type",
    "category",
    "version",
    "status",
    "confidentiality",
]


# --------------------------------------------------
# TEXT CLEANING
# --------------------------------------------------

def clean_text(text):
    """
    Perform conservative text cleanup.

    Do not guess or replace suspicious characters.
    Preserve meaningful line breaks and content.
    """

    if not isinstance(text, str):
        return ""

    # Remove null characters
    text = text.replace("\x00", "")

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove unnecessary horizontal whitespace
    cleaned_lines = []

    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line)
        cleaned_lines.append(line.strip())

    text = "\n".join(cleaned_lines)

    # Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# --------------------------------------------------
# SUSPICIOUS CHARACTER DETECTION
# --------------------------------------------------

def find_suspicious_characters(text):
    """
    Detect characters that may indicate PDF extraction issues.
    These are flagged, not automatically replaced.
    """

    suspicious = set()

    suspicious_patterns = {
        "\u25A0": "Black square character",
        "\uFFFD": "Unicode replacement character",
    }

    for character, description in suspicious_patterns.items():
        if character in text:
            suspicious.add(description)

    # Detect private-use Unicode characters
    for character in text:
        code = ord(character)

        if (
            0xE000 <= code <= 0xF8FF
            or 0xF0000 <= code <= 0xFFFFD
            or 0x100000 <= code <= 0x10FFFD
        ):
            suspicious.add("Private-use Unicode character")

    return sorted(suspicious)


# --------------------------------------------------
# MAIN VALIDATION PIPELINE
# --------------------------------------------------

def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    cleaned_records = []
    errors = []
    warnings = []

    document_pages = defaultdict(list)
    document_names = {}

    total_input_lines = 0
    malformed_lines = 0
    empty_pages = 0
    short_pages = 0
    suspicious_pages = 0
    missing_metadata_count = 0

    # ----------------------------------------------
    # READ AND VALIDATE JSONL
    # ----------------------------------------------

    with INPUT_FILE.open("r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            total_input_lines += 1

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:
                malformed_lines += 1

                errors.append({
                    "line": line_number,
                    "issue": "Invalid JSON",
                    "details": str(error)
                })

                continue

            # Validate required fields
            missing_fields = [
                field
                for field in REQUIRED_FIELDS
                if field not in record
                or record[field] is None
            ]

            if missing_fields:
                errors.append({
                    "line": line_number,
                    "document_id": record.get("document_id"),
                    "issue": "Missing required fields",
                    "fields": missing_fields
                })

                continue

            # Validate page number
            try:
                page_number = int(record["page_number"])

                if page_number < 1:
                    raise ValueError

            except (ValueError, TypeError):
                errors.append({
                    "line": line_number,
                    "document_id": record.get("document_id"),
                    "issue": "Invalid page number"
                })

                continue

            document_id = str(record["document_id"])

            # --------------------------------------
            # CLEAN TEXT
            # --------------------------------------

            original_text = record.get("text", "")

            if not isinstance(original_text, str):
                errors.append({
                    "line": line_number,
                    "document_id": document_id,
                    "issue": "Text field is not a string"
                })

                continue

            cleaned_text = clean_text(original_text)

            record["text"] = cleaned_text
            record["character_count"] = len(cleaned_text)

            # --------------------------------------
            # PAGE QUALITY CHECKS
            # --------------------------------------

            if not cleaned_text:
                empty_pages += 1

                warnings.append({
                    "document_id": document_id,
                    "page_number": page_number,
                    "issue": "Empty page"
                })

            elif len(cleaned_text) < MIN_PAGE_CHARACTERS:
                short_pages += 1

                warnings.append({
                    "document_id": document_id,
                    "page_number": page_number,
                    "issue": "Suspiciously short page",
                    "character_count": len(cleaned_text)
                })

            # --------------------------------------
            # SUSPICIOUS CHARACTER CHECK
            # --------------------------------------

            suspicious = find_suspicious_characters(
                cleaned_text
            )

            if suspicious:
                suspicious_pages += 1

                warnings.append({
                    "document_id": document_id,
                    "page_number": page_number,
                    "issue": "Suspicious characters detected",
                    "characters": suspicious
                })

            # --------------------------------------
            # METADATA CHECK
            # --------------------------------------

            missing_metadata = [
                field
                for field in IMPORTANT_METADATA_FIELDS
                if not record.get(field)
            ]

            if missing_metadata:
                missing_metadata_count += 1

                warnings.append({
                    "document_id": document_id,
                    "page_number": page_number,
                    "issue": "Missing metadata",
                    "fields": missing_metadata
                })

            # --------------------------------------
            # TRACK DOCUMENTS AND PAGES
            # --------------------------------------

            document_pages[document_id].append(page_number)

            document_names[document_id] = (
                record.get("document_name", "Unknown")
            )

            cleaned_records.append(record)

    # ----------------------------------------------
    # DOCUMENT AND PAGE CONSISTENCY CHECKS
    # ----------------------------------------------

    duplicate_pages = []

    for document_id, pages in document_pages.items():

        page_counts = Counter(pages)

        for page_number, count in page_counts.items():

            if count > 1:
                duplicate_pages.append({
                    "document_id": document_id,
                    "page_number": page_number,
                    "occurrences": count
                })

    if duplicate_pages:
        warnings.append({
            "issue": "Duplicate page records detected",
            "details": duplicate_pages
        })

    actual_document_count = len(document_pages)

    if actual_document_count != EXPECTED_DOCUMENT_COUNT:
        warnings.append({
            "issue": "Unexpected document count",
            "expected": EXPECTED_DOCUMENT_COUNT,
            "actual": actual_document_count
        })

    # ----------------------------------------------
    # SAVE CLEANED JSONL
    # ----------------------------------------------

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in cleaned_records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    # ----------------------------------------------
    # BUILD QUALITY REPORT
    # ----------------------------------------------

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "input_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),

        "summary": {
            "input_records": total_input_lines,
            "valid_records": len(cleaned_records),
            "malformed_records": malformed_lines,
            "documents_found": actual_document_count,
            "expected_documents": EXPECTED_DOCUMENT_COUNT,
            "total_pages": len(cleaned_records),
            "empty_pages": empty_pages,
            "short_pages": short_pages,
            "pages_with_suspicious_characters": suspicious_pages,
            "records_with_missing_metadata": missing_metadata_count,
            "duplicate_page_groups": len(duplicate_pages),
            "errors": len(errors),
            "warnings": len(warnings)
        },

        "documents": {
            document_id: {
                "document_name": document_names[document_id],
                "pages_found": len(pages),
                "page_numbers": sorted(pages)
            }
            for document_id, pages in sorted(
                document_pages.items()
            )
        },

        "errors": errors,
        "warnings": warnings
    }

    with REPORT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ----------------------------------------------
    # PRINT REPORT
    # ----------------------------------------------

    print("\nWEALTHMIND EXTRACTION QUALITY REPORT")
    print("=" * 48)

    for key, value in report["summary"].items():
        print(f"{key.replace('_', ' ').title():35}: {value}")

    print("\nOUTPUT FILES")
    print("-" * 48)
    print(f"Cleaned pages: {OUTPUT_FILE}")
    print(f"Quality report: {REPORT_FILE}")

    print("\nVALIDATION COMPLETED")


if __name__ == "__main__":
    main()
