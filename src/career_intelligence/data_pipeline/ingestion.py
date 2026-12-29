from pathlib import Path
from career_intelligence.config import PROJECT_ROOT
import pandas as pd

RAW_DIR_ONET = PROJECT_ROOT / "data/raw/onet"
RAW_DIR_BLS = PROJECT_ROOT / "data/raw/bls"


def inspect_file(file_path):
    """Read a CSV or Excel file and inspect its contents."""
    print(f"\n{'=' * 70}")
    print(f"File: {file_path.name}")

    try:
        suffix = file_path.suffix.lower()

        if suffix == ".csv":
            df = pd.read_csv(file_path, encoding="utf-8-sig")

            print("Format: CSV")
            print("Shape:", df.shape)
            print("\nColumns:")
            print(df.columns.tolist())
            print("\nSample:")
            print(df.head(3))

        elif suffix in [".xlsx", ".xls"]:
            excel_file = pd.ExcelFile(file_path)

            print("Format: Excel")
            print("Sheets:", excel_file.sheet_names)

            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(
                    file_path,
                    sheet_name=sheet_name
                )

                print(f"\n--- Sheet: {sheet_name} ---")
                print("Shape:", df.shape)
                print("\nColumns:")
                print(df.columns.tolist())
                print("\nSample:")
                print(df.head(3))

        else:
            print(f"Skipping unsupported file type: {suffix}")

    except Exception as error:
        print(f"Could not read file: {error}")


def inspect_folder(folder_path):
    """Inspect all supported files in a folder."""
    print(f"\n\nINSPECTING FOLDER: {folder_path}")

    if not folder_path.exists():
        print("Folder not found. Check the folder path.")
        return

    files = sorted(
        file for file in folder_path.iterdir()
        if file.is_file()
    )

    if not files:
        print("No files found in this folder.")
        return

    for file_path in files:
        inspect_file(file_path)


# Inspect O*NET data
inspect_folder(RAW_DIR_ONET)

# Inspect BLS data
inspect_folder(RAW_DIR_BLS)
