
from pathlib import Path

import pandas as pd

from src.translation import NLLBTranslator


# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = ROOT_DIR / "data" / "translated"

# Datasets to translate
SPLITS = ["train", "validation", "test"]

# Translation configuration
BATCH_SIZE = 1
SAVE_EVERY = 25


def translate_split(translator, split, batch_size=BATCH_SIZE):
    """
    Translate one dataset split into French and Arabic.
    Existing translations are preserved to allow resuming.
    """

    input_path = INPUT_DIR / f"{split}.csv"
    output_path = OUTPUT_DIR / f"{split}.csv"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    # Resume from an existing output file if available
    if output_path.exists():
        df = pd.read_csv(output_path)
        print(f"\nResuming {split} from existing translated file.")
    else:
        df = pd.read_csv(input_path)

    if "query" not in df.columns:
        raise ValueError(
            f"The column 'query' is missing from {input_path}"
        )

    print(f"\n{'=' * 50}")
    print(f"Processing {split}: {len(df)} queries")
    print(f"{'=' * 50}")

    # Translate into French and Arabic
    languages = {
        "fr": "query_fr",
        "ar": "query_ar",
    }

    for language, column in languages.items():

        if column not in df.columns:
            df[column] = ""

        df[column] = df[column].fillna("").astype(str)

        # Translate only queries that have not yet been translated
        missing_indices = df.index[
            df[column].str.strip().eq("")
        ].tolist()

        if not missing_indices:
            print(f"{language.upper()} translations already complete.")
            continue

        print(
            f"\nTranslating {len(missing_indices)} queries "
            f"into {language.upper()}..."
        )

        for batch_number, start in enumerate(
            range(0, len(missing_indices), batch_size),
            start=1
        ):
            indices = missing_indices[start:start + batch_size]

            texts = (
                df.loc[indices, "query"]
                .fillna("")
                .astype(str)
                .tolist()
            )

            translations = translator.translate_batch(
                texts,
                language
            )

            df.loc[indices, column] = translations

            # Save periodically to avoid losing progress
            if batch_number % SAVE_EVERY == 0:
                df.to_csv(output_path, index=False)
                print(
                    f"Progress saved: "
                    f"{min(start + batch_size, len(missing_indices))}"
                    f"/{len(missing_indices)}"
                )

        # Save after completing each language
        df.to_csv(output_path, index=False)

        print(f"{language.upper()} translation completed.")

    print(f"\nSaved dataset: {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Check all input files before loading the model
    for split in SPLITS:
        input_path = INPUT_DIR / f"{split}.csv"

        if not input_path.exists():
            raise FileNotFoundError(
                f"Missing input dataset: {input_path}"
            )

    # Load the translation model only once
    translator = NLLBTranslator()

    # Translate each split independently
    for split in SPLITS:
        translate_split(translator, split)

    print("\nAll datasets have been translated successfully!")


if __name__ == "__main__":
    main()
