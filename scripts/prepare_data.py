
from src.data_preparation import (
    load_msmarco_dataset,
    extract_positive_pairs,
    clean_data,
    split_data,
    save_splits
)


def main():
    # 1. Load MS MARCO dataset
    print("Loading MS MARCO dataset...")
    samples = load_msmarco_dataset(
        split="train",
        num_samples=10_000
    )
    print(f"Loaded queries: {len(samples)}")

    # 2. Extract positive query-passage pairs
    print("\nExtracting positive pairs...")
    positive_pairs = extract_positive_pairs(samples)
    print(f"Positive pairs: {len(positive_pairs)}")

    # 3. Clean the extracted data
    print("\nCleaning data...")
    cleaned_pairs = clean_data(positive_pairs)
    print(f"Cleaned pairs: {len(cleaned_pairs)}")

    # 4. Split data into train, validation and test
    print("\nSplitting data...")
    train_data, val_data, test_data = split_data(cleaned_pairs)

    # 5. Save the datasets
    print("\nSaving datasets...")
    save_splits(train_data, val_data, test_data)

    print("\nData preparation completed successfully!")


if __name__ == "__main__":
    main()
