
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import pandas as pd
from pathlib import Path

def load_msmarco_dataset(
    split="train",
    num_samples=10_000,
):
    """
    Load a subset of the MS MARCO dataset using streaming.

    Args:
        split: Dataset split to load.
        num_samples: Maximum number of queries to retrieve.

    Returns:
        A list containing the retrieved examples.
    """

    dataset = load_dataset(
        "microsoft/ms_marco",
        "v1.1",
        split=split,
        streaming=True,
    )

    samples = []

    for sample in dataset:
        samples.append(sample)

        if len(samples) >= num_samples:
            break

    return samples



def extract_positive_pairs(samples):
    """
    Extract relevant query-passage pairs from MS MARCO.

    Args:
        samples: List of raw MS MARCO examples.

    Returns:
        A list of dictionaries containing query_id,
        query, and positive_passage.
    """

    positive_pairs = []

    for sample in samples:
        query_id = sample["query_id"]
        query = sample["query"]

        passages = sample["passages"]
        passage_texts = passages["passage_text"]
        selected_flags = passages["is_selected"]

        for passage, is_selected in zip(
            passage_texts,
            selected_flags
        ):
            if is_selected == 1:
                positive_pairs.append({
                    "query_id": query_id,
                    "query": query,
                    "positive_passage": passage
                })

    return positive_pairs



def clean_data(positive_pairs):
    """
    Clean query-passage pairs by removing empty values
    and duplicate pairs.

    Args:
        positive_pairs: List of extracted positive pairs.

    Returns:
        A cleaned list of positive pairs.
    """

    cleaned_pairs = []
    seen_pairs = set()

    for pair in positive_pairs:
        query = pair["query"]
        passage = pair["positive_passage"]

        # Remove missing or empty text
        if not isinstance(query, str) or not isinstance(passage, str):
            continue

        query = query.strip()
        passage = passage.strip()

        if not query or not passage:
            continue

        # Remove duplicate query-passage pairs
        pair_key = (pair["query_id"], query, passage)

        if pair_key in seen_pairs:
            continue

        seen_pairs.add(pair_key)

        cleaned_pairs.append({
            "query_id": pair["query_id"],
            "query": query,
            "positive_passage": passage
        })

    return cleaned_pairs


def split_data(positive_pairs, random_state=42):
    """
    Split query-passage pairs into train, validation and test sets.

    All pairs belonging to the same query_id stay in the same split.
    """

    # Get unique query IDs
    query_ids = sorted({
        pair["query_id"] for pair in positive_pairs
    })

    # Split: 80% train, 20% temporary
    train_ids, temp_ids = train_test_split(
        query_ids,
        test_size=0.2,
        random_state=random_state
    )

    # Split temporary data into 10% validation and 10% test
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.5,
        random_state=random_state
    )

    # Assign pairs according to their query IDs
    train_data = [
        pair for pair in positive_pairs
        if pair["query_id"] in train_ids
    ]

    val_data = [
        pair for pair in positive_pairs
        if pair["query_id"] in val_ids
    ]

    test_data = [
        pair for pair in positive_pairs
        if pair["query_id"] in test_ids
    ]

    return train_data, val_data, test_data

def save_splits(train_data, val_data, test_data):
    """
    Save train, validation and test datasets as CSV files.
    """

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(train_data).to_csv(
        output_dir / "train.csv",
        index=False
    )

    pd.DataFrame(val_data).to_csv(
        output_dir / "validation.csv",
        index=False
    )

    pd.DataFrame(test_data).to_csv(
        output_dir / "test.csv",
        index=False
    )

    print("Datasets saved successfully!")
    print(f"Train: {len(train_data)} samples")
    print(f"Validation: {len(val_data)} samples")
    print(f"Test: {len(test_data)} samples")