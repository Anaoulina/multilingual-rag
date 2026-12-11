
import pandas as pd
import numpy as np

from pathlib import Path

from src.embeddings import MultilingualEmbedder
from src.retrieval import VectorRetriever


def load_test_data():
    """Load and group test queries with their relevant passages."""

    df = pd.read_csv("data/translated/test.csv")

    required_columns = [
        "query_id",
        "query",
        "query_fr",
        "query_ar",
        "positive_passage",
    ]

    missing = set(required_columns) - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    grouped = (
        df.groupby("query_id", sort=False)
        .agg(
            query=("query", "first"),
            query_fr=("query_fr", "first"),
            query_ar=("query_ar", "first"),
            relevant_passages=(
                "positive_passage",
                lambda values: {
                    str(value).strip()
                    for value in values.dropna()
                    if str(value).strip()
                },
            ),
        )
        .reset_index()
    )

    return grouped


def evaluate_language(retriever, data, language, query_column, top_k=5):
    """Evaluate retrieval for one language."""

    queries = data[query_column].fillna("").astype(str).tolist()

    if any(not query.strip() for query in queries):
        raise ValueError(f"Empty queries found in {language}.")

    # Encode all queries in batches using the E5 query prefix.
    embeddings = retriever.embedder.encode_queries(queries)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Search all queries at once.
    scores, indices = retriever.index.search(
        embeddings,
        min(top_k, retriever.index.ntotal),
    )

    details = []

    for i, row in data.iterrows():
        relevant_passages = row["relevant_passages"]

        relevant_ranks = []

        for rank, idx in enumerate(indices[i], start=1):
            if idx == -1:
                continue

            retrieved_passage = retriever.passages[int(idx)]

            if retrieved_passage in relevant_passages:
                relevant_ranks.append(rank)

        first_relevant_rank = (
            min(relevant_ranks) if relevant_ranks else None
        )

        hit_at_1 = int(first_relevant_rank == 1)

        hit_at_5 = int(
            first_relevant_rank is not None
            and first_relevant_rank <= 5
        )

        reciprocal_rank = (
            1 / first_relevant_rank
            if first_relevant_rank is not None
            else 0.0
        )

        details.append({
            "query_id": row["query_id"],
            "language": language,
            "query": queries[i],
            "first_relevant_rank": first_relevant_rank,
            "hit_at_1": hit_at_1,
            "hit_at_5": hit_at_5,
            "reciprocal_rank_at_5": reciprocal_rank,
        })

    details_df = pd.DataFrame(details)

    metrics = {
        "language": language,
        "number_of_queries": len(details_df),
        "Hit@1": details_df["hit_at_1"].mean(),
        "Hit@5": details_df["hit_at_5"].mean(),
        "MRR@5": details_df["reciprocal_rank_at_5"].mean(),
    }

    return metrics, details_df


def main():
    print("Loading test data...")
    test_data = load_test_data()

    print(f"Number of unique test queries: {len(test_data)}")

    print("\nLoading multilingual model and FAISS index...")
    embedder = MultilingualEmbedder()
    retriever = VectorRetriever(embedder)
    retriever.load_index()

    languages = {
        "EN": "query",
        "FR": "query_fr",
        "AR": "query_ar",
    }

    all_metrics = []
    all_details = []

    for language, query_column in languages.items():
        print(f"\nEvaluating {language}...")

        metrics, details = evaluate_language(
            retriever,
            test_data,
            language,
            query_column,
            top_k=5,
        )

        all_metrics.append(metrics)
        all_details.append(details)

        print(f"Queries: {metrics['number_of_queries']}")
        print(f"Hit@1: {metrics['Hit@1']:.4f}")
        print(f"Hit@5: {metrics['Hit@5']:.4f}")
        print(f"MRR@5: {metrics['MRR@5']:.4f}")

    # Save results
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(all_metrics)
    details_df = pd.concat(all_details, ignore_index=True)

    metrics_path = results_dir / "baseline_metrics.csv"
    details_path = results_dir / "baseline_details.csv"

    metrics_df.to_csv(metrics_path, index=False)
    details_df.to_csv(details_path, index=False)

    print("\n" + "=" * 50)
    print("BASELINE EVALUATION SUMMARY")
    print("=" * 50)
    print(metrics_df.to_string(index=False))

    print(f"\nMetrics saved to: {metrics_path}")
    print(f"Detailed results saved to: {details_path}")


if __name__ == "__main__":
    main()
