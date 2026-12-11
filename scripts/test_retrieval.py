
import pandas as pd

from src.embeddings import MultilingualEmbedder
from src.retrieval import VectorRetriever


def main():
    # Charger les données de test
    df = pd.read_csv("data/translated/test.csv")

    # Regrouper les passages positifs par question
    grouped = df.groupby(
        ["query_id", "query", "query_fr", "query_ar"]
    )["positive_passage"].apply(list).reset_index()

    # Sélectionner 5 questions
    samples = grouped.head(5)

    # Charger le modèle et l'index
    embedder = MultilingualEmbedder()
    retriever = VectorRetriever(embedder)
    retriever.load_index()

    languages = {
        "EN": "query",
        "FR": "query_fr",
        "AR": "query_ar"
    }

    for _, row in samples.iterrows():
        print("\n" + "=" * 70)
        print("Query ID:", row["query_id"])

        relevant_passages = set(row["positive_passage"])

        for language, column in languages.items():
            query = row[column]

            results = retriever.search(query, top_k=5)

            # Rechercher les passages positifs dans le Top 5
            found_ranks = [
                rank
                for rank, result in enumerate(results, start=1)
                if result["passage"] in relevant_passages
            ]

            print(f"\n[{language}] {query}")

            if found_ranks:
                print("Relevant passage found at rank:", min(found_ranks))
            else:
                print("No relevant passage found in Top 5")

            for rank, result in enumerate(results, start=1):
                print(
                    f"{rank}. Score={result['score']:.4f} | "
                    f"{result['passage'][:150]}"
                )


if __name__ == "__main__":
    main()
