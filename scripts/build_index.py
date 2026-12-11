
import pandas as pd

from src.embeddings import MultilingualEmbedder
from src.retrieval import VectorRetriever


def load_corpus():
    """
    Charge les passages des trois splits et supprime
    les doublons exacts.
    """

    splits = ["train", "validation", "test"]
    all_passages = []

    for split in splits:
        file_path = f"data/translated/{split}.csv"

        df = pd.read_csv(file_path)

        passages = (
            df["positive_passage"]
            .dropna()
            .astype(str)
            .str.strip()
            .tolist()
        )

        all_passages.extend(
            passage for passage in passages if passage
        )

        print(f"{split}: {len(passages)} passages loaded")

    # Supprimer les doublons tout en conservant l'ordre
    unique_passages = list(dict.fromkeys(all_passages))

    print("\nCorpus statistics:")
    print(f"Total passages: {len(all_passages)}")
    print(f"Unique passages: {len(unique_passages)}")
    print(f"Duplicates removed: {len(all_passages) - len(unique_passages)}")

    return unique_passages


def main():

    # 1. Charger le corpus documentaire
    passages = load_corpus()

    # 2. Charger le modèle multilingue
    embedder = MultilingualEmbedder()

    # 3. Initialiser le moteur de recherche
    retriever = VectorRetriever(embedder)

    # 4. Construire l'index FAISS
    retriever.build_index(passages)

    # 5. Sauvegarder l'index et les passages
    retriever.save_index()

    print("\nCorpus indexing completed successfully!")


if __name__ == "__main__":
    main()
