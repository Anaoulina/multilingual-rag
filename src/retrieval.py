
import faiss
import numpy as np
import pickle
from pathlib import Path


class VectorRetriever:

    def __init__(self, embedder):
        """
        Initialise le moteur de recherche vectorielle.

        Args:
            embedder: Instance de MultilingualEmbedder.
        """
        self.embedder = embedder
        self.index = None
        self.passages = []

    def build_index(self, passages):
        """
        Génère les embeddings des passages et construit
        l'index FAISS.
        """

        if not passages:
            raise ValueError("The passages list cannot be empty.")

        # 1. Générer les embeddings des passages
        embeddings = self.embedder.encode_passages(passages)

        # 2. Convertir les embeddings en float32
        # FAISS attend des vecteurs de type float32.
        embeddings = np.asarray(embeddings, dtype=np.float32)

        # 3. Créer un index FAISS
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)

        # 4. Ajouter les vecteurs dans l'index
        self.index.add(embeddings)

        # 5. Conserver les passages dans le même ordre
        self.passages = list(passages)

        print(f"FAISS index created successfully.")
        print(f"Number of passages: {self.index.ntotal}")
        print(f"Embedding dimension: {dimension}")


    def search(self, query, top_k=5):
        """
        Recherche les passages les plus similaires à une requête.
        """

        if self.index is None or self.index.ntotal == 0:
            raise ValueError("The FAISS index is empty. Build the index first.")

        if not query or not query.strip():
            raise ValueError("The query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # 1. Encoder la requête
        query_embedding = self.embedder.encode_queries([query])

        # 2. Convertir en float32
        query_embedding = np.asarray(query_embedding, dtype=np.float32)

        # 3. Limiter le nombre de résultats
        k = min(top_k, self.index.ntotal)

        # 4. Rechercher les vecteurs les plus proches
        scores, indices = self.index.search(query_embedding, k)

        # 5. Construire les résultats
        results = []

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            results.append({
                "id": int(idx),
                "passage": self.passages[idx],
                "score": float(score)
            })

        return results



    def save_index(self, index_path="models/faiss_index.bin",
                   passages_path="models/passages.pkl"):
        """
        Sauvegarde l'index FAISS et les passages associés.
        """

        if self.index is None or self.index.ntotal == 0:
            raise ValueError("Cannot save an empty FAISS index.")

        # 1. Créer le dossier de destination
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        Path(passages_path).parent.mkdir(parents=True, exist_ok=True)

        # 2. Sauvegarder l'index FAISS
        faiss.write_index(self.index, str(index_path))

        # 3. Sauvegarder les passages
        with open(passages_path, "wb") as file:
            pickle.dump(self.passages, file)

        print("Index and passages saved successfully.")



    def load_index(self, index_path="models/faiss_index.bin",
                   passages_path="models/passages.pkl"):
        """
        Charge un index FAISS existant et ses passages.
        """

        # 1. Vérifier l'existence des fichiers
        if not Path(index_path).exists():
            raise FileNotFoundError(f"Index not found: {index_path}")

        if not Path(passages_path).exists():
            raise FileNotFoundError(f"Passages not found: {passages_path}")

        # 2. Charger l'index FAISS
        self.index = faiss.read_index(str(index_path))

        # 3. Charger les passages
        # Attention : pickle doit uniquement charger des fichiers fiables.
        with open(passages_path, "rb") as file:
            self.passages = pickle.load(file)

        # 4. Vérifier la correspondance entre les deux
        if self.index.ntotal != len(self.passages):
            self.index = None
            self.passages = []
            raise ValueError("Index and passages are inconsistent.")

        print("Index and passages loaded successfully.")
        print(f"Number of passages: {self.index.ntotal}")
