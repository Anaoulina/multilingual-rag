import pandas as pd
import random

from sentence_transformers.base.sampler import DefaultBatchSampler
from transformers import TrainerCallback


LANGUAGES = ["en", "fr", "ar"]


def load_training_data(path="data/translated/train.csv"):
    """Load translated training data."""
    df = pd.read_csv(path)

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

    return df


def build_training_examples(df):
    """
    Construire les exemples en conservant les trois langues.
    La langue sera choisie automatiquement à chaque époque.
    """

    examples = []

    for _, row in df.iterrows():
        examples.append({
            "query_id": row["query_id"],
            "query": row["query"],
            "query_fr": row["query_fr"],
            "query_ar": row["query_ar"],
            "positive_passage": row["positive_passage"],
        })

    return examples



class UniqueBatchSampler(DefaultBatchSampler):
    """
    Évite les faux négatifs exacts dans les batches :
    - pas de query_id répété ;
    - pas de positive_passage répété.

    Les métadonnées sont chargées une seule fois.
    Les batches sont mis en cache pour chaque époque.
    """

    def __init__(
        self,
        dataset,
        batch_size=4,
        drop_last=False,
        valid_label_columns=None,
        generator=None,
        seed=42,
    ):
        super().__init__(
            dataset,
            batch_size=batch_size,
            drop_last=drop_last,
            valid_label_columns=valid_label_columns,
            generator=generator,
            seed=seed,
        )

        required_columns = {"query_id", "positive_passage"}
        missing = required_columns - set(dataset.column_names)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        # Charger les métadonnées une seule fois.
        self.query_ids = list(dataset["query_id"])
        self.passages = list(dataset["positive_passage"])

        # Cache des batches de l'époque courante.
        self._cached_epoch = None
        self._cached_batches = None

    def set_epoch(self, epoch: int):
        """Réinitialiser le cache au début de chaque époque."""
        super().set_epoch(epoch)

        self._cached_epoch = None
        self._cached_batches = None

    def _create_batches(self):

        # Réutiliser les batches s'ils existent déjà.
        if self._cached_epoch == self.epoch:
            return self._cached_batches

        rng = random.Random(self.seed + self.epoch)

        indices = list(range(len(self.query_ids)))
        rng.shuffle(indices)

        batches = []

        while indices:
            batch = []
            used_query_ids = set()
            used_passages = set()
            remaining = []

            for position, idx in enumerate(indices):

                query_id = self.query_ids[idx]
                passage = self.passages[idx]

                can_add = (
                    len(batch) < self.batch_size
                    and query_id not in used_query_ids
                    and passage not in used_passages
                )

                if can_add:
                    batch.append(idx)
                    used_query_ids.add(query_id)
                    used_passages.add(passage)
                else:
                    remaining.append(idx)

                # Le batch est complet : conserver les indices
                # non encore parcourus pour le prochain batch.
                if len(batch) == self.batch_size:
                    remaining.extend(indices[position + 1:])
                    break

            if batch:
                batches.append(batch)

            indices = remaining

        if self.drop_last:
            batches = [
                batch for batch in batches
                if len(batch) == self.batch_size
            ]

        # Mettre les résultats en cache.
        self._cached_epoch = self.epoch
        self._cached_batches = batches

        return batches

    def __iter__(self):
        yield from self._create_batches()

    def __len__(self):
        return len(self._create_batches())



class LanguageRotationCollator:

    def __init__(self, base_collator):
        self.base_collator = base_collator
        self.language = "en"

    def __getattr__(self, name):
        return getattr(self.base_collator, name)

    def __call__(self, features):

        language_column = {
            "en": "query",
            "fr": "query_fr",
            "ar": "query_ar",
        }[self.language]

        filtered_features = [
            {
                "query": f"query: {feature[language_column]}",
                "positive_passage": f"passage: {feature['positive_passage']}",
            }
            for feature in features
        ]

        return self.base_collator(filtered_features)    





class LanguageRotationCallback(TrainerCallback):
    """
    Change la langue au début de chaque époque :
    EN -> FR -> AR -> EN -> ...
    """

    def __init__(self, collator):
        self.collator = collator

    def on_epoch_begin(self, args, state, control, **kwargs):

        epoch_number = int(state.epoch or 0)

        language = LANGUAGES[epoch_number % len(LANGUAGES)]

        self.collator.language = language

        print(
            f"\n[Language Rotation] "
            f"Epoch {epoch_number + 1}: {language.upper()}"
        )

        return control

    

