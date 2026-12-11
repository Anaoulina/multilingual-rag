
import sys
from pathlib import Path

import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.data_collator import (
    SentenceTransformerDataCollator,
)
from sentence_transformers.sentence_transformer.losses import (
    MultipleNegativesRankingLoss,
)

# --------------------------------------------------
# 1. Configuration des chemins
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.train import (
    load_training_data,
    build_training_examples,
    UniqueBatchSampler,
    LanguageRotationCollator,
    LanguageRotationCallback,
)


# --------------------------------------------------
# 2. Configuration de l'entraînement
# --------------------------------------------------

MODEL_NAME = "intfloat/multilingual-e5-small"

OUTPUT_DIR = ROOT_DIR / "models" / "multilingual-e5-finetuned"
FINAL_MODEL_DIR = OUTPUT_DIR / "final"

BATCH_SIZE = 4
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5
MAX_LENGTH = 256

SEED = 42


# --------------------------------------------------
# 3. Chargement du modèle
# --------------------------------------------------

def load_model():

    print("\n========== MODEL LOADING ==========")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    model = SentenceTransformer(
        MODEL_NAME,
        device=device,
    )

    model.max_seq_length = MAX_LENGTH

    print("Model loaded successfully.")
    print("Embedding dimension:", model.get_embedding_dimension())
    print("Maximum sequence length:", model.max_seq_length)

    return model


# --------------------------------------------------
# 4. Préparation du dataset
# --------------------------------------------------

def prepare_dataset():

    print("\n========== DATASET PREPARATION ==========")

    df = load_training_data()

    examples = build_training_examples(df)

    dataset = Dataset.from_list(examples)

    print("Training examples:", len(dataset))
    print("Dataset columns:", dataset.column_names)

    required_columns = [
        "query_id",
        "query",
        "query_fr",
        "query_ar",
        "positive_passage",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataset.column_names
    ]

    if missing_columns:
        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    print("Dataset validation: OK")

    return dataset


# --------------------------------------------------
# 5. Création du collator
# --------------------------------------------------

def prepare_collator(model):

    print("\n========== COLLATOR PREPARATION ==========")

    base_collator = SentenceTransformerDataCollator(
        preprocess_fn=model.preprocess,
        valid_label_columns=[],
        max_length=MAX_LENGTH,
    )

    collator = LanguageRotationCollator(base_collator)

    print("Language rotation collator created.")

    return collator


# --------------------------------------------------
# 6. Vérification de la loss
# --------------------------------------------------

def validate_loss(model, collator, loss_function, dataset):

    print("\n========== LOSS VALIDATION ==========")

    # Utiliser deux exemples pour tester le calcul contrastif.
    sample_features = [
        dataset[i]
        for i in range(min(BATCH_SIZE, len(dataset)))
    ]

    # Préparer le batch avec le collator.
    batch = collator(sample_features)

    # Transformer les colonnes aplaties en features.
    features, labels = SentenceTransformerTrainer.collect_features(
        None,
        batch,
    )

    print("Number of feature groups:", len(features))
    print("Labels:", labels)

    if len(features) != 2:
        raise ValueError(
            f"Expected 2 feature groups, got {len(features)}"
        )

    # Vérifier la présence des entrées principales.
    for index, feature in enumerate(features):

        if "input_ids" not in feature:
            raise ValueError(
                f"Feature group {index} has no input_ids."
            )

    # Déplacer les features sur le même appareil que le modèle.
    device = model.device

    features = [
        {
            key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in feature.items()
        }
        for feature in features
    ]

    # Déplacer également les labels s'ils existent.
    if labels is not None:
        labels = labels.to(device)

    print("Model device:", device)
    print("Query input device:", features[0]["input_ids"].device)
    print("Passage input device:", features[1]["input_ids"].device)

    # Calcul de la loss.
    model.zero_grad()

    loss_value = loss_function(features, labels)

    print("Loss:", loss_value.item())

    if not torch.isfinite(loss_value):
        raise ValueError("Loss is not finite.")

    # Vérifier la rétropropagation.
    loss_value.backward()

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    if not gradients:
        raise ValueError("No gradients were computed.")

    has_nonzero_gradient = any(
        gradient.abs().sum().item() > 0
        for gradient in gradients
    )

    print("Number of parameters with gradients:", len(gradients))
    print("Non-zero gradients:", has_nonzero_gradient)

    if not has_nonzero_gradient:
        raise ValueError("All gradients are zero.")

    # Nettoyer les gradients avant l'entraînement.
    model.zero_grad()

    print("Loss validation: SUCCESS")


# --------------------------------------------------
# 7. Configuration du Trainer
# --------------------------------------------------

def create_trainer(model, train_dataset, loss, collator):

    print("\n========== TRAINER CONFIGURATION ==========")

    language_callback = LanguageRotationCallback(collator)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(OUTPUT_DIR),

        num_train_epochs=NUM_EPOCHS,

        per_device_train_batch_size=BATCH_SIZE,

        learning_rate=LEARNING_RATE,

        warmup_ratio=0.1,

        fp16=False,
        bf16=False,

        dataloader_num_workers=0,

        remove_unused_columns=False,

        batch_sampler=UniqueBatchSampler,

        dataloader_drop_last=False,

        save_strategy="epoch",

        logging_strategy="steps",
        logging_steps=100,

        report_to="none",

        seed=SEED,
    )

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        loss=loss,
        data_collator=collator,
        callbacks=[language_callback],
    )

    print("Trainer created successfully.")

    return trainer


# --------------------------------------------------
# 8. Entraînement
# --------------------------------------------------

def train():

    print("\n========================================")
    print(" MULTILINGUAL RAG - FINE-TUNING")
    print("========================================")

    # Charger le modèle pré-entraîné.
    model = load_model()

    # Charger les données.
    train_dataset = prepare_dataset()

    # Créer la fonction de loss.
    loss = MultipleNegativesRankingLoss(
        model=model,
    )

    # Créer le collator avec rotation des langues.
    collator = prepare_collator(model)

    # Vérifier la loss avant l'entraînement.
    validate_loss(
        model=model,
        collator=collator,
        loss_function=loss,
        dataset=train_dataset,
    )

    # Créer le Trainer.
    trainer = create_trainer(
        model=model,
        train_dataset=train_dataset,
        loss=loss,
        collator=collator,
    )

    # Lancer le fine-tuning.
    print("\n========== TRAINING START ==========")

    trainer.train()

    # Sauvegarder le modèle final.
    FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(FINAL_MODEL_DIR))

    print("\n========== TRAINING COMPLETED ==========")
    print("Final model saved to:", FINAL_MODEL_DIR)


# --------------------------------------------------
# 9. Main
# --------------------------------------------------

if __name__ == "__main__":

    train()
