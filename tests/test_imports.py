
def test_data_preparation_imports():
    from src.data_preparation import (
        load_msmarco_dataset,
        extract_positive_pairs,
        clean_data,
        split_data,
        save_splits,
    )

    assert callable(load_msmarco_dataset)
    assert callable(extract_positive_pairs)
    assert callable(clean_data)
    assert callable(split_data)
    assert callable(save_splits)


def test_translation_import():
    from src.translation import NLLBTranslator

    assert NLLBTranslator is not None


def test_embeddings_import():
    from src.embeddings import MultilingualEmbedder

    assert MultilingualEmbedder is not None


def test_retrieval_import():
    from src.retrieval import VectorRetriever

    assert VectorRetriever is not None
