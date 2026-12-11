
from src.translation import NLLBTranslator

print("Starting NLLB test...", flush=True)

translator = NLLBTranslator()

print("\nTesting French translation...", flush=True)

result_fr = translator.translate_batch(
    ["What is machine learning?"],
    "fr"
)

print("French:", result_fr, flush=True)

print("\nTesting Arabic translation...", flush=True)

result_ar = translator.translate_batch(
    ["What is machine learning?"],
    "ar"
)

print("Arabic:", result_ar, flush=True)

print("\nNLLB test completed successfully!")
