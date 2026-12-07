import nltk
from sentence_transformers import SentenceTransformer

from run_inference import (
    DATA_DIR,
    MODEL_NAME,
    SIM_THRESHOLD,
    TOP_K,
    build_index,
    chunk_text,
    extract_claims,
    load_text,
    resolve_book_path,
    score_claims,
)


def main():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    book_name = "The Count of Monte Cristo"
    narrative = (
        "Edmond Dantès was trusted by his peers and showed leadership early "
        "in his career."
    )

    book_path = resolve_book_path(book_name)
    chunks = chunk_text(load_text(book_path))
    model = SentenceTransformer(MODEL_NAME)
    index = build_index(chunks, model)

    claims = extract_claims(narrative)
    if not claims:
        print("No sentence-level claims were extracted.")
        return

    scored = score_claims(claims, index, model)
    print(f"Source: {book_path.name}")
    print(f"Decision threshold: cosine similarity >= {SIM_THRESHOLD:.2f}")

    for claim, score, chunk_index in scored:
        label = "consistent" if score >= SIM_THRESHOLD else "inconsistent"
        print(f"\nClaim: {claim}")
        print(f"Decision: {label} (cosine similarity: {score:.3f})")
        print("Retrieved passage:")
        print(chunks[chunk_index].replace("\n", " ")[:500])

    overall = all(score >= SIM_THRESHOLD for _, score, _ in scored)
    print(f"\nNarrative label: {'consistent' if overall else 'inconsistent'}")


if __name__ == "__main__":
    main()
