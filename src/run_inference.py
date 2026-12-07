from pathlib import Path

import faiss
import nltk
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

TOP_K = 5
SIM_THRESHOLD = 0.55
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATA_DIR = Path("data")


def load_text(path):
    return Path(path).read_text(encoding="utf-8")


def resolve_book_path(book_name, books_dir=DATA_DIR / "books"):
    """Find a source text by title, ignoring filename capitalization."""
    books_dir = Path(books_dir)
    exact_path = books_dir / f"{book_name}.txt"
    if exact_path.is_file():
        return exact_path

    normalized_name = book_name.casefold()
    for candidate in books_dir.glob("*.txt"):
        if candidate.stem.casefold() == normalized_name:
            return candidate

    raise FileNotFoundError(
        f"No source text found for {book_name!r} in {books_dir}"
    )


def chunk_text(text, chunk_size=500, overlap=100):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def extract_claims(text):
    return [sentence.strip() for sentence in nltk.sent_tokenize(text) if sentence.strip()]


def build_index(chunks, model):
    if not chunks:
        raise ValueError("Cannot build a source index from empty text.")

    embeddings = model.encode(
        chunks, convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def score_claims(claims, index, model):
    """Return each claim and its best cosine-similarity score and passage."""
    results = []
    for claim in claims:
        query = model.encode(
            claim, convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32").reshape(1, -1)
        scores, indices = index.search(query, 1)
        results.append((claim, float(scores[0][0]), int(indices[0][0])))
    return results


def main():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)

    test_path = DATA_DIR / "test.csv"
    test_df = pd.read_csv(test_path)
    required_columns = {"id", "book_name", "content"}
    missing_columns = required_columns - set(test_df.columns)
    if missing_columns:
        raise ValueError(f"{test_path} is missing columns: {sorted(missing_columns)}")

    model = SentenceTransformer(MODEL_NAME)
    book_cache = {}
    labels = []
    rationales = []

    for row in test_df.itertuples(index=False):
        book_name = row.book_name
        if book_name not in book_cache:
            book_path = resolve_book_path(book_name)
            chunks = chunk_text(load_text(book_path))
            book_cache[book_name] = (chunks, build_index(chunks, model))

        chunks, index = book_cache[book_name]
        claims = extract_claims(str(row.content))
        if not claims:
            labels.append(0)
            rationales.append("No sentence-level claims were extracted.")
            continue

        claim_scores = score_claims(claims, index, model)
        minimum = min(score for _, score, _ in claim_scores)
        label = int(minimum >= SIM_THRESHOLD)
        labels.append(label)
        if label:
            rationales.append(
                f"All claims meet the similarity threshold "
                f"(minimum cosine similarity = {minimum:.2f})."
            )
        else:
            rationales.append(
                f"At least one claim is below the similarity threshold "
                f"(minimum cosine similarity = {minimum:.2f})."
            )

    test_df["label"] = labels
    test_df["rationale"] = rationales
    test_df.to_csv("results.csv", index=False)
    print(f"Wrote {len(test_df)} predictions to results.csv")


if __name__ == "__main__":
    main()
