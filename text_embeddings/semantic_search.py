from sentence_transformers import SentenceTransformer, util


model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    query = input('Enter your sentence : ').strip()
    if not query:
        print('You did not enter an amount, please try again.')
        return

    embeddings = model.encode(
        sentences,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    query_embedding = model.encode(
        [query],
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    results = util.semantic_search(
        query_embedding,
        embeddings,
        top_k=2
    )

    print('\n', "-" * 40)
    print("Top matching sentences:")

    for result in results[0]:
        index = result['corpus_id']
        score = result['score']

        print(f"Sentence: {sentences[index]}")
        print(f"Similarity score: {score:.4f}")
        print("-" * 40)


if __name__ == '__main__':
    main()
