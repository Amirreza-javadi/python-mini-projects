from sentence_transformers import SentenceTransformer, util


model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def find_closest(query, sentences):
    if not sentences:
        raise ValueError("The sentences list cannot be empty.")

    closest_index = 0
    closest_score = -1

    embeddings = model.encode(
        sentences,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    query_embedding = model.encode(
        query,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    for index, vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_embedding).item()

        if similarity > closest_score:
            closest_index = index
            closest_score = similarity

    return sentences[closest_index], closest_score


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    query = input('Enter your sentence : ').strip()
    if not query:
        print('You did not enter a sentence, please try again.')
        return

    closest_sentence, score = find_closest(query, sentences)

    print('-' * 30)
    for sentence, index in enumerate(sentences, start=1):
        print(f'{sentence}. {index}\n')
    print('-' * 30)
    print(f"Query: {query}")
    print(f"Closest sentence: {closest_sentence}")
    print(f"Similarity Score: {score:.4f}")
    print('-' * 30)




if __name__ == '__main__':
    main()
