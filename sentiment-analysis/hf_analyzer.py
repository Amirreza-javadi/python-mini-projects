from transformers import pipeline


class Analyzer:
    def __init__(self):
        self.labels = ["positive", "negative", "neutral"]

        self.classifier = pipeline(
            "zero-shot-classification",
            model="typeform/distilbert-base-uncased-mnli"
        )

    def sentiment_analysis(self, text):
        result = self.classifier(
            text,
            candidate_labels=self.labels
        )

        scores = dict(zip(result["labels"], result["scores"]))

        return {
            "sentiment": result["labels"][0],
            "scores": scores
        }

    def chat(self):
        print("Sentiment Analyzer")

        user_input = input("Enter text: ").strip()

        if not user_input:
            print('Please enter a value.')
            return

        result = self.sentiment_analysis(user_input)

        print(f"\nPredicted Sentiment: {result['sentiment']}")
        print("\nSentiment Scores:")

        for label, score in result["scores"].items():
            print(f"{label.capitalize()}: {score * 100:.2f}%")

        print()


def main():
    analyzer = Analyzer()
    analyzer.chat()


if __name__ == "__main__":
    main()
