from src.tokenizer import Tokenizer

def run_demo():
    # Read text from data/sample.txt
    with open("data/sample.txt", "r", encoding="utf-8") as f:
        text = f.read().strip()

    tokenizer = Tokenizer()

    print("Input Text:", text)
    print("Simple Split:", tokenizer.simple_split(text))
    print("NLTK:", tokenizer.nltk_tokenize(text))
    print("spaCy:", tokenizer.spacy_tokenize(text))
    print("HuggingFace:", tokenizer.hf_tokenize(text))

if __name__ == "__main__":
    run_demo()