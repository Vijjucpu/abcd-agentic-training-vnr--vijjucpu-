import nltk
from nltk.tokenize import word_tokenize
import spacy
from transformers import AutoTokenizer

# Download required NLTK resources quietly
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

class Tokenizer:
    def __init__(self):
        self.spacy_model = spacy.load("en_core_web_sm")
        self.hf_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    def simple_split(self, text):
        return text.split()

    def nltk_tokenize(self, text):
        return word_tokenize(text)

    def spacy_tokenize(self, text):
        doc = self.spacy_model(text)
        return [token.text for token in doc if not token.is_space]

    def hf_tokenize(self, text):
        return self.hf_tokenizer.tokenize(text)