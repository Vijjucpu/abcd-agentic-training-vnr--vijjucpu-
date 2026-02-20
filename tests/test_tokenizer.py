import unittest
from src.tokenizer import Tokenizer

class TestTokenizer(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer()
        # Load text from sample file
        with open("data/sample.txt", "r", encoding="utf-8") as f:
            self.text = f.read().strip()

    def test_simple_split(self):
        tokens = self.tokenizer.simple_split(self.text)
        self.assertTrue(len(tokens) > 0)

    def test_nltk_tokenize(self):
        tokens = self.tokenizer.nltk_tokenize(self.text)
        self.assertIn("Artificial", tokens)

    def test_spacy_tokenize(self):
        tokens = self.tokenizer.spacy_tokenize(self.text)
        self.assertIn("Data", tokens)

    def test_hf_tokenize(self):
        tokens = self.tokenizer.hf_tokenize(self.text)
        self.assertIn("science", tokens)

if __name__ == "__main__":
    unittest.main()