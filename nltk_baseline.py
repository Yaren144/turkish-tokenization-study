"""
Extra - A quick look at a ready-made word tokenizer (NLTK) on random English text.
I used this at the very start to see what "tokenization" output looks like.
"""
import nltk
from faker import Faker
from nltk.tokenize import word_tokenize

nltk.download("punkt_tab")  # needed only the first time

fake = Faker("en_US")
english_text = fake.text(max_nb_chars=150)  # random paragraph with punctuation
print(english_text)

print("NLTK tokens:", word_tokenize(english_text))
