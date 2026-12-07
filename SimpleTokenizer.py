"""
Step 2 - A simple word-level tokenizer (V1).

Before BPE, I wanted to see the basic idea of a tokenizer:
split text -> build a vocabulary -> encode to ids -> decode back to text.
Following Raschka, "Build a Large Language Model (From Scratch)", chapter 2.
"""
import re

# Small sample text I used while learning
text = """
The first season of Indian Premiere League (IPL) was played in 2008. 
The second season was played in 2009 in South Africa. 
Last season was played in 2018 and won by Chennai Super Kings (CSK).
CSK won the title in 2010 and 2011 as well.
Mumbai Indians (MI) has also won the title 3 times in 2013, 2015 and 2017.
"""

# Split on punctuation, "--" and whitespace, but keep the separators as tokens
SPLIT_PATTERN = r'([,.:;?_!"()\']|--|\s)'


def build_vocab(text):
    """Split the text and give every unique token an id."""
    tokens = re.split(SPLIT_PATTERN, text)
    tokens = [t.strip() for t in tokens if t.strip()]  # drop empty strings and spaces
    sorted_tokens = sorted(set(tokens))
    vocab = {val: index for index, val in enumerate(sorted_tokens)}
    return vocab


class SimpleTokenizerV1:
    def __init__(self, vocab):
        self.vocab = vocab  # token -> id
        self.reverse_dict = {value: key for key, value in self.vocab.items()}  # id -> token

    def encode(self, text):
        # Same splitting as build_vocab, then map every token to its id.
        # Returns a list (not a dict) so repeated words and the order are kept.
        tokens = re.split(SPLIT_PATTERN, text)
        tokens = [t.strip() for t in tokens if t.strip()]
        encoded_list = []
        for i in tokens:
            encoded_list.append(self.vocab[i])  # KeyError for unknown words -> why V2 needs <|unk|>
        return encoded_list

    def decode(self, encoded_text):
        decoded_list = []
        for value in encoded_text:
            if value in self.reverse_dict.keys():
                decoded_list.append(self.reverse_dict[value])

        decoded = " ".join(decoded_list)

        # Remove the space before punctuation, e.g. "2008 ." -> "2008."  (lookahead)
        decoded = re.sub(r'\s(?=[,\.\)\!\?])', "", decoded)
        # Remove the space after "(", e.g. "( MI" -> "(MI"  (lookbehind)
        decoded = re.sub(r'(?<=\()\s', "", decoded)
        return decoded


if __name__ == "__main__":
    vocab = build_vocab(text)
    tok = SimpleTokenizerV1(vocab)
    encoded_text = tok.encode("The first season was played , in 2008 .")
    print(encoded_text)
    print(tok.decode(encoded_text))

    # Step 3 notes: UTF-8 bytes
    print(list("çiğdem".encode("utf-8")))  # 6 characters but 8 bytes (ç and ğ take 2 bytes)
    print(bytes([195]).decode("utf-8", errors="replace"))  # half a character -> replacement char
