"""
Step 4 (work in progress) - Byte-level BPE tokenizer skeleton.

Not implemented yet. I paused here and moved on to comparing real tokenizers
(token_counting.py), because that part is what my graduation project needs.
Plan: start from 256 byte values, merge the most frequent pair again and again.
Reference: Karpathy, "Let's build the GPT Tokenizer" / minbpe.
"""


class BPETokenizer:
    def __init__(self):
        self.merges = {}  # (int, int) -> int
        self.vocab = {}   # int -> bytes

    def _get_stats(self, ids):
        # TODO: count consecutive pairs -> {(a, b): count}
        ...

    def _merge(self, ids, pair, new_id):
        # TODO: replace every occurrence of `pair` in ids with new_id
        ...

    def train(self, text, vocab_size):
        ids = list(text.encode("utf-8"))
        # TODO: repeat vocab_size - 256 times: find the most frequent pair, merge it, save it in merges
        # TODO: build self.vocab (new token = bytes of the two parts joined)
        ...

    def encode(self, text):
        # TODO: apply the merges in the same order they were learned
        ...

    def decode(self, ids):
        # TODO: join the bytes and decode with utf-8 (errors="replace")
        ...


# Test goal: tok.decode(tok.encode(text)) == text
