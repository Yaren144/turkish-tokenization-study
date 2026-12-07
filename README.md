# Tokens: How Tokenizers Handle Turkish

I'm learning how LLMs work from scratch, starting with tokenizers. This repo is the groundwork
for my graduation project on **routing and semantic caching in multi-model LLM pipelines**.
Here I wanted to understand one thing first: *how much does a Turkish query "cost" in tokens,
and does it change from model to model?*

## How I got here

| Step | File | What I did |
| --- | --- | --- |
| 1 | `regular_expressions.py` | Learned regex, since splitting text is the first job of a tokenizer |
| 2 | `SimpleTokenizer.py` | Wrote a word-level tokenizer: vocab, `encode`, `decode` |
| 3 | `SimpleTokenizer.py` (end) | Looked at UTF-8 bytes: why byte-level BPE needs no `<|unk|>` |
| 4 | `BPETokenizer.py` | Started a BPE skeleton (paused, work in progress) |
| 5 | `build_queries.py` | Built 40 unique Turkish queries from my threshold-test pairs, translated them to English |
| 6 | `token_counting.py` | Counted tokens with 5 tokenizers and computed fertility (tokens per word) |
| 7 | `threshold_test.py` | Next: embedding similarity and cache thresholds |

## Folder structure

```
data/
  pairs.csv          24 query pairs (same meaning / misleading look-alikes)
  queries.csv        40 unique queries: Turkish, English, category
results/
  token_counts.csv   token counts per query and tokenizer
  fertility.csv      tokens per word, per tokenizer and language
```

## Findings so far

40 queries, 171 Turkish words / 293 English words.

| Tokenizer | Type | TR tokens/word | EN tokens/word |
| --- | --- | --- | --- |
| `cl100k_base` (GPT-4) | byte-level BPE | 2.76 | 1.17 |
| `o200k_base` (GPT-4o) | byte-level BPE | 2.12 | 1.17 |
| BERTurk | WordPiece | 1.85 | 1.83 |
| multilingual MiniLM | SentencePiece (XLM-R) | 1.88 | 1.27 |
| BGE-M3 | SentencePiece (XLM-R) | 1.88 | 1.27 |

- Turkish needs more tokens per word than English. The newer GPT tokenizer (`o200k`) cuts
  Turkish by ~23% while English stays the same.
- BERTurk is the best for Turkish but the worst for English: a tokenizer is efficient in the
  language it was trained on.
- MiniLM and BGE-M3 give identical counts because they share the XLM-R vocabulary.
  Different models, same tokenizer.
- How one word is split:
  - `evlerimizden` -> XLM-R: `▁ev` `lerimiz` `den` (close to the real morphology),
    BERTurk: `evleri` `##mi` `##z` `##den`
  - `üzümlerim` -> GPT tokenizers: `üz` `ü` `mler` `im` (the root is cut, because BPE follows
    frequency, not grammar)
- Misleading query pairs (e.g. "boils" vs "freezes") differ by only ~0.4 tokens on average,
  paraphrase pairs by ~2.8. They look almost the same on the surface, which is exactly
  the risk for a semantic cache.

**Why it matters for my project:** routing cost = tokens x price, and the token count must be
measured with the target model's own tokenizer. For the cache, the embedding model's
tokenizer and length limit (MiniLM: 128 tokens) decide what the model actually "sees".

## Run it

```
pip install -r requirements.txt
python token_counting.py
```

## References

- Raschka, *Build a Large Language Model (From Scratch)*, ch. 2
- Karpathy, "Let's build the GPT Tokenizer" and `minbpe`
- Petrov et al. (2023), *Language Model Tokenizers Introduce Unfairness Between Languages*
- Toraman et al. (2023), *Impact of Tokenization on Language Models: An Analysis for Turkish*
- Chen, Zaharia, Zou (2023), *FrugalGPT*
