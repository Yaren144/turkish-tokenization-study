"""
Step 6 - Compare how different tokenizers handle Turkish vs English.

For 40 queries (Turkish + my English translations) I count tokens with 5 tokenizers
and compute "fertility" = tokens per word. Higher fertility = more tokens for the
same text = higher API cost and the context window fills faster.

Outputs:
  results/token_counts.csv  -> token counts per query
  results/fertility.csv     -> tokens per word, per tokenizer and language
"""
import tiktoken
import pandas as pd
from transformers import AutoTokenizer

# Load every tokenizer once (loading inside the loop would be slow)
cl100k = tiktoken.get_encoding("cl100k_base")  # GPT-4 / GPT-3.5, byte-level BPE
o200k = tiktoken.get_encoding("o200k_base")    # GPT-4o, byte-level BPE
berturk = AutoTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")  # Turkish WordPiece
minilm = AutoTokenizer.from_pretrained("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
bge_m3 = AutoTokenizer.from_pretrained("BAAI/bge-m3")
# minilm and bge_m3 both use the XLM-RoBERTa vocabulary -> they give the same counts

# One "text -> token count" function per tokenizer, so the loop below stays the same.
# HF tokenizers add [CLS]/[SEP] or <s>/</s> by default, so I turn that off.
COUNTERS = {
    "cl100k_base": lambda t: len(cl100k.encode(t)),
    "berturk": lambda t: len(berturk.encode(t, add_special_tokens=False)),
    "o200k_base": lambda t: len(o200k.encode(t)),
    "minilm": lambda t: len(minilm.encode(t, add_special_tokens=False)),
    "bge_m3": lambda t: len(bge_m3.encode(t, add_special_tokens=False)),
}


def show_splits(word):
    """Print how each tokenizer splits one word (e.g. 'evlerimizden')."""
    print("cl100k_base:", [cl100k.decode([i]) for i in cl100k.encode(word)])
    print("o200k_base: ", [o200k.decode([i]) for i in o200k.encode(word)])
    print("berturk:    ", berturk.tokenize(word))
    print("minilm:     ", minilm.tokenize(word))
    print("bge_m3:     ", bge_m3.tokenize(word))


def main():
    df = pd.read_csv("data/queries.csv")
    # Clean first, then measure (trailing spaces were adding extra tokens)
    df["query_tr"] = df["query_tr"].str.strip()
    df["query_en"] = df["query_en"].str.strip()

    # One column per tokenizer and language, e.g. "o200k_base_tr"
    for k, v in COUNTERS.items():
        df[f"{k}_tr"] = df["query_tr"].apply(v)
        df[f"{k}_en"] = df["query_en"].apply(v)

    df["word_count_tr"] = df["query_tr"].apply(lambda text: len(text.split()))
    df["word_count_en"] = df["query_en"].apply(lambda text: len(text.split()))

    # Fertility is one number per tokenizer + language, so it goes into its own table
    rows = []
    for k in COUNTERS:
        for lang in ["tr", "en"]:
            tokens = df[f"{k}_{lang}"].sum()
            words = df[f"word_count_{lang}"].sum()
            rows.append({
                "tokenizer": k,
                "lang": lang,
                "tokens": tokens,
                "words": words,
                "fertility": round(tokens / words, 2),
            })

    fertility = pd.DataFrame(rows)
    fertility.to_csv("results/fertility.csv", index=False)
    df.to_csv("results/token_counts.csv", index=False)


if __name__ == "__main__":
    main()
    show_splits("evlerimizden")
    show_splits("üzümlerim")
