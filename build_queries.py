"""
Step 5 - Build the query set for the experiments.

My threshold test already had 24 query pairs (data/pairs.csv).
I collected all unique queries from both columns into data/queries.csv,
then added the English translations and a category by hand.

Note: running this again overwrites queries.csv (the manual columns would be lost).
"""
import pandas as pd

df = pd.read_csv("data/pairs.csv")

# Put query_a and query_b under each other, remove duplicates -> 40 unique queries
df = pd.concat([df["query_a"], df["query_b"]], ignore_index=True)
df = df.drop_duplicates()
df = df.reset_index().rename(columns={"index": "id", 0: "query_tr"})

print(df.head())
print(df.columns)

df.to_csv("data/queries.csv", index=False)
