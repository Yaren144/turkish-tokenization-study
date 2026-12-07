"""
Step 1 - Regex practice.

The first part of a tokenizer is splitting text into pieces, so I started with regex.
Each pattern below is one exercise I did on a small sample text.
"""
import re

text = """
The first season of Indian Premiere League (IPL) was played in 2008. 
The second season was played in 2009 in South Africa. 
Last season was played in 2018 and won by Chennai Super Kings (CSK).
CSK won the title in 2010 and 2011 as well.
Mumbai Indians (MI) has also won the title 3 times in 2013, 2015 and 2017.
"""

# 4-digit years: [1-9] is one digit, \d{3} three more
print(re.findall(r"[1-9]\d{3}", text))

# Abbreviations: 2+ capital letters as a whole word (\b = word boundary)
print(re.findall(r"\b[A-Z]{2,}\b", text))

# Text inside parentheses, without the parentheses (the group is returned)
print(re.findall(r"\(([A-Z]{2,})\)", text))

# Replace every year with a placeholder
print(re.sub(r"\b\d{4}\b", "<YIL>", text))

# Split for a tokenizer: the group keeps the separators in the list
result = re.split(r'([,.:;?_!"()\']|--|\s)', "Hello, world. Is this-- a test?")
print(result)  # ['Hello', ',', '', ' ', 'world', ...]  -> empty strings between separators

tokens = [t.strip() for t in result if t.strip()]
print(tokens)  # ['Hello', ',', 'world', '.', 'Is', 'this', '--', 'a', 'test', '?']
