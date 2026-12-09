# -*- coding: iso-8859-1 -*-
import pandas as pd
from pathlib import Path

ENCODING = "ISO-8859-1"
BASE_DIR = Path(__file__).resolve().parent

def replace_german_number_words(text):
    input = text.split()
    output = []
    vocabulary = ["zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"]
    for token in input:
        if token in vocabulary:
            output.append(str(vocabulary.index(token)+2))
        else:
            output.append(token)

    output = " ".join(output)
    return output

def replace_numbers_in_csv(infile, outfile = None):
    df = pd.read_csv(infile, encoding=ENCODING)
    df["text"] = df["text"].apply(replace_german_number_words)

    if outfile == None:
        outfile = infile

    df.to_csv(outfile, index=False, encoding=ENCODING)

def main():
    infile = BASE_DIR / "small_dataset"/ "metadata.csv"

    replace_numbers_in_csv(infile)

if __name__ == "__main__":
    main()