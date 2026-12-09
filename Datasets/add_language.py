# -*- coding: iso-8859-1 -*-
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

infile = BASE_DIR / "metadata.csv"
outfile = BASE_DIR / "metadata.csv"

df = pd.read_csv(infile)

df.insert(2, "language", "de")

df.to_csv(outfile, index=False)