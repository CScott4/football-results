"""Predict one fixture with the goals-only Poisson model."""
import sqlite3
import sys

import numpy as np
import pandas as pd

from football.models.base import outcome_probs
from football.models.poisson import PoissonModel

home, away = sys.argv[1], sys.argv[2]

con = sqlite3.connect("data/football.db")
history = pd.read_sql("SELECT * FROM matches", con)

model = PoissonModel(ridge=0.5, window_months=12)
model.fit(history, as_of=pd.Timestamp.today())

m = model.predict_matrix(home, away)
hw, d, aw = outcome_probs(m)

print(f"{home} v {away}")
print(f"Home win {hw:.1%}   Draw {d:.1%}   Away win {aw:.1%}")

i, j = np.unravel_index(m.argmax(), m.shape)
print(f"Most likely score: {i}-{j} ({m[i, j]:.1%})")