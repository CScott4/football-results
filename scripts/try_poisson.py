import sqlite3
import pandas as pd
import numpy as np
from football.models.poisson import PoissonModel
from football.models.base import outcome_probs

con = sqlite3.connect("data/football.db")
history = pd.read_sql("SELECT * FROM matches", con)

model = PoissonModel(ridge=0.5)
model.fit(history, as_of=pd.Timestamp.today())

m = model.predict_matrix("Arsenal", "Chelsea")
print(np.round(m[:4, :4], 3))
print("home, draw, away:", [round(p, 3) for p in outcome_probs(m)])
print("unassigned mass:", round(1 - m.sum(), 4))