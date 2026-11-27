"""Creates SYNTHETIC weekly prices for demo purposes only (NOT real findings).
Anchored on the real 2026-06-18 prevailing prices from data/actual_sample_2026-06-18.csv."""
import numpy as np, pandas as pd
real = pd.read_csv("data/actual_sample_2026-06-18.csv")
items = ["Tomato","Red Onion, Local","Tilapia","Galunggong, Local","Whole Chicken","Well Milled 1-19% Bran Streak",
         "Chicken Egg White, Medium","Ampalaya","Carrots, Local","Pork Belly (Liempo)"]
rng = np.random.default_rng(42); weeks = pd.date_range(end="2026-06-18", periods=104, freq="7D"); rows=[]
for it in items:
    r = real[real.commodity == it].iloc[0]; n=len(weeks); t=np.arange(n)
    vol = 0.045 if r.commodity_group in ("Lowland Vegetables","Highland Vegetables","Spices") else 0.02
    walk = np.cumsum(rng.normal(0, vol, n)) + 0.06*np.sin(2*np.pi*t/52)
    p = r.prevailing_price*np.exp(walk - walk[-1])
    for d, v in zip(weeks, p):
        v = round(float(v), 2); rows.append([d.date(), r.commodity_group, it, r.unit, round(v*.9,2), round(v*1.1,2), v])
pd.DataFrame(rows, columns=["date","commodity_group","commodity","unit","low_price","high_price","prevailing_price"]).to_csv("data/demo_weekly_prices_SYNTHETIC.csv", index=False)
