"""Henter kurshistorikk for univers A (svenske aksjer vi aldri har testet) til utvalgsfri test.
Skriver oos_A_adj.csv.gz, oos_A_ohlcv.csv.gz og oos_A_ref.csv.gz (valuta og indekser)."""
import os, shutil, time
import pandas as pd
import yfinance as yf

START = "2005-01-01"
OUT = "oos-test"
os.makedirs(OUT, exist_ok=True)
for f in ("universe_A.txt", "prereg.json"):
    if os.path.exists(f):
        shutil.copy(f, os.path.join(OUT, f))
tk = [l.strip() for l in open("universe_A.txt") if l.strip() and not l.startswith("#")]
ref = ["SEKNOK=X", "DKKNOK=X", "EURNOK=X", "^OMX", "^OMXSPI", "^OMXSGI", "XACT-OMXS30.ST", "XACT-SVERIGE.ST"]
print("Tickere:", len(tk))

adj, raw, missing = [], [], []
for i in range(0, len(tk), 40):
    chunk = tk[i:i + 40]
    d = None
    for attempt in range(3):
        try:
            d = yf.download(chunk, start=START, interval="1d", auto_adjust=False,
                            group_by="column", progress=False, threads=True)
            break
        except Exception as e:
            print("feil, prøver igjen:", e)
            time.sleep(20)
    if d is None or d.empty:
        missing += chunk
        continue
    a = d["Adj Close"].dropna(axis=1, how="all")
    missing += [t for t in chunk if t not in a.columns]
    adj.append(a)
    raw.append(d[["Open", "High", "Low", "Close", "Volume"]])
    print(f"{i + len(chunk)}/{len(tk)}")
    time.sleep(3)

A = pd.concat(adj, axis=1).sort_index().dropna(how="all").round(4)
A.index.name = "Date"
A.to_csv(os.path.join(OUT, "oos_A_adj.csv.gz"), compression="gzip")

O = pd.concat(raw, axis=1).sort_index().dropna(how="all")
O = O.stack(level=1, future_stack=True).dropna(how="all").reset_index()
O.columns = ["date", "ticker"] + list(O.columns[2:])
O.to_csv(os.path.join(OUT, "oos_A_ohlcv.csv.gz"), index=False, compression="gzip")

R = yf.download(ref, start=START, interval="1d", auto_adjust=False, progress=False)
R = pd.concat({"close": R["Close"], "adj": R["Adj Close"]}, axis=1)
R.sort_index().dropna(how="all").to_csv(os.path.join(OUT, "oos_A_ref.csv.gz"), compression="gzip")

with open(os.path.join(OUT, "oos_A_missing.txt"), "w") as f:
    f.write("\n".join(missing) + "\n")
first = A.apply(lambda s: s.first_valid_index())
print("Hentet:", A.shape[1], "Mangler:", len(missing))
print("Med data fra før 2010:", int((first < "2010-01-01").sum()))
