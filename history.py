"""Engangshenting av lang kurshistorikk for nordiske aksjer (for backtesting).
Skriver history_nordic.csv.gz (justerte sluttkurser), history_ohlcv.csv.gz (usjustert OHLC + volum)
og history_fx.csv.gz (valuta og indekser). Kjøres manuelt via workflowen «Hent historikk»."""
import time
import pandas as pd
import yfinance as yf

START = "2005-01-01"
NORD = ("OL", "ST", "CO", "HE")


def read_list(path):
    out = []
    try:
        for line in open(path):
            t = line.split("#")[0].strip()
            if t:
                out.append(t)
    except FileNotFoundError:
        pass
    return out


tk = sorted({t for t in read_list("tickers.txt") + read_list("extra.txt")
             if "." in t and t.rsplit(".", 1)[-1] in NORD})
other = ["SEKNOK=X", "DKKNOK=X", "EURNOK=X", "USDNOK=X", "BZ=F", "OSEBX.OL", "^OMX", "^OMXC25", "^OMXH25"]
print("Nordiske tickere:", len(tk))

adj, raw = [], []
for i in range(0, len(tk), 40):
    chunk = tk[i:i + 40]
    for attempt in range(3):
        try:
            d = yf.download(chunk, start=START, interval="1d", auto_adjust=False,
                            group_by="column", progress=False, threads=True)
            break
        except Exception as e:
            print("feil, prøver igjen:", e)
            time.sleep(20)
    else:
        continue
    adj.append(d["Adj Close"])
    raw.append(d[["Open", "High", "Low", "Close", "Volume"]])
    print(f"{i + len(chunk)}/{len(tk)}")
    time.sleep(3)

A = pd.concat(adj, axis=1).sort_index().dropna(how="all").round(4)
A.index.name = "Date"
A.to_csv("history_nordic.csv.gz", compression="gzip")

O = pd.concat(raw, axis=1).sort_index().dropna(how="all")
O = O.stack(level=1, future_stack=True).dropna(how="all").reset_index()
O.columns = ["date", "ticker"] + list(O.columns[2:])
O[["Open", "High", "Low", "Close"]] = O[["Open", "High", "Low", "Close"]].round(4)
O.to_csv("history_ohlcv.csv.gz", index=False, compression="gzip")

F = yf.download(other, start=START, interval="1d", auto_adjust=False, progress=False)["Close"]
F.sort_index().dropna(how="all").round(5).to_csv("history_fx.csv.gz", compression="gzip")

first = A.apply(lambda s: s.first_valid_index())
print("Periode:", A.index.min().date(), "-", A.index.max().date())
print("Tickere med data fra før 2010:", int((first < "2010-01-01").sum()), "av", A.shape[1])
