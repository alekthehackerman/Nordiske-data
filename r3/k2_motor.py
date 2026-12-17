"""K2 papirhandel (Oslo Børs), kjøres av GitHub Actions rett etter r3_motor.py.

Låst metode: signal_fri.py («K2», SHA-256 6e8ad255…), uendret. 10 aksjer, lik vekt, buffer 30 %, månedlig
bytte etter stengetid siste handelsdag i måneden, og hele kontoen i kontanter når en likevektet indeks av
universet står under 200-dagers snittet. Handel til SLUTTKURS neste handelsdag (som i metoden).
Kurtasje 0,15 % (min 1 kr). Spread er ikke kjent fra Yahoo og estimeres fra omsetning og kurs (samme
formel som R3-motoren); den brukes av metoden til universfilteret, og halv spread trekkes ikke i papirkontoen
(kurtasjen gjør det; spreaden er med i sluttkursen vi handler til).

Bruker kursfilen fra r3_motor.py (r3/kurser_oslo.csv.gz). Skriver r3/k2_konto.json, r3/k2_handler.csv,
r3/k2_historikk.csv og legger K2-radene inn i r3/widget.json.
"""
import datetime as dt
import hashlib
import importlib.util
import json
import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HER = os.path.dirname(os.path.abspath(__file__))
P = lambda f: os.path.join(HER, f)
assert hashlib.sha256(open(P("signal_k2.py"), "rb").read()).hexdigest().startswith("6e8ad255"), "signal_k2.py er endret!"
spec = importlib.util.spec_from_file_location("k2sig", P("signal_k2.py"))
K2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K2)
spec = importlib.util.spec_from_file_location("r3m", P("r3_motor.py"))
R3M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R3M)

START = dt.date(2026, 12, 17)
START_KAPITAL = 100_000.0
BENCH = "OSEBX.OL"
STI_FRA = pd.Timestamp("2025-01-01")   # bufferhistorikken bygges fra første månedsslutt med nok data


def k2_data(K):
    """Daglige data i pakkens format fra Yahoo-kursene."""
    k = K[K["ticker"] != BENCH].sort_values(["ticker", "date"]).copy()
    k["avk"] = k.groupby("ticker")["adj"].pct_change()
    k["omsetning_nok"] = k["close"] * k["volume"].fillna(0)
    t21 = k.groupby("ticker")["omsetning_nok"].transform(lambda x: x.rolling(21, min_periods=1).sum())
    k["spread"] = R3M.spread_est(t21, k["close"]).values
    d = pd.DataFrame({"dato": k["date"], "aksje": k["ticker"], "kurs": k["close"], "avk": k["avk"],
                      "bud": k["close"] * (1 - k["spread"] / 2), "salg": k["close"] * (1 + k["spread"] / 2),
                      "spread": k["spread"], "volum": k["volume"], "omsetning_nok": k["omsetning_nok"]})
    ref = pd.DataFrame({"aksje": d["aksje"].unique(), "siste_dato": pd.NaT})
    return {"aksjer_daglig": d, "aksjer_referanse": ref}


def beslutning(K, T, forrige):
    data = k2_data(K[K["date"] <= T])
    w, valg = K2.portefolje(data, T, forrige)
    filt = K2.markedsfilter(data, T)
    s = K2.score(data, T).sort_values(ascending=False)
    return w, valg, filt, s


def maanedsslutter(K, fra, til):
    dager = sorted(K.loc[K["ticker"] == BENCH, "date"].unique())
    ut = []
    for d in dager:
        d = pd.Timestamp(d)
        if fra <= d <= til and R3M.siste_i_mnd(d.date()):
            ut.append(d)
    return ut


def kurtasje(b):
    return max(1.0, 0.0015 * abs(b))


def main():
    K = pd.read_csv(P("kurser_oslo.csv.gz"), parse_dates=["date"])
    navn = R3M.navneliste()
    kf = P("k2_konto.json")
    konto = json.load(open(kf)) if os.path.exists(kf) else None
    handler = pd.read_csv(P("k2_handler.csv")).to_dict("records") if os.path.exists(P("k2_handler.csv")) else []
    hist = pd.read_csv(P("k2_historikk.csv")).to_dict("records") if os.path.exists(P("k2_historikk.csv")) else []
    piv = K.pivot_table(index="date", columns="ticker", values="close")
    n_per = piv.notna().sum(axis=1)
    dager = [d for d in piv.index if BENCH in piv and pd.notna(piv.at[d, BENCH]) and n_per[d] >= 0.6 * n_per.tail(30).median()]

    def kurs(t, d):
        if t not in piv:
            return np.nan
        v = piv.loc[:d, t].dropna()
        return float(v.iloc[-1]) if len(v) else np.nan

    def verdi(d):
        return konto["kontanter"] + sum(p["antall"] * (kurs(t, d) if np.isfinite(kurs(t, d)) else p["kost"] / p["antall"])
                                        for t, p in konto["posisjoner"].items())

    if konto is None:
        # bygg bufferhistorikken fram til siste månedsslutt før start, og lag startordre
        foer = [d for d in dager if d < pd.Timestamp(START)]
        forrige = []
        for T in maanedsslutter(K, STI_FRA, foer[-1]):
            w, forrige, filt, _ = beslutning(K, T, forrige)
        konto = {"start": START.isoformat(), "start_kapital": START_KAPITAL, "kontanter": START_KAPITAL, "posisjoner": {},
                 "ordre": [], "valg": forrige, "filter": bool(filt), "behandlet_til": None, "bench_start": None,
                 "siste_bytte": T.date().isoformat(),
                 "merknad": f"K2 papirhandel. Start med K2-valget per {T.date()} (bufferhistorikk fra {STI_FRA.date()})."}
        if not filt:
            for t in forrige:
                c = kurs(t, foer[-1])
                if np.isfinite(c) and c > 0:
                    konto["ordre"].append({"ticker": t, "side": "kjøp", "antall": int(START_KAPITAL / len(forrige) / (c * 1.0015)),
                                           "dato": START.isoformat(), "grunn": "Startbeholdning", "est_kurs": round(c, 2)})
    sist = pd.Timestamp(konto["behandlet_til"]) if konto["behandlet_til"] else None
    for d in [d for d in dager if d >= pd.Timestamp(START) and (sist is None or d > sist)]:
        ds = d.date().isoformat()
        if konto["bench_start"] is None:
            konto["bench_start"] = kurs(BENCH, [x for x in dager if x < pd.Timestamp(START)][-1])
        # 1) fyll ordre til SLUTTKURS på ordredagen (salg først)
        aapne = []
        for o in sorted(konto["ordre"], key=lambda o: o["side"] != "selg"):
            px = float(piv.at[d, o["ticker"]]) if o["ticker"] in piv and o["dato"] <= ds else np.nan
            if o["dato"] > ds or not np.isfinite(px) or px <= 0:
                aapne.append(o)
                continue
            n = o["antall"]
            if o["side"] == "selg":
                p = konto["posisjoner"].get(o["ticker"])
                n = min(n, p["antall"] if p else 0)
                if n <= 0:
                    continue
                b = n * px; c = kurtasje(b); ka = p["kost"] * n / p["antall"]
                konto["kontanter"] += b - c; p["antall"] -= n; p["kost"] -= ka; res = b - c - ka
                if p["antall"] == 0:
                    del konto["posisjoner"][o["ticker"]]
            else:
                while n > 0 and n * px + kurtasje(n * px) > konto["kontanter"]:
                    n -= 1
                if n <= 0:
                    continue
                b = n * px; c = kurtasje(b); konto["kontanter"] -= b + c
                p = konto["posisjoner"].setdefault(o["ticker"], {"antall": 0, "kost": 0.0, "kjopt": ds})
                p["antall"] += n; p["kost"] += b + c; res = None
            handler.append({"dato": ds, "ticker": o["ticker"], "navn": navn.get(o["ticker"], o["ticker"]), "side": o["side"], "antall": n,
                            "kurs": round(px, 4), "brutto": round(b, 2), "kurtasje": round(c, 2),
                            "resultat": None if res is None else round(res, 2), "grunn": o["grunn"]})
        konto["ordre"] = aapne
        # 2) månedsslutt: K2-beslutning, ordre til sluttkurs neste handelsdag
        if R3M.siste_i_mnd(d.date()):
            w, valg, filt, s = beslutning(K, d, konto["valg"])
            konto["valg"], konto["filter"], konto["siste_bytte"] = valg, bool(filt), ds
            tot = verdi(d); nd = R3M.neste_handelsdag(d.date()).isoformat()
            rang = {a: i + 1 for i, a in enumerate(s.index)}
            for t, p in konto["posisjoner"].items():
                if t not in w.index:
                    konto["ordre"].append({"ticker": t, "side": "selg", "antall": p["antall"], "dato": nd, "est_kurs": round(kurs(t, d), 2),
                                           "grunn": "Markedsfilter" if filt else (f"Ut, rang {rang[t]}" if t in rang else "Ut av universet")})
            for t, wt in w.items():
                c = kurs(t, d)
                if not np.isfinite(c) or c <= 0:
                    continue
                har = konto["posisjoner"].get(t, {}).get("antall", 0)
                diff = wt * tot - har * c
                if har == 0:
                    n = int(wt * tot / (c * 1.0015)); g = f"Ny, rang {rang.get(t)}"
                elif abs(diff) > 0.01 * tot:
                    n = int(abs(diff) / c); g = "Lik vekt"
                else:
                    continue
                if n > 0:
                    konto["ordre"].append({"ticker": t, "side": "kjøp" if diff > 0 else "selg", "antall": n, "dato": nd,
                                           "est_kurs": round(c, 2), "grunn": g})
        tot = verdi(d); b = kurs(BENCH, d)
        hist = [h for h in hist if h["dato"] != ds] + [{"dato": ds, "total": round(tot, 2), "kontanter": round(konto["kontanter"], 2),
                "avk_pct": round((tot / START_KAPITAL - 1) * 100, 3), "osebx": round(b, 2), "osebx_pct": round((b / konto["bench_start"] - 1) * 100, 3)}]
        konto["behandlet_til"] = ds
    json.dump(konto, open(kf, "w"), indent=1, ensure_ascii=False, default=float)
    pd.DataFrame(handler, columns=["dato", "ticker", "navn", "side", "antall", "kurs", "brutto", "kurtasje", "resultat", "grunn"]).to_csv(P("k2_handler.csv"), index=False)
    pd.DataFrame(hist, columns=["dato", "total", "kontanter", "avk_pct", "osebx", "osebx_pct"]).to_csv(P("k2_historikk.csv"), index=False)

    # ---- inn i widgeten: K2-ordre og -beholdning etter R3-radene, merket «K2» i notatet
    wf = P("widget.json")
    if os.path.exists(wf):
        w = json.load(open(wf))
        siste = pd.Timestamp(konto["behandlet_til"]) if konto["behandlet_til"] else max(dager)
        rows = []
        for o in konto["ordre"]:
            rows.append({"tk": o["ticker"].replace(".OL", "")[:5], "name": navn.get(o["ticker"], o["ticker"])[:18],
                         "act": "sell" if o["side"] == "selg" else "buy", "qty": o["antall"],
                         "val": round(o["antall"] * o.get("est_kurs", 0)), "pl": 0, "note": ("K2 " + o["grunn"])[:15]})
        ot = {o["ticker"] for o in konto["ordre"]}
        for t, p in konto["posisjoner"].items():
            if t in ot:
                continue
            v = p["antall"] * kurs(t, siste)
            rows.append({"tk": t.replace(".OL", "")[:5], "name": navn.get(t, t)[:18], "act": "hold", "qty": p["antall"],
                         "val": round(v), "pl": round((v / p["kost"] - 1) * 100, 1) if p["kost"] else 0, "note": "K2"})
        r3_ordre = [r for r in w["rows"] if r["act"] in ("buy", "sell")]
        r3_ovrig = [r for r in w["rows"] if r["act"] not in ("buy", "sell")]
        k2_ordre = [r for r in rows if r["act"] in ("buy", "sell")]
        k2_hold = [r for r in rows if r["act"] not in ("buy", "sell")]
        w["rows"] = (r3_ordre + k2_ordre + r3_ovrig + k2_hold)[:30]
        k2ret = hist[-1]["avk_pct"] if hist else 0.0
        status = "kontanter (markedsfilter)" if konto["filter"] else f"{len(konto['posisjoner'])} aksjer"
        w["summary"] = (w["summary"] + f" K2: {k2ret:+.1f} %, {status}.")[:160]
        if k2_ordre:
            w["headline"] = f"{len(r3_ordre) + len(k2_ordre)} ordre (R3+K2)"[:20]
        w["k2_total"] = round(hist[-1]["total"]) if hist else START_KAPITAL
        w["k2_ret"] = round(k2ret, 2)
        json.dump(w, open(wf, "w"), ensure_ascii=False, indent=1)
    print("K2:", konto["behandlet_til"], "filter", konto["filter"], "valg", konto["valg"], "ordre", len(konto["ordre"]))


if __name__ == "__main__":
    main()
