"""R3 papirhandel (Oslo Børs), kjøres av GitHub Actions hver ukedag etter børsslutt.

Gjør fire ting, og alt er idempotent (kan kjøres mange ganger samme dag):
  1. Henter daglige kurser fra Yahoo for alle Oslo-aksjene i oslo_tickere.txt (+ OSEBX)  -> kurser_oslo.csv.gz
  2. Henter børsmeldinger fra newsweb (Oslo Børs sitt åpne API)                           -> meldinger.csv.gz
  3. Bygger månedsdata i samme format som testen og kaller den LÅSTE signal_r3.py
     (SHA-256 a96b17e1…, uendret). Rettede emisjoner fra newsweb brukes som PrivatePlacement.
  4. Fører papirkontoen dag for dag (konto.json, handler.csv, historikk.csv) og skriver
     rangering.csv og widget.json (leses av widgeten «Ordre i morgen»).

Handelsregel (som testen, med én praktisk forskjell):
  - Siste handelsdag i måneden, etter børsslutt: score(t) og portefolje(score, beholdning).
  - Ordre legges til ÅPNING neste handelsdag (testen brukte sluttkurs samme dag).
  - Alle posisjoner settes til lik vekt (1/15). Beholdte posisjoner justeres bare hvis avviket er
    over 1 % av kontoen, så vi slipper småhandler.
  - Kurtasje 0,15 % (min 1 kr). Ingen handel mellom månedsskiftene.

Bruk:  python r3/r3_motor.py            (henter og beregner)
       python r3/r3_motor.py --offline  (bare beregning på filene som finnes)
"""
import datetime as dt
import importlib.util
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import warnings
import numpy as np
warnings.filterwarnings("ignore", "This pattern")
import pandas as pd

HER = os.path.dirname(os.path.abspath(__file__))
P = lambda f: os.path.join(HER, f)
spec = importlib.util.spec_from_file_location("r3sig", P("signal_r3.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

START = dt.date(2026, 12, 17)          # første handelsdag i papirperioden
START_KAPITAL = 100_000.0
# Beholdningen R3 fikk ved byttet 30.11.2026 (testen på TITLON-data kjørt med rettede emisjoner fra
# newsweb, bufferhistorikk fra 2015). Kjøpes til lik vekt på åpningen 17.12.2026.
START_BEHOLDNING = ["2020.OL", "B2I.OL", "ENDUR.OL", "GOD.OL", "HSHP.OL", "HUNT.OL", "MORLD.OL", "NKR.OL",
                    "OET.OL", "OKEA.OL", "PLT.OL", "SB1NO.OL", "SMOP.OL", "WWI.OL", "WWIB.OL"]
BENCH = "OSEBX.OL"
REBAL_TERSKEL = 0.01                    # juster beholdte posisjoner bare hvis avvik > 1 % av kontoen
SPREAD_BETA = (2.59, -0.402, -0.149)    # log(spread) ~ log(omsetning) + log(kurs), tilpasset Oslo 2018–2020


# ------------------------------------------------------------------ kalender
def paaske(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mnd = (h + l - 7 * m + 114) // 31
    dag = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(y, mnd, dag)


def helligdager(y):
    p = paaske(y)
    return {dt.date(y, 1, 1), p - dt.timedelta(3), p - dt.timedelta(2), p + dt.timedelta(1), dt.date(y, 5, 1),
            dt.date(y, 5, 17), p + dt.timedelta(39), p + dt.timedelta(50), dt.date(y, 12, 24), dt.date(y, 12, 25),
            dt.date(y, 12, 26), dt.date(y, 12, 31)}


def handelsdag(d):
    return d.weekday() < 5 and d not in helligdager(d.year)


def neste_handelsdag(d):
    d += dt.timedelta(1)
    while not handelsdag(d):
        d += dt.timedelta(1)
    return d


def siste_i_mnd(d):
    return neste_handelsdag(d).month != d.month


def siste_handelsdag_i_mnd(d):
    x = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1) - dt.timedelta(1)
    while not handelsdag(x):
        x -= dt.timedelta(1)
    return x


# ------------------------------------------------------------------ henting
def les_liste(f):
    return [l.split("#")[0].strip() for l in open(f) if l.split("#")[0].strip()]


def hent_kurser():
    import yfinance as yf
    tk = sorted(set(les_liste(P("oslo_tickere.txt"))) | set(START_BEHOLDNING)) + [BENCH]
    deler = []
    for i in range(0, len(tk), 60):
        bit = tk[i:i + 60]
        for forsok in range(3):
            try:
                d = yf.download(bit, period="3y", interval="1d", auto_adjust=False, progress=False,
                                threads=True, group_by="column")
                break
            except Exception as e:
                print("Yahoo-feil, prøver igjen:", e)
                time.sleep(15)
        else:
            continue
        for t in bit:
            try:
                x = pd.DataFrame({"open": d["Open"][t], "close": d["Close"][t], "adj": d["Adj Close"][t],
                                  "volume": d["Volume"][t]})
            except KeyError:
                continue
            x = x.dropna(subset=["close"])
            if len(x):
                x["ticker"] = t
                x["date"] = x.index.strftime("%Y-%m-%d")
                deler.append(x.reset_index(drop=True))
        time.sleep(2)
    ny = pd.concat(deler, ignore_index=True)
    # dagens rad er ufullstendig før Oslo stenger (16:25 norsk tid ≈ 15:25 UTC vinter)
    naa = dt.datetime.now(dt.timezone.utc)
    if naa.hour * 60 + naa.minute < 16 * 60:
        ny = ny[ny["date"] != naa.date().isoformat()]
    f = P("kurser_oslo.csv.gz")
    if os.path.exists(f):
        gml = pd.read_csv(f)
        ny = pd.concat([ny, gml]).drop_duplicates(["date", "ticker"], keep="first")
    grense = (naa.date() - dt.timedelta(days=3 * 365 + 40)).isoformat()
    ny = ny[ny["date"] >= grense].sort_values(["date", "ticker"])
    ny[["date", "ticker", "open", "close", "adj", "volume"]].round(5).to_csv(f, index=False)
    mangler = sorted(set(tk) - set(ny["ticker"]))
    with open(P("mangler_hos_yahoo.txt"), "w") as fh:
        fh.write("\n".join(mangler))
    print(f"Kurser: {ny.ticker.nunique()} tickere, siste dato {ny.date.max()}, mangler {len(mangler)}")


def hent_meldinger(fra=dt.date(2025, 10, 1)):
    import urllib.parse
    import urllib.request
    api = "https://api3.oslo.oslobors.no/v1/newsreader/list?"
    f, fd = P("meldinger.csv.gz"), P("meldinger_dager.txt")
    ferdige = set(open(fd).read().split()) if os.path.exists(fd) else set()
    i_dag = dt.date.today()
    dager, d = [], fra
    while d <= i_dag:
        if d.isoformat() not in ferdige or (i_dag - d).days <= 3:
            dager.append(d)
        d += dt.timedelta(1)

    def en(d):
        q = urllib.parse.urlencode({"category": "", "issuer": "", "fromDate": d.isoformat(), "toDate": d.isoformat(),
                                    "market": "", "messageTitle": ""})
        for i in range(4):
            try:
                req = urllib.request.Request(api + q, headers={"User-Agent": "Mozilla/5.0 (papirhandel, NTNU-student)"})
                j = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8"))
                return d, j.get("data", {}).get("messages", []), True
            except Exception:
                time.sleep(3 * (i + 1))
        return d, [], False

    rader, ok_dager = [], []
    with ThreadPoolExecutor(6) as ex:
        for d, msgs, ok in ex.map(en, dager):
            if ok:
                ok_dager.append(d)
            for m in msgs:
                rader.append({"tid": m.get("publishedTime"), "ticker": m.get("issuerSign"), "title": m.get("title"),
                              "kategori": ";".join(c.get("category_no", "") for c in (m.get("category") or [])),
                              "id": m.get("messageId")})
    ny = pd.DataFrame(rader, columns=["tid", "ticker", "title", "kategori", "id"])
    if os.path.exists(f):
        ny = pd.concat([ny, pd.read_csv(f)]).drop_duplicates("id", keep="first")
    ny.sort_values("tid").to_csv(f, index=False)
    ferdige |= {d.isoformat() for d in ok_dager if d < i_dag}
    open(fd, "w").write("\n".join(sorted(ferdige)))
    print(f"Meldinger: {len(ny)} totalt, {len(dager)} dager spurt, {len(dager) - len(ok_dager)} feilet")


# ------------------------------------------------------------------ rettede emisjoner (samme regler som testen)
RUTINE = (r"invit|invitasjon|webcast|conference call|telefonkonferanse|presentasjon\b|presentation\b|presentasjonsmateriale|"
          r"presentation material|kapitalmarkedsdag|capital markets day|investor day|finansiell kalender|financial calendar|"
          r"innkalling|notice of (annual|extraordinary)|generalforsamling|general meeting|protokoll|minutes|firmaattest|"
          r"certificate of registration|registrert aksjekapital|registration of share capital|share capital registered|"
          r"nyregistrert|ny registrert|eks\.? ?dato|ex[- ]date|ex[- ]dividend|renteregulering|interest rate (adjustment|fixing)|"
          r"børspause|trading halt|påminnelse|reminder|form 20-?f|6-k|årsrapport|annual report|mottatt|trykt|printed|correction|"
          r"korreksjon|rettelse|last traded price|re\. trades|listing of new shares|notering (og handel )?(av|med) nye aksjer|"
          r"total number of (voting rights|shares)|stemmerettigheter")
EMISJON = (r"emisjon|private placement|share issue|rights issue|fortrinnsrett|kapitalforhøyelse|capital increase|repair issue|"
           r"subsequent offering|equity raise|raises? (nok|usd|eur)|henter (nok|kr|mnok|\d)|book ?building|bookbuilding|"
           r"kapitalinnhenting|new equity|egenkapitaltilførsel")
UNNTAK = (r"fondsemisjon|bonus issue|splitt|split|registrert|registered|registration|ansatte|employee|opsjon|option|insentiv|"
          r"incentive|utbytte|dividend|obligasjon|\bbond|convertible|konvertib")
RETTET = r"rettet|private placement|book ?building"


def rettede_emisjoner():
    f = P("meldinger.csv.gz")
    if not os.path.exists(f):
        return pd.DataFrame(columns=["dato", "aksje", "type", "title"])
    m = pd.read_csv(f)
    t = m["title"].fillna("").str.lower()
    hit = t.str.contains(EMISJON) & ~t.str.contains(UNNTAK) & ~t.str.contains(RUTINE) & t.str.contains(RETTET)
    e = m[hit & m["ticker"].notna()].copy()
    e["dato"] = pd.to_datetime(e["tid"], utc=True, format="ISO8601").dt.tz_convert("Europe/Oslo").dt.tz_localize(None).dt.normalize()
    e["aksje"] = e["ticker"].str.strip() + ".OL"
    e["type"] = "PrivatePlacement"
    return e[["dato", "aksje", "type", "title"]]


# ------------------------------------------------------------------ månedsdata i testens format
def spread_est(oms, kurs):
    b0, b1, b2 = SPREAD_BETA
    return np.exp(b0 + b1 * np.log(np.clip(oms, 1e3, None)) + b2 * np.log(np.clip(kurs, 0.1, None))).clip(upper=0.2)


def maanedsdata(K, til):
    """K: daglige kurser (date, ticker, close, adj, volume). til: siste dato som får brukes (inklusiv).
    Måneden til 'til' tas med; er den ikke ferdig, skaleres omsetningen opp til en hel måned (bare forhåndsvisning)."""
    k = K[(K["date"] <= pd.Timestamp(til)) & (K["ticker"] != BENCH)].copy()
    k["mnd"] = k["date"].dt.to_period("M")
    k["oms"] = k["close"] * k["volume"].fillna(0)
    g = k.sort_values("date").groupby(["ticker", "mnd"])
    m = g.agg(kurs=("close", "last"), adj=("adj", "last"), omsetning_nok=("oms", "sum"), n=("date", "size")).reset_index()
    m = m.sort_values(["ticker", "mnd"])
    prev = m.groupby("ticker")["adj"].shift(1)
    prev_mnd = m.groupby("ticker")["mnd"].shift(1)
    m["avk"] = np.where(prev_mnd == m["mnd"] - 1, m["adj"] / prev - 1, np.nan)
    tp = pd.Timestamp(til).to_period("M")
    tdato = pd.Timestamp(til).date()
    if siste_handelsdag_i_mnd(tdato) > tdato:   # ufullstendig måned: skaler omsetningen
        alle = [tdato.replace(day=1) + dt.timedelta(i) for i in range(31)]
        alle = [d for d in alle if d.month == tdato.month and handelsdag(d)]
        hittil = sum(1 for d in alle if d <= tdato)
        m.loc[m["mnd"] == tp, "omsetning_nok"] *= len(alle) / max(hittil, 1)
    m["dato"] = m["mnd"].dt.to_timestamp(how="end").dt.normalize()
    m["spread"] = spread_est(m["omsetning_nok"], m["kurs"])
    m = m.rename(columns={"ticker": "aksje"})
    ref = pd.DataFrame({"aksje": m["aksje"].unique()})
    ref["siste_dato"] = pd.NaT
    ev = rettede_emisjoner()
    ev = ev[ev["dato"] <= pd.Timestamp(til)]
    return {"aksjer_maanedlig": m[["dato", "aksje", "avk", "kurs", "omsetning_nok", "spread"]],
            "aksjer_referanse": ref, "selskapshendelser": ev[["dato", "aksje", "type"]]}


def score_og_rang(K, til):
    data = maanedsdata(K, til)
    s = S.score(data, pd.Timestamp(til))
    _, x = S._bygg(data, pd.Timestamp(til))
    return s, x, data


# ------------------------------------------------------------------ papirkonto
def kurtasje(belop):
    return max(1.0, 0.0015 * abs(belop))


def ny_konto():
    return {"start": START.isoformat(), "start_kapital": START_KAPITAL, "kontanter": START_KAPITAL, "posisjoner": {},
            "ordre": [], "behandlet_til": None, "bench_start": None, "siste_bytte": "2026-11-30",
            "merknad": "R3 papirhandel. Start med beholdningen fra testen per 30.11.2026."}


def kjor_konto(K, navn):
    kf = P("konto.json")
    konto = json.load(open(kf)) if os.path.exists(kf) else ny_konto()
    hf, gf = P("handler.csv"), P("historikk.csv")
    handler = pd.read_csv(hf).to_dict("records") if os.path.exists(hf) else []
    hist = pd.read_csv(gf).to_dict("records") if os.path.exists(gf) else []
    piv_c = K.pivot_table(index="date", columns="ticker", values="close")
    piv_o = K.pivot_table(index="date", columns="ticker", values="open")
    # en dato teller som handelsdag med data når OSEBX og minst 60 % av aksjene har rad
    n_per = piv_c.notna().sum(axis=1)
    dager = [d for d in piv_c.index if n_per[d] >= 0.6 * n_per.tail(30).median() and not pd.isna(piv_c.at[d, BENCH] if BENCH in piv_c else np.nan)]
    start = pd.Timestamp(START)
    sist = pd.Timestamp(konto["behandlet_til"]) if konto["behandlet_til"] else None

    def kurs(tab, t, d):
        if t not in tab.columns:
            return np.nan
        v = tab.loc[:d, t].dropna()
        return float(v.iloc[-1]) if len(v) else np.nan

    def verdi(d):
        v = konto["kontanter"]
        for t, p in konto["posisjoner"].items():
            c = kurs(piv_c, t, d)
            v += p["antall"] * c if np.isfinite(c) else p["kost"]
        return v

    # startordre: lages fra siste dag før start
    if not konto["ordre"] and not konto["posisjoner"] and not handler:
        foer = [d for d in dager if d < start]
        if foer:
            d0 = foer[-1]
            mal = START_KAPITAL / len(START_BEHOLDNING)
            for t in START_BEHOLDNING:
                c = kurs(piv_c, t, d0)
                if np.isfinite(c) and c > 0:
                    konto["ordre"].append({"ticker": t, "side": "kjøp", "antall": int(mal / (c * 1.0015)), "dato": START.isoformat(),
                                           "laget": d0.date().isoformat(), "grunn": "Startbeholdning", "est_kurs": round(c, 2)})

    for d in [d for d in dager if d >= start and (sist is None or d > sist)]:
        ds = d.date().isoformat()
        if konto["bench_start"] is None:
            # referanse = OSEBX ved slutt dagen før start, som kontoen (startkapital før første handel)
            foer = [x for x in dager if x < start]
            konto["bench_start"] = kurs(piv_c, BENCH, foer[-1]) if foer else kurs(piv_o, BENCH, d)
        # 1) fyll ordre med dato <= d til åpningskurs (salg først)
        aapne = []
        for o in sorted(konto["ordre"], key=lambda o: o["side"] != "selg"):
            if o["dato"] > ds:
                aapne.append(o)
                continue
            px = float(piv_o.at[d, o["ticker"]]) if o["ticker"] in piv_o.columns else np.nan
            if not np.isfinite(px) or px <= 0:
                o["merknad"] = f"ikke fylt {ds}: mangler åpningskurs"
                aapne.append(o)
                continue
            n = o["antall"]
            if o["side"] == "selg":
                n = min(n, konto["posisjoner"].get(o["ticker"], {}).get("antall", 0))
                if n <= 0:
                    continue
                brutto = n * px
                kost = kurtasje(brutto)
                p = konto["posisjoner"][o["ticker"]]
                kost_andel = p["kost"] * n / p["antall"]
                konto["kontanter"] += brutto - kost
                p["antall"] -= n
                p["kost"] -= kost_andel
                res = brutto - kost - kost_andel
                if p["antall"] == 0:
                    del konto["posisjoner"][o["ticker"]]
            else:
                while n > 0 and n * px + kurtasje(n * px) > konto["kontanter"]:
                    n -= 1
                if n <= 0:
                    continue
                brutto = n * px
                kost = kurtasje(brutto)
                konto["kontanter"] -= brutto + kost
                p = konto["posisjoner"].setdefault(o["ticker"], {"antall": 0, "kost": 0.0, "kjopt": ds})
                p["antall"] += n
                p["kost"] += brutto + kost
                res = None
            handler.append({"dato": ds, "ticker": o["ticker"], "navn": navn.get(o["ticker"], o["ticker"]), "side": o["side"],
                            "antall": n, "kurs": round(px, 4), "brutto": round(brutto, 2), "kurtasje": round(kost, 2),
                            "resultat": None if res is None else round(res, 2), "grunn": o["grunn"]})
        konto["ordre"] = aapne
        # 2) månedsslutt: nytt signal og ordre til neste handelsdag
        if siste_i_mnd(d.date()) and d.date() >= START:
            s, x, _ = score_og_rang(K, d)
            behold = list(konto["posisjoner"].keys())
            mal_v = S.portefolje(s, behold)
            tot = verdi(d)
            nd = neste_handelsdag(d.date()).isoformat()
            rang = {a: i + 1 for i, a in enumerate(s.sort_values(ascending=False).index)}
            nye = []
            for t, p in konto["posisjoner"].items():
                c = kurs(piv_c, t, d)
                if t not in mal_v.index:
                    nye.append({"ticker": t, "side": "selg", "antall": p["antall"], "dato": nd, "laget": ds, "est_kurs": round(c, 2),
                                "grunn": (f"Ut, rang {rang[t]}/{len(s)}" if t in rang else "Ut av universet")})
            for t, w in mal_v.items():
                c = kurs(piv_c, t, d)
                if not np.isfinite(c) or c <= 0:
                    continue
                har = konto["posisjoner"].get(t, {}).get("antall", 0)
                diff = w * tot - har * c
                if har == 0:
                    nye.append({"ticker": t, "side": "kjøp", "antall": int(w * tot / (c * 1.0015)), "dato": nd, "laget": ds,
                                "est_kurs": round(c, 2), "grunn": f"Ny, rang {rang.get(t)}/{len(s)}"})
                elif abs(diff) > REBAL_TERSKEL * tot:
                    n = int(abs(diff) / c)
                    if n > 0:
                        nye.append({"ticker": t, "side": "kjøp" if diff > 0 else "selg", "antall": n, "dato": nd, "laget": ds,
                                    "est_kurs": round(c, 2), "grunn": "Lik vekt"})
            konto["ordre"] += [o for o in nye if o["antall"] > 0]
            konto["siste_bytte"] = ds
        # 3) verdsett
        tot = verdi(d)
        b = kurs(piv_c, BENCH, d)
        hist = [h for h in hist if h["dato"] != ds] + [{"dato": ds, "total": round(tot, 2), "kontanter": round(konto["kontanter"], 2),
                "avk_pct": round((tot / START_KAPITAL - 1) * 100, 3), "osebx": round(b, 2),
                "osebx_pct": round((b / konto["bench_start"] - 1) * 100, 3)}]
        konto["behandlet_til"] = ds
    json.dump(konto, open(kf, "w"), indent=1, ensure_ascii=False, default=float)
    pd.DataFrame(handler, columns=["dato", "ticker", "navn", "side", "antall", "kurs", "brutto", "kurtasje", "resultat", "grunn"]).to_csv(hf, index=False)
    pd.DataFrame(hist, columns=["dato", "total", "kontanter", "avk_pct", "osebx", "osebx_pct"]).to_csv(gf, index=False)
    return konto, handler, hist, piv_c


# ------------------------------------------------------------------ forhåndsvisning + widget
def navneliste():
    f = P("navn.csv")
    return dict(pd.read_csv(f).values) if os.path.exists(f) else {}


def skriv_widget(K, konto, handler, hist, piv_c, navn):
    siste = pd.Timestamp(konto["behandlet_til"]) if konto["behandlet_til"] else K["date"].max()
    s, x, data = score_og_rang(K, siste)
    rang = s.sort_values(ascending=False)
    n_ok = len(rang)
    kb = max(min(S.N_AKSJER, n_ok), int(round(S.BUFFER_ANDEL * n_ok)))
    pos = {a: i + 1 for i, a in enumerate(rang.index)}
    ev = data["selskapshendelser"]
    mnd_start = siste.replace(day=1)
    pp_mnd = set(ev[ev["dato"] >= mnd_start]["aksje"])
    # rangering.csv
    u = x[x["univers"]].copy()
    rk = pd.DataFrame({"ticker": rang.index, "rang": range(1, n_ok + 1), "score": rang.values.round(4)})
    rk["navn"] = rk["ticker"].map(lambda t: navn.get(t, t))
    rk = rk.merge(u[["pos12", "r12", "oms1", "pp12", "kurs"]].reset_index().rename(columns={"aksje": "ticker"}), on="ticker", how="left")
    rk["eies"] = rk["ticker"].isin(konto["posisjoner"].keys())
    rk.to_csv(P("rangering.csv"), index=False, float_format="%.4f")
    mal = S.portefolje(s, list(konto["posisjoner"].keys()))
    ut_naa = [t for t in konto["posisjoner"] if t not in mal.index]
    inn_naa = [t for t in mal.index if t not in konto["posisjoner"]]

    def c(t):
        v = piv_c.loc[:siste, t].dropna() if t in piv_c else pd.Series(dtype=float)
        return float(v.iloc[-1]) if len(v) else np.nan

    rows = []
    for o in konto["ordre"]:
        rows.append({"tk": o["ticker"].replace(".OL", ""), "name": navn.get(o["ticker"], o["ticker"]),
                     "act": "sell" if o["side"] == "selg" else "buy", "qty": o["antall"],
                     "val": round(o["antall"] * o.get("est_kurs", 0)), "pl": 0, "note": o["grunn"]})
    ordre_tk = {o["ticker"] for o in konto["ordre"]}
    for t, p in sorted(konto["posisjoner"].items(), key=lambda kv: pos.get(kv[0], 999)):
        if t in ordre_tk:
            continue
        v = p["antall"] * c(t)
        pl = (v / p["kost"] - 1) * 100 if p["kost"] else 0
        r = pos.get(t)
        note, act = (f"rang {r}/{n_ok}" if r else "ute av univers"), "hold"
        if t in ut_naa:   # ville blitt solgt om måneden sluttet i dag
            act, note = "warn", (f"Rang {r} > {kb}" if r else "Ute av universet")
        if t in pp_mnd:
            act, note = "warn", "Rettet emisjon"
        rows.append({"tk": t.replace(".OL", ""), "name": navn.get(t, t), "act": act, "qty": p["antall"], "val": round(v), "pl": round(pl, 1), "note": note})
    tot = hist[-1]["total"] if hist else START_KAPITAL
    neste_bytte = siste_handelsdag_i_mnd(siste.date())
    if neste_bytte <= siste.date() and not konto["ordre"]:
        neste_bytte = siste_handelsdag_i_mnd(neste_handelsdag(siste.date()))
    # Ordre som ikke ble fylt på sin dag (manglende kurs/handelsstans) venter til neste åpning
    neste_d = neste_handelsdag(siste.date()).isoformat()
    exec_d = max([o["dato"] for o in konto["ordre"]] + [neste_d]) if konto["ordre"] else neste_d
    ventende = [o for o in konto["ordre"] if o["dato"] <= siste.date().isoformat()]
    nk = [navn.get(t, t.replace(".OL", "")) for t in inn_naa[:3]]
    ed = dt.date.fromisoformat(exec_d).strftime('%d.%m')
    if konto["ordre"]:
        headline = f"{len(konto['ordre'])} ordre til {ed}"
    else:
        headline = "Ingen ordre"
    nb, nb2 = neste_bytte.strftime("%d.%m"), neste_handelsdag(neste_bytte).strftime("%d.%m")
    if konto["ordre"]:
        summary = f"{len(konto['ordre'])} ordre til åpning {ed}"
        if ventende:
            vt = ", ".join(o["ticker"].replace(".OL", "") for o in ventende[:3])
            summary += f" (venter fra før: {vt}, ingen kurs)"
        summary += f". Neste bytte {nb} etter stengning, ordre til åpning {nb2}."
    else:
        summary = f"Om måneden sluttet i dag: {len(ut_naa)} av {len(konto['posisjoner'])} byttes"
        if nk:
            summary += f", inn {', '.join(nk[:2])}"
        summary += f". Neste bytte {nb} etter stengning, ordre til åpning {nb2}."
    if len(summary) > 160:
        summary = f"Om måneden sluttet i dag: {len(ut_naa)} av {len(konto['posisjoner'])} byttes. Neste bytte {nb}, ordre til åpning {nb2}."
    w = {"at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "day": siste.date().isoformat(), "exec": exec_d,
         "total": round(tot), "ret": round(hist[-1]["avk_pct"], 2) if hist else 0.0,
         "bench": round(hist[-1]["osebx_pct"], 2) if hist else 0.0, "cash": round(konto["kontanter"]),
         "headline": headline, "summary": summary, "rows": rows,
         "hist": [{"d": h["dato"], "r": h["avk_pct"], "b": h["osebx_pct"]} for h in hist][-70:],
         "next_rebalance": neste_bytte.isoformat(), "universe": n_ok, "buffer": kb,
         "preview_out": [t.replace(".OL", "") for t in ut_naa], "preview_in": [t.replace(".OL", "") for t in inn_naa]}
    json.dump(w, open(P("widget.json"), "w"), ensure_ascii=False, indent=1)
    print(headline, "|", summary)


def main():
    offline = "--offline" in sys.argv
    if not offline:
        try:
            hent_kurser()
        except Exception as e:
            print("Kurshenting feilet:", e)
        try:
            hent_meldinger()
        except Exception as e:
            print("Meldingshenting feilet:", e)
    K = pd.read_csv(P("kurser_oslo.csv.gz"), parse_dates=["date"])
    navn = navneliste()
    konto, handler, hist, piv_c = kjor_konto(K, navn)
    skriv_widget(K, konto, handler, hist, piv_c, navn)
    sh = __import__("hashlib").sha256(open(P("signal_r3.py"), "rb").read()).hexdigest()
    assert sh.startswith("a96b17e1"), "signal_r3.py er endret!"


if __name__ == "__main__":
    main()
