"""
signal.py – aksjeutvelgelse for Oslo Børs (datapakke i TITLON-format, anonymisert).

Metode ("trend + omsetningsløft – emisjonstrekk", kandidat R3):
    For hver aksje i det handlebare universet ved slutten av måned t beregnes fire størrelser,
    kun fra data til og med måned t:
      1. pos12   – andel måneder med positiv totalavkastning siste 12 måneder (minst 9 med data)
      2. r12     – samlet totalavkastning siste 12 måneder (minst 9 med data)
      3. oms1    – log(1+omsetning i måned t) minus snittet av log(1+omsetning) i månedene t-12..t-1
      4. pp12    – antall rettede emisjoner (PrivatePlacement) i månedene t-11..t (lavt er bra)
    Hver størrelse gjøres om til rang (0..1) innen universet; poengsummen er snittet av
    tilgjengelige rangeringer (pp12 snudd), og krever minst to av fire.
    Månedlige avkastninger klippes til [-95 %, +300 %] før beregning (beskytter mot datafeil).

Univers ved t: aksjen har kursrad i måned t, er ikke avnotert per t, ligger i øvre halvdel etter
omsetning siste 3 måneder (blant noterte aksjer med rad i t), kurs >= 10 kr og har kjent spread
(siste 3 måneder).

Porteføljeregel (PORTEFOLJE): 15 aksjer, likevekt, rebalansering ved hver månedsslutt.
    Beholdte aksjer beholdes så lenge de er i universet og rangert blant de beste max(15, 30 %)
    av universet; ledige plasser fylles med høyeste poengsum. Færre enn 20 aksjer med poengsum
    i universet -> ingen posisjoner (kontanter). Handel til sluttkurs ved månedsslutt.
    Kostnad som i testen: 0,15 % kurtasje + halv spread ved hvert kjøp og salg.

Bruk:
    data = last_data('/sti/til/mappe')                 # eller dict med DataFrames
    s = score(data, pd.Timestamp('2015-12-31'))          # pd.Series: poengsum per aksje-ID
    vekter = portefolje(s, forrige_beholdning=['A00001', ...])

Alle parametere er faste nedenfor.
"""
import numpy as np
import pandas as pd

# ---------------- faste parametere ----------------
N_AKSJER = 15
BUFFER_ANDEL = 0.30
MIN_UNIVERS = 20
MIN_KURS = 10.0
OMS_KVANTIL = 0.5          # øvre halvdel etter 3-måneders omsetning
VINDU = 12
MIN_OBS = 9
KLIPP = (-0.95, 3.0)
KURTASJE = 0.0015
PORTEFOLJE = dict(antall=N_AKSJER, vekting='likevekt', bytte='månedlig med buffer topp max(15, 30 %)',
                  kostnad='0,15 % + halv spread per kjøp og salg')

FILER = ('aksjer_maanedlig', 'aksjer_referanse', 'selskapshendelser')


def last_data(mappe):
    """Leser de tre filene signalet trenger fra en mappe med parquet-filer."""
    import os
    return {f: pd.read_parquet(os.path.join(mappe, f + '.parquet')) for f in FILER}


def _mi(d):
    d = pd.to_datetime(d)
    return d.dt.year * 12 + d.dt.month - 1 if hasattr(d, 'dt') else d.year * 12 + d.month - 1


def _siste_dato_kolonne(ref):
    for c in ref.columns:
        if c.startswith('siste_dato'):
            return c
    return None


def univers(data, t=None):
    """Returnerer DataFrame (indeks aksje) med univers-flagg og grunnlag, kun data <= t."""
    return _bygg(data, t)[1]


def _bygg(data, t=None):
    m = data['aksjer_maanedlig'].copy()
    m['dato'] = pd.to_datetime(m['dato'])
    if t is None:
        t = m['dato'].max()
    t = pd.Timestamp(t)
    T = t.year * 12 + t.month - 1
    m['mi'] = _mi(m['dato'])
    m = m[(m['mi'] <= T) & (m['mi'] >= T - 24)]           # ingen data etter måned t (24 mnd historikk er nok)
    ref = data['aksjer_referanse']
    ev = data['selskapshendelser'].copy()
    ev['dato'] = pd.to_datetime(ev['dato'])
    ev = ev[ev['dato'] <= t + pd.offsets.MonthEnd(0)]
    ev['mi'] = _mi(ev['dato'])
    ev = ev[(ev['mi'] <= T) & (ev['mi'] >= T - 24)]

    # komplett månedsrutenett per aksje fra første rad til T (manglende måned = ingen handel)
    first = m.groupby('aksje')['mi'].min()
    rows = []
    for a, f0 in first.items():
        rows.append(pd.DataFrame({'aksje': a, 'mi': np.arange(f0, T + 1)}))
    g = pd.concat(rows, ignore_index=True)
    g = g.merge(m[['aksje', 'mi', 'avk', 'kurs', 'omsetning_nok', 'spread']], on=['aksje', 'mi'], how='left')
    g = g.sort_values(['aksje', 'mi']).reset_index(drop=True)
    g['har_rad'] = g['kurs'].notna()
    g['oms'] = g['omsetning_nok'].fillna(0.0)
    gr = g.groupby('aksje', sort=False)

    r = g['avk'].clip(*KLIPP)
    g['lr'] = np.log1p(r)
    g['pos'] = (r > 0).astype(float).where(r.notna())
    g['lo'] = np.log1p(g['oms'])
    gr = g.groupby('aksje', sort=False)
    g['r12'] = np.expm1(gr['lr'].transform(lambda x: x.rolling(VINDU, min_periods=MIN_OBS).sum()))
    g['pos12'] = gr['pos'].transform(lambda x: x.rolling(VINDU, min_periods=MIN_OBS).mean())
    g['oms1'] = g['lo'] - gr['lo'].transform(lambda x: x.shift(1).rolling(12, min_periods=6).mean())
    g['oms3'] = gr['oms'].transform(lambda x: x.rolling(3, min_periods=1).sum())
    g['spread_ff'] = gr['spread'].transform(lambda x: x.ffill(limit=3))

    # rettede emisjoner siste 12 mnd (unike hendelser)
    pp = ev[ev['type'] == 'PrivatePlacement'].drop_duplicates(['aksje', 'dato', 'type'])
    ppc = pp.groupby(['aksje', 'mi']).size().rename('pp')
    g = g.merge(ppc, left_on=['aksje', 'mi'], right_index=True, how='left')
    g['pp'] = g['pp'].fillna(0.0)
    g['pp12'] = g.groupby('aksje', sort=False)['pp'].transform(lambda x: x.rolling(12, min_periods=1).sum())

    x = g[g['mi'] == T].set_index('aksje')
    # avnotert per t?
    sc = _siste_dato_kolonne(ref)
    if sc is not None:
        sl = pd.to_datetime(ref.set_index('aksje')[sc])
        sl_mi = sl.dt.year * 12 + sl.dt.month - 1
        avn = sl_mi.reindex(x.index) <= T
        avn = avn.fillna(False).astype(bool)
    else:
        avn = pd.Series(False, index=x.index)
    x['notert'] = x['har_rad'] & ~avn
    rk = x.loc[x['notert'], 'oms3'].rank(pct=True)
    x['oms3_rank'] = rk.reindex(x.index)
    x['univers'] = x['notert'] & (x['oms3_rank'] > OMS_KVANTIL) & (x['kurs'] >= MIN_KURS) & x['spread_ff'].notna()
    return g, x


def _rang(s):
    s = s.dropna()
    return (s.rank(method='average') - 0.5) / len(s)


def score(data, t=None):
    """Poengsum per aksje-ID ved slutten av måned t (kun data til og med t).
    Høyere er bedre. Aksjer utenfor universet eller med for lite data får ikke poengsum."""
    _, x = _bygg(data, t)
    u = x[x['univers']]
    if len(u) == 0:
        return pd.Series(dtype=float, name='score')
    parts = pd.DataFrame({'pos12': _rang(u['pos12']), 'r12': _rang(u['r12']),
                          'oms1': _rang(u['oms1']), 'pp12': 1 - _rang(u['pp12'])}).reindex(u.index)
    n = parts.notna().sum(axis=1)
    s = parts.mean(axis=1)
    s[n < 2] = np.nan
    return s.dropna().rename('score').sort_index()


def portefolje(s, forrige_beholdning=()):
    """Porteføljeregel. s = score(data, t). Returnerer pd.Series med vekter (sum 1) eller tom serie."""
    s = s.dropna()
    n_ok = len(s)
    if n_ok < MIN_UNIVERS:
        return pd.Series(dtype=float, name='vekt')
    k = min(N_AKSJER, n_ok)
    kb = max(k, int(round(BUFFER_ANDEL * n_ok)))
    order = s.reset_index().sort_values(['score', 'aksje'], ascending=[False, True])['aksje'].tolist()
    rang = {a: i for i, a in enumerate(order)}
    keep = [a for a in forrige_beholdning if a in rang and rang[a] < kb]
    keep = sorted(keep, key=lambda a: rang[a])[:k]
    valgt = list(keep)
    for a in order:
        if len(valgt) >= k:
            break
        if a not in valgt:
            valgt.append(a)
    return pd.Series(1.0 / len(valgt), index=sorted(valgt), name='vekt')


if __name__ == '__main__':
    import sys
    data = last_data(sys.argv[1] if len(sys.argv) > 1 else '.')
    s = score(data)
    print(s.sort_values(ascending=False).head(20))
    print(portefolje(s))
