"""
signal_fri.py – «K2»: trend i enkeltaksjer + markedsfilter, Oslo Børs (datapakkens format).

Regel (alle tall er faste nedenfor):
  Én gang i måneden, etter stengetid siste handelsdag i måneden (dag T):
  1. Univers: aksjer som er notert (ikke avnotert per T), har handlet minst én gang siste 5 handelsdager
     og minst 5 av de siste 21, har kjent spread (siste 10 dager), siste kurs >= 10 kr, og ligger over
     medianen av 63-dagers omsetning (blant noterte aksjer med handel siste 21 dager).
  2. Poeng = snitt av universrang (0..1) på
       pos12 – andel positive 21-dagersblokker av de siste 12 (minst 9 med data)
       r252  – totalavkastning siste 252 handelsdager
       r63   – totalavkastning siste 63 handelsdager
     (daglige avkastninger klippes til [-95 %, +300 %] før beregning; minst 2 av 3 må finnes).
  3. Velg 10 aksjer: behold tidligere valgte som fortsatt er blant de beste max(10, 30 % av universet),
     fyll opp med høyeste poeng. Likevekt. Under 20 aksjer med poeng -> ingen aksjer.
  4. Markedsfilter: lag en likevektet daglig indeks av universet (gårsdagens univers, dagens avkastning).
     Står indeksen ved T under sitt snitt over de siste 201 handelsdagene (T-200..T), holdes hele
     porteføljen i kontanter til neste månedsslutt. (Valget i punkt 3 gjøres likevel, for bufferen.)
  Handel: til sluttkurs første handelsdag etter T der aksjen handles (bud og salg finnes), ellers neste
  slike dag (inntil 10 dager). Små justeringer (< 1 % av porteføljen) i aksjer man allerede eier droppes.
  Kostnad: 0,15 % kurtasje (minst 1 kr) + halv spread den dagen, ved kjøp og salg.

Funksjoner:
  last_data(mappe)                        -> dict med 'aksjer_daglig', 'aksjer_referanse' (+ rente hvis finnes)
  score(data, T)                          -> pd.Series poeng per aksje-ID i universet (kun data <= T)
  markedsfilter(data, T)                  -> True betyr «hold kontanter»
  portefolje(data, T, forrige_valg=())    -> (vekter: pd.Series, valg: list)  – kall på siste handelsdag i måneden
  er_bytte_dag(data, T)                   -> True hvis T er siste handelsdag i måneden (krever børskalender:
                                             her brukes datoene i dataene; i praksis børsens kjente kalender)
  simuler(data, start, slutt, kapital=100_000, rente=True) -> daglig kontoverdi (referansebacktest, hele aksjer)
"""
import numpy as np
import pandas as pd

# ---------------- faste parametere ----------------
N_AKSJER = 10
BUFFER_ANDEL = 0.30
MIN_UNIVERS = 20
MIN_KURS = 10.0
MA_DAGER = 200          # markedsfilter: indeks < snitt av dag T-200..T
VINDU = 620             # handelsdager med historikk som trengs
KURTASJE = 0.0015
MIN_KURTASJE = 1.0
BAND = 0.01             # dropp justeringer < 1 % av porteføljen i aksjer man eier
MAKS_VENTING = 10
KLIPP = (-0.95, 3.0)
DELER = (('pos12', 1), ('r252', 1), ('r63', 1))


def last_data(mappe):
    import os
    d = {'aksjer_daglig': pd.read_parquet(os.path.join(mappe, 'aksjer_daglig.parquet')),
         'aksjer_referanse': pd.read_parquet(os.path.join(mappe, 'aksjer_referanse.parquet'))}
    p = os.path.join(mappe, 'risikofri_rente_mnd.parquet')
    if os.path.exists(p):
        d['risikofri_rente_mnd'] = pd.read_parquet(p)
    return d


def _forbered(data):
    """Sorterer og cacher dagfilen (kun en gang per data-dict)."""
    if '_d' in data:
        return data['_d']
    d = data['aksjer_daglig'].copy()
    d['dato'] = pd.to_datetime(d['dato'])
    d = d.sort_values(['dato', 'aksje']).reset_index(drop=True)
    alle_dager = pd.DatetimeIndex(np.sort(d['dato'].unique()))
    forste = d.groupby('aksje')['dato'].min()
    ref = data.get('aksjer_referanse')
    siste = None
    if ref is not None:
        col = [c for c in ref.columns if c.startswith('siste_dato')]
        if col:
            siste = pd.to_datetime(ref.set_index('aksje')[col[0]])
    data['_d'] = dict(d=d, dager=alle_dager, forste=forste, siste=siste)
    return data['_d']


def _roll(A, w):
    c = np.cumsum(A, 0)
    out = c.copy()
    out[w:] = c[w:] - c[:-w]
    return out


def _lag(A, L):
    out = np.full_like(A, np.nan, dtype=float)
    out[L:] = A[:-L]
    return out


def _matriser(data, T):
    P = _forbered(data)
    T = pd.Timestamp(T)
    dager = P['dager'][P['dager'] <= T]
    if len(dager) == 0:
        return None
    dager_v = dager[-VINDU:]
    d = P['d']
    d = d[(d['dato'] >= dager_v[0]) & (d['dato'] <= T)]
    aksjer = np.sort(d['aksje'].unique())
    di = pd.Series(np.arange(len(dager_v)), index=dager_v)
    si = pd.Series(np.arange(len(aksjer)), index=aksjer)
    I = di.reindex(d['dato']).values
    J = si.reindex(d['aksje']).values
    nd, ns = len(dager_v), len(aksjer)

    def mat(col):
        A = np.full((nd, ns), np.nan)
        A[I, J] = d[col].values.astype(float)
        return A
    R = np.nan_to_num(mat('avk'), nan=0.0)
    HAR = np.zeros((nd, ns), bool)
    HAR[I, J] = True
    R = _rett_spleiser(R, HAR, mat('kurs'), mat('volum'), mat('omsetning_nok'))
    bud, salg, sp = mat('bud'), mat('salg'), mat('spread')
    mid = (bud + salg) / 2
    with np.errstate(invalid='ignore', divide='ignore'):
        sp2 = np.where(np.isnan(sp) & (bud > 0) & (salg >= bud), (salg - bud) / mid, sp)
        OK = HAR & (bud > 0) & (salg >= bud) & ~np.isnan(sp2)
    PX = mat('kurs')
    OMS = np.nan_to_num(mat('omsetning_nok'), nan=0.0)
    # global dagindeks (for "dager siden første notering")
    gpos = P['dager'].searchsorted(dager_v)
    first_g = P['dager'].searchsorted(P['forste'].reindex(aksjer).values)
    alive = gpos[:, None] - first_g[None, :]
    listed = alive >= 0
    if P['siste'] is not None:
        sl = P['siste'].reindex(aksjer)
        sl_v = sl.values.astype('datetime64[ns]')
        has = ~pd.isna(sl).values
        listed &= ~(has[None, :] & (dager_v.values.astype('datetime64[ns]')[:, None] > sl_v[None, :]))
    return dict(dager=dager_v, aksjer=aksjer, R=R, HAR=HAR, OK=OK, SP=sp2, PX=PX, OMS=OMS, alive=alive, listed=listed)


SPLEIS_FAKTORER = np.array([2, 3, 4, 5, 10, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10])


def _rett_spleiser(R, HAR, PX, VOL, OMS):
    """Retter ujusterte aksjespleiser i daglig avkastning, kun med data til og med siste dag i vinduet:
    stort kurshopp (<= -40 % eller >= +90 %) der forrige/ny kurs ligger innen 5 % av 2, 3, 4, 5 eller 10
    (eller omvendt). Finnes minst 3 handelsdager etterpå, kreves også at volumet i antall aksjer har flyttet
    seg i takt med faktoren og at kroneomsetningen ikke er eksplodert (som ved et ekte krakk)."""
    R = R.copy()
    cand = np.argwhere(HAR & ((R <= -0.4) | (R >= 0.9)))
    for i, j in cand:
        rows = np.where(HAR[:, j])[0]
        p = np.searchsorted(rows, i)
        if p == 0:
            continue
        kp, k = PX[rows[p - 1], j], PX[i, j]
        if not (kp >= 5 and k > 0):
            continue
        pr = kp / k
        dist = np.abs(np.log(pr / SPLEIS_FAKTORER))
        f = SPLEIS_FAKTORER[dist.argmin()]
        if dist.min() >= 0.05 or (R[i, j] <= -0.4 and f < 2) or (R[i, j] >= 0.9 and f > 0.5):
            continue
        before, after = rows[max(0, p - 20):p], rows[p:p + 20]
        if len(after) >= 3 and len(before) >= 5:
            vr = np.median(VOL[after, j]) / max(np.median(VOL[before, j]), 1e-9)
            ob = np.median(np.nan_to_num(OMS[before, j])); oa = np.median(np.nan_to_num(OMS[after, j]))
            orr = oa / ob if ob > 0 else np.nan
            volok = vr >= 0.4 * f if f >= 2 else vr <= 2.5 * f
            if not (volok and 0.2 <= orr <= 5.0):
                continue
        R[i, j] = k * f / kp - 1
    return R


def _features(X):
    R, HAR, alive, listed = X['R'], X['HAR'], X['alive'], X['listed']
    nd, ns = R.shape
    LR = np.cumsum(np.log1p(np.clip(R, *KLIPP)), 0)

    def ret(L):
        out = np.expm1(LR - _lag(LR, L))
        out[alive < L] = np.nan
        return out
    F = {'r252': ret(252), 'r63': ret(63)}
    pos = np.zeros((nd, ns)); cnt = np.zeros((nd, ns))
    for k in range(12):
        a = _lag(LR, 21 * k) if k else LR
        blk = a - _lag(LR, 21 * (k + 1))
        ok = ~np.isnan(blk) & (alive >= 21 * (k + 1))
        pos += np.where(ok, (blk > 1e-12).astype(float), 0)
        cnt += ok
    with np.errstate(invalid='ignore', divide='ignore'):
        F['pos12'] = np.where(cnt >= 9, pos / np.maximum(cnt, 1), np.nan)
    o63 = _roll(X['OMS'], 63)
    h5 = _roll(HAR.astype(float), 5)
    h21 = _roll(HAR.astype(float), 21)
    lastpx = pd.DataFrame(np.where(HAR, X['PX'], np.nan)).ffill().values
    spr = pd.DataFrame(np.where(X['OK'], X['SP'], np.nan)).ffill(limit=10).values
    base = listed & (h21 > 0)
    tb = listed & (h5 > 0) & (h21 >= 5) & ~np.isnan(spr)
    U = np.zeros((nd, ns), bool)
    for i in range(nd):
        b = base[i]
        if b.sum() < 10:
            continue
        med = np.median(o63[i, b])
        U[i] = tb[i] & (o63[i] > med) & (lastpx[i] >= MIN_KURS)
    F['U'] = U
    w = np.zeros((nd, ns)); w[1:] = U[:-1]
    mret = (w * np.clip(R, -1.0, 50.0)).sum(1) / np.maximum(w.sum(1), 1)
    F['mkt'] = np.cumprod(1 + mret)
    return F


def _rang(a):
    from scipy.stats import rankdata
    out = np.full(a.shape, np.nan)
    ok = ~np.isnan(a)
    n = ok.sum()
    if n >= 2:
        out[ok] = (rankdata(a[ok], method='average') - 0.5) / n
    return out


def _tilstand(data, T):
    X = _matriser(data, T)
    if X is None:
        return None
    F = _features(X)
    i = len(X['dager']) - 1
    U = F['U'][i]
    cols = []
    for f, sgn in DELER:
        a = F[f][i].copy(); a[~U] = np.nan
        r = _rang(a)
        cols.append(r if sgn > 0 else 1 - r)
    A = np.vstack(cols)
    cnt = (~np.isnan(A)).sum(0)
    with np.errstate(all='ignore'):
        s = np.nanmean(A, 0)
    s[cnt < max(1, len(DELER) / 2)] = np.nan
    m = F['mkt']
    filt = bool(i >= MA_DAGER and m[i] < m[i - MA_DAGER:i + 1].mean())
    sc = pd.Series(s, index=X['aksjer']).dropna().rename('score')
    return dict(score=sc, filter=filt, X=X)


def score(data, T):
    """Poengsum per aksje-ID i universet ved stengetid dag T (kun data <= T). Høyere er bedre."""
    t = _tilstand(data, T)
    return pd.Series(dtype=float, name='score') if t is None else t['score']


def markedsfilter(data, T):
    """True = markedsindeksen er under 200-dagers snittet -> hold kontanter."""
    t = _tilstand(data, T)
    return False if t is None else t['filter']


def _velg(sc, forrige):
    n_ok = len(sc)
    if n_ok < MIN_UNIVERS:
        return []
    k = min(N_AKSJER, n_ok)
    kb = max(k, int(round(BUFFER_ANDEL * n_ok)))
    df = pd.DataFrame({'aksje': sc.index, 'score': sc.values}).sort_values(['score', 'aksje'], ascending=[False, True])
    order = df['aksje'].tolist()
    rang = {a: j for j, a in enumerate(order)}
    keep = sorted([a for a in forrige if a in rang and rang[a] < kb], key=lambda a: rang[a])[:k]
    valgt = list(keep)
    for a in order:
        if len(valgt) >= k:
            break
        if a not in valgt:
            valgt.append(a)
    return valgt


def portefolje(data, T, forrige_valg=()):
    """Kall etter stengetid siste handelsdag i måneden. Returnerer (vekter, valg).
    vekter er tom (alt i kontanter) når markedsfilteret slår til; valg brukes som forrige_valg neste måned."""
    t = _tilstand(data, T)
    if t is None:
        return pd.Series(dtype=float, name='vekt'), []
    valg = _velg(t['score'], list(forrige_valg))
    if t['filter'] or not valg:
        return pd.Series(dtype=float, name='vekt'), valg
    return pd.Series(1.0 / len(valg), index=sorted(valg), name='vekt'), valg


def er_bytte_dag(data, T):
    P = _forbered(data)
    T = pd.Timestamp(T)
    j = P['dager'].searchsorted(T)
    if j >= len(P['dager']) or P['dager'][j] != T:
        return False
    return j == len(P['dager']) - 1 or P['dager'][j + 1].month != T.month


def simuler(data, start, slutt, kapital=100_000.0, rente=True, retur_logg=False):
    """Referansebacktest med hele aksjer, handel til sluttkurs dagen etter beslutning, kostnader som over.
    Kontanter forrentes med 1-måneds risikofri rente hvis rente=True og filen finnes, ellers 0."""
    P = _forbered(data)
    d = P['d']
    if 'avk_pnl' not in d:
        # avkastning for regnskapet: samme spleisretting, men på hele datasettet (måler faktisk avkastning)
        dager_a = P['dager']; aks = np.sort(d['aksje'].unique())
        I = dager_a.searchsorted(d['dato']); J = np.searchsorted(aks, d['aksje'])
        def m(col):
            A = np.full((len(dager_a), len(aks)), np.nan); A[I, J] = d[col].values.astype(float); return A
        H = np.zeros((len(dager_a), len(aks)), bool); H[I, J] = True
        Rr = _rett_spleiser(np.nan_to_num(m('avk'), nan=0.0), H, m('kurs'), m('volum'), m('omsetning_nok'))
        d['avk_pnl'] = np.where(d['avk'].isna(), np.nan, Rr[I, J])
    dager = P['dager'][(P['dager'] >= pd.Timestamp(start)) & (P['dager'] <= pd.Timestamp(slutt))]
    rad = d.set_index(['dato', 'aksje'])
    rf = {}
    if rente and 'risikofri_rente_mnd' in data:
        r = data['risikofri_rente_mnd']
        col = [c for c in r.columns if c != 'dato'][0]
        r = r.assign(mi=pd.to_datetime(r['dato']).dt.to_period('M'))
        mper = pd.Series(P['dager']).dt.to_period('M').value_counts()
        rf = {m: (1 + v) ** (1 / mper.get(m, 21)) - 1 for m, v in zip(r['mi'], r[col])}
    # beslutning siste handelsdag før start (hvis innen samme måned som slutter rett før start)
    alle = P['dager']
    j0 = alle.searchsorted(dager[0])
    beslutninger = [alle[j] for j in range(max(j0 - 1, 0), alle.searchsorted(dager[-1], side='right'))
                    if j == len(alle) - 1 or alle[j + 1].month != alle[j].month]
    beslutninger = [b for b in beslutninger if b >= alle[max(j0 - 1, 0)]]
    bset = set(beslutninger)
    verdi = {}                      # aksje -> kroneverdi
    kontant = kapital
    forrige = []
    ventende = None; alder = 0; ferdig = set()
    siste_spread = {}
    ut = []; logg = []
    siste = P['siste']
    # første beslutning før start
    pre = [b for b in beslutninger if b < dager[0]]
    if pre:
        w, forrige = portefolje(data, pre[-1], forrige)
        ventende = w; alder = 0; ferdig = set()
    for dag in dager:
        try:
            dd = rad.loc[dag]
        except KeyError:
            dd = None
        # 1) avkastning
        if dd is not None:
            for a in list(verdi):
                if a in dd.index:
                    r = dd.at[a, 'avk_pnl']
                    if pd.notna(r):
                        verdi[a] *= (1 + min(max(r, -1.0), 50.0))
                    s = dd.at[a, 'spread']
                    if pd.notna(s):
                        siste_spread[a] = s
        kontant *= (1 + rf.get(dag.to_period('M'), 0.0))
        # 2) avnotering: tvangssalg dagen etter siste notering
        if siste is not None:
            for a in list(verdi):
                sd = siste.get(a)
                if pd.notna(sd) and dag > sd:
                    v = verdi.pop(a)
                    c = max(MIN_KURTASJE, v * KURTASJE) + v * siste_spread.get(a, 0.05) / 2
                    kontant += v - c
                    logg.append((dag, a, 'avnotert', v, c))
        # 3) utfør ventende ordre
        if ventende is not None and dd is not None:
            V = kontant + sum(verdi.values())
            mål = {a: ventende.get(a, 0.0) * V for a in set(verdi) | set(ventende.index)}

            def handelbar(a):
                if a not in dd.index:
                    return None
                b, s_, k = dd.at[a, 'bud'], dd.at[a, 'salg'], dd.at[a, 'kurs']
                sp = dd.at[a, 'spread']
                if pd.isna(sp) and pd.notna(b) and pd.notna(s_) and b > 0 and s_ >= b:
                    sp = (s_ - b) / ((s_ + b) / 2)
                if pd.isna(b) or pd.isna(s_) or b <= 0 or s_ < b or pd.isna(sp):
                    return None
                return k, sp
            # salg
            for a, m in sorted(mål.items()):
                if a in ferdig:
                    continue
                cur = verdi.get(a, 0.0); diff = m - cur
                if abs(diff) < 1e-9:
                    ferdig.add(a); continue
                if m > 0 and cur > 0 and abs(diff) < BAND * V:
                    ferdig.add(a); continue
                if diff < 0:
                    h = handelbar(a)
                    if h is None:
                        continue
                    k, sp = h
                    if m <= 0:
                        amt = cur
                    else:
                        amt = np.floor(-diff / k) * k
                    if amt <= 0:
                        ferdig.add(a); continue
                    c = max(MIN_KURTASJE, amt * KURTASJE) + amt * sp / 2
                    verdi[a] = cur - amt
                    if verdi[a] <= 1e-6:
                        verdi.pop(a)
                    kontant += amt - c; ferdig.add(a)
                    logg.append((dag, a, 'salg', amt, c))
            # kjøp
            for a, m in sorted(mål.items()):
                if a in ferdig:
                    continue
                cur = verdi.get(a, 0.0); diff = m - cur
                if diff <= 0:
                    continue
                h = handelbar(a)
                if h is None:
                    continue
                k, sp = h
                n = np.floor(diff / k)
                while n > 0 and n * k * (1 + sp / 2) + max(MIN_KURTASJE, n * k * KURTASJE) > kontant:
                    n -= 1
                if n <= 0:
                    ferdig.add(a); continue
                amt = n * k
                c = max(MIN_KURTASJE, amt * KURTASJE) + amt * sp / 2
                verdi[a] = cur + amt; kontant -= amt + c; ferdig.add(a)
                logg.append((dag, a, 'kjøp', amt, c))
            alder += 1
            if all(a in ferdig for a in mål) or alder >= MAKS_VENTING:
                ventende = None
        # 4) ny beslutning etter stengetid
        if dag in bset:
            w, forrige = portefolje(data, dag, forrige)
            ventende = w; alder = 0; ferdig = set()
        ut.append(kontant + sum(verdi.values()))
    s = pd.Series(ut, index=dager, name='kontoverdi')
    return (s, pd.DataFrame(logg, columns=['dato', 'aksje', 'type', 'belop', 'kostnad'])) if retur_logg else s


if __name__ == '__main__':
    import sys
    data = last_data(sys.argv[1] if len(sys.argv) > 1 else '.')
    T = _forbered(data)['dager'][-1]
    w, valg = portefolje(data, T)
    print('Dato:', T.date(), ' markedsfilter (kontanter):', markedsfilter(data, T))
    print(score(data, T).sort_values(ascending=False).head(15))
    print(w)
