import json
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

# Silencia avisos interns repetitius de yfinance
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

# ==========================================
# 1. PARÀMETRES DE L'ESTRATÈGIA
# ==========================================
LSMA_LEN      = 89
LSMA_OFF      = 0
ALMA_LEN      = 233
ALMA_OFF      = 0.5
ALMA_SIGMA    = 3.0

RSI_LEN       = 55
STOCH_LEN     = 55
SMOOTH_K      = 13

LOOKBACK      = 3      # Espelmes de 4H per considerar creuament recent
MAX_DIST_PCT  = 1.0    # Rang diferencial permès (+-1%) al voltant del creuament alcista

OB_NIVELL     = 80.0   # Llindar sobrecompra (> 80)
OS_NIVELL     = 20.0   # Llindar sobrevenda (< 20)
USAR_HIGH_LOW = True   # True: High/Low de l'espelma; False: Close

OUTPUT_FILE   = "resultats.json"

# ==========================================
# 2. TOTS ELS 363 ACTIUS (BORSA PRINCIPAL PER A DADES 4H)
# ==========================================
ACTIUS_PER_CATEGORIA = {
    "INDEX": [
        "QDV5.DE", "FXC.MI", "XCHA.DE", "XDJP.DE", "LYXIB.MC", "C40.PA", "SXRW.DE", "EXS1.DE",
        "SXRT.DE", "EXSA.DE", "ZPRR.DE", "SXRU.DE", "SXRV.DE", "SXR8.DE", "IS3N.DE", "VWCE.DE",
        "EUNL.DE"
    ],
    "MATÈRIES PRIMES": [
        "COCO.L", "SOYB.L", "COFF.L", "SUGA.L", "CORN.L", "WEAT.L", "AIGA.L", "AIGE.L",
        "TTFW.L", "NGAS.L", "CRUD.L", "BRNT.L", "NRGT.DE", "AIGI.L", "NICK.L", "ALUM.L",
        "COPA.L", "PHPM.L", "SPDM.MI", "SPLT.MI", "PHAG.L", "PPFD.SG", "4GLD.DE", "PPFB.DE"
    ],
    "SECTORIALS": [
        "EXHG.DE", "EGV3.DE", "EXU1.DE", "ZPDU.DE", "ZPDM.DE", "ZPDK.DE", "ZPDS.DE", "ZPDD.DE",
        "ZPDI.DE", "QDVF.DE", "QDVH.DE", "QDVG.DE", "QDVE.DE", "XDWU.DE", "XDWM.DE", "XWTS.DE",
        "XDWS.DE", "XDWC.DE", "XDWI.DE", "XDW0.DE", "XDWF.DE", "XDWH.DE", "XDWT.DE"
    ],
    "TEMÀTICS": [
        "IQQQ.DE", "IQQH.DE", "G2X.DE", "URNU.DE", "NUKL.DE", "USPY.DE", "L0CK.DE", "2B76.DE",
        "XAIX.DE", "EUDF.DE", "DFEN.DE", "SEC0.DE", "VVSM.DE"
    ],
    "XETRA MEGA CAP": [
        "AAPL", "ABEA.DE", "ABEC.DE", "MSFT", "NVDA", "AMZN", "SPX1.DE", "1YD.DE",
        "FB2A.DE", "TSLA", "BRYN.DE", "LLY.DE", "WMT.DE", "MU", "3V64.DE", "JPM",
        "AMD.DE", "7DZ.DE", "JNJ.DE", "MA", "CSCO", "ASME.DE", "PTX.DE", "5AP.DE",
        "CVX", "PG", "KO", "ORCL", "GCP.DE", "6MK.DE", "HD", "BAC.DE",
        "INTC", "5UR.DE", "R6C0.DE", "NFLX", "CAT1.DE", "IBM.DE", "HSBA.L", "MS",
        "OR.PA", "AMGN", "GS", "WFC", "SAP.DE", "AMAT", "LIN.DE", "DIS",
        "SIE.DE", "VZ", "AHLA.DE", "GILD", "MCD", "IXD1.DE", "MC.PA", "PEP.DE",
        "ALV.DE", "ABT", "TTE.PA", "AIR.DE", "QCOM", "DE", "NOVO-B.CO", "IBE.MC",
        "SAN.MC", "T", "COP", "PFE.DE", "ABI.BR", "SU.PA", "DTE.DE", "LMT",
        "UNV0.DE", "CRIN.DE", "RIO.L", "MO", "SAN.PA", "BA", "639.DE", "AIL.DE",
        "BBVA.MC", "FOO.DE", "BATS.L", "ENR.DE", "SBUX", "2M6.DE", "BMY", "BP.L",
        "BNP.PA", "ISP.MI", "ENEL.MI", "CS.PA", "0QF.DE", "GS71.DE", "MMM.DE"
    ],
    "XETRA GRAN CAP": [
        "DWS.DE", "SY1.DE", "DHER.DE", "G1A.DE", "HAG.DE", "LHA.DE", "SPEA.DE", "FME.DE",
        "33L.DE", "NDX1.DE", "CA.PA", "1SI.DE", "QIA.DE", "EVK.DE", "8TI.DE", "ANDR.VI",
        "RNO.PA", "BNR.DE", "PAH3.DE", "EVD.DE", "HLE.DE", "RAA.DE", "UQA.VI", "DWNI.DE",
        "TKA.DE", "ZAL.DE", "NEM.DE", "G24.DE", "O5G.DE", "VOE.VI", "FRA.DE", "TKMS.DE",
        "1F80.DE", "H1W.DE", "NDA.DE", "FPE.DE", "FPE3.DE", "SHA0.DE", "IOS.DE", "SPG.DE",
        "UTDI.DE", "RRTL.DE", "BC8.DE", "OHB.DE", "NEX.PA", "LEG.DE", "NVJP.DE", "1U1.DE",
        "INN1.DE", "2FE.DE", "MUV2.DE", "GM", "CL", "ENI.DE", "G.MI", "FDX.DE",
        "MRK.DE", "3QD.DE", "DHL.DE", "ENGI.PA", "BARC.L", "DG.PA", "LLOY.L", "IFX.DE",
        "DB1.DE", "SII.DE", "DBK.DE", "BAYN.DE", "ABR0.DE", "SHL.DE", "DGE.L", "EOAN.DE",
        "GLE.PA", "OXY", "F", "NKE.DE", "FTE.DE", "2PP.DE", "NOKIA.HE", "P911.DE",
        "ARRD.DE", "BN.PA", "RWE.DE", "BAS.DE", "8ZQ.DE", "NGL0.DE", "EBS.VI", "EBAY",
        "TCO0.DE", "3RB0.DE", "RHM.DE", "H6D0.DE", "BMW.DE", "TLX.DE", "MBG.DE", "CBK.DE",
        "DTG.DE", "HNR1.DE", "SGO.PA", "VODI.DE", "VOW3.DE", "VOW.DE", "IMB.L", "0VD.DE",
        "HEN.DE", "HEN3.DE", "ERCB.DE", "ERIC-A.ST", "AD.AS", "HEI.DE", "REP.DE", "FRE.DE",
        "ZX6.DE", "RYA.IR", "ADS.DE", "690D.DE", "SMP0.DE", "7HP.DE", "KHNZ.DE", "HOT.DE",
        "PHI1.DE", "VIE.PA", "1QZ.DE", "HM-B.ST", "HAL.DE", "VER.VI", "HLAG.DE", "OMV.VI",
        "VWSB.DE", "TEF.MC", "VTRS", "EBK.DE", "QS51.DE", "KGC", "RBI.VI", "22UA.DE",
        "SRT3.DE", "SRT.DE", "8TRA.DE", "MTX.DE", "BEI.DE", "KBX.DE", "CON.DE", "GIS.DE",
        "UN0.DE", "VNA.DE", "FSLR", "CBHD.DE"
    ],
    "XETRA MID CAP": [
        "AFR0.DE", "KGX.DE", "R3NK.DE", "WCH.DE", "TUI1.DE", "BION.SW", "AG1.DE", "AIXA.DE",
        "SIX3.DE", "SIX2.DE", "FIE.DE", "KRN.DE", "1SXP.DE", "FNTN.DE", "AMV0.DE", "SZG.DE",
        "AFX.DE", "FTK.DE", "PUM.DE", "E0P.DE", "BOSS.DE", "ALI1.DE", "SAX.DE", "OBCK.DE",
        "TEG.DE", "SDF.DE", "CEC.DE", "SZU.DE", "POST.VI", "AT1.DE", "GBF.DE", "E3B.DE",
        "JUN3.DE", "JEN.DE", "MVV1.DE", "ELG.DE", "DRW8.DE", "DRW3.DE", "S92.DE", "KWS.DE",
        "TKCC.DE", "YSN.DE", "GIL.DE"
    ],
}

FALLBACK_ALT = {
    "COCO.L": "CC=F", "SOYB.L": "ZS=F", "COFF.L": "KC=F", "SUGA.L": "SB=F",
    "CORN.L": "ZC=F", "WEAT.L": "ZW=F", "NGAS.L": "NG=F", "CRUD.L": "CL=F",
    "BRNT.L": "BZ=F", "COPA.L": "HG=F", "PHAG.L": "SI=F", "PPFD.SG": "SI=F",
    "SPDM.MI": "PA=F", "SPLT.MI": "PL=F",
    "RYA.IR": "RYAAY", "SPX1.DE": "SPX1.F",
    "ANDR.VI": "ANDR.F", "UQA.VI": "UQA.F", "VOE.VI": "VOE.F",
    "EBS.VI": "EBS.F", "RBI.VI": "RBI.F", "OMV.VI": "OMV.F",
    "VER.VI": "VER.F", "POST.VI": "POST.F",
    "ABEA.DE": "GOOGL", "ABEC.DE": "GOOG", "FB2A.DE": "META", "BRYN.DE": "BRK-B",
    "LLY.DE": "LLY", "WMT.DE": "WMT", "3V64.DE": "V", "AMD.DE": "AMD",
    "JNJ.DE": "JNJ", "PTX.DE": "PLTR", "5AP.DE": "PANW", "6MK.DE": "MRK",
    "BAC.DE": "BAC", "IBM.DE": "IBM", "LIN.DE": "LIN", "PEP.DE": "PEP",
    "PFE.DE": "PFE", "MMM.DE": "MMM", "FDX.DE": "FDX", "NKE.DE": "NKE",
    "2PP.DE": "PYPL", "HAL.DE": "HAL", "GIS.DE": "GIS",
}

# ==========================================
# 3. FUNCIONS MATEMÀTIQUES I INDICADORS
# ==========================================
def calc_lsma(series, length=89, offset=0):
    arr = series.to_numpy(dtype=float)
    if len(arr) < length:
        return pd.Series(np.nan, index=series.index)
    x = np.arange(length, dtype=float)
    x_mean = x.mean()
    weights = (1.0 / length) + (x - x_mean) * (length - 1 - offset - x_mean) / np.sum((x - x_mean) ** 2)
    valid = np.convolve(arr, weights[::-1], mode="valid")
    res = np.full(len(arr), np.nan)
    res[length - 1:] = valid
    return pd.Series(res, index=series.index)

def calc_alma(series, length=233, offset=0.5, sigma=3.0):
    arr = series.to_numpy(dtype=float)
    if len(arr) < length:
        return pd.Series(np.nan, index=series.index)
    m = offset * (length - 1)
    s = length / sigma
    i = np.arange(length, dtype=float)
    w = np.exp(-((i - m) ** 2) / (2.0 * (s ** 2)))
    w /= w.sum()
    valid = np.convolve(arr, w[::-1], mode="valid")
    res = np.full(len(arr), np.nan)
    res[length - 1:] = valid
    return pd.Series(res, index=series.index)

def calc_stoch_rsi_k(series, rsi_len=55, stoch_len=55, smooth_k=13):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / rsi_len, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / rsi_len, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    min_rsi = rsi.rolling(stoch_len).min()
    max_rsi = rsi.rolling(stoch_len).max()
    stoch = 100 * (rsi - min_rsi) / (max_rsi - min_rsi).replace(0, np.nan)
    return stoch.rolling(smooth_k).mean()

def detectar_zones_tancades(df_4h, k_rsi, ob_nivell=80.0, os_nivell=20.0, usar_high_low=True):
    closed_ob, closed_os = [], []
    highs = df_4h["High"] if usar_high_low else df_4h["Close"]
    lows  = df_4h["Low"]  if usar_high_low else df_4h["Close"]

    estat = None
    ob_max_p, ob_max_dt = -np.inf, None
    os_min_p, os_min_dt =  np.inf, None

    for dt, k_val, h_val, l_val in zip(df_4h.index, k_rsi.to_numpy(), highs.to_numpy(), lows.to_numpy()):
        if np.isnan(k_val) or np.isnan(h_val) or np.isnan(l_val):
            continue
        if k_val > ob_nivell:
            if estat == "OS":
                closed_os.append((float(os_min_p), os_min_dt))
                estat = "OB"
                ob_max_p, ob_max_dt = h_val, dt
            elif estat == "OB":
                if h_val > ob_max_p:
                    ob_max_p, ob_max_dt = h_val, dt
            else:
                estat = "OB"
                ob_max_p, ob_max_dt = h_val, dt
        elif k_val < os_nivell:
            if estat == "OB":
                closed_ob.append((float(ob_max_p), ob_max_dt))
                estat = "OS"
                os_min_p, os_min_dt = l_val, dt
            elif estat == "OS":
                if l_val < os_min_p:
                    os_min_p, os_min_dt = l_val, dt
            else:
                estat = "OS"
                os_min_p, os_min_dt = l_val, dt

    return closed_ob, closed_os

def obtenir_nom(tk, cache):
    if tk in cache:
        return cache[tk]
    try:
        info = yf.Ticker(tk).info
        nom_raw = info.get("shortName") or info.get("longName") or tk
        nom = " ".join(str(nom_raw).split())
    except Exception:
        nom = tk
    if len(nom) > 32:
        nom = nom[:31] + "…"
    cache[tk] = nom
    return nom

def avaluar_actiu(tk_mostra, cat, df_1h, nom_cache):
    """Avalua un sol actiu en 4H per a tots dos escàners d'una sola passada."""
    if df_1h.empty or len(df_1h) < 300:
        return None, None, False

    df_4h = df_1h.resample("4h", origin="start_day").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna()

    if len(df_4h) < ALMA_LEN + 5:
        return None, None, False

    close = df_4h["Close"]
    lsma  = calc_lsma(close, LSMA_LEN, LSMA_OFF)
    alma  = calc_alma(close, ALMA_LEN, ALMA_OFF, ALMA_SIGMA)
    k_rsi = calc_stoch_rsi_k(close, RSI_LEN, STOCH_LEN, SMOOTH_K)

    c = float(close.iloc[-1])
    l, l_prev, l_prev3 = float(lsma.iloc[-1]), float(lsma.iloc[-2]), float(lsma.iloc[-4])
    a, a_prev, a_prev3 = float(alma.iloc[-1]), float(alma.iloc[-2]), float(alma.iloc[-4])
    k = float(k_rsi.iloc[-1])

    if any(np.isnan(v) for v in [c, l, l_prev, l_prev3, a, a_prev, a_prev3, k]) or a == 0:
        return None, None, True

    dist       = ((l - a) / a) * 100.0
    dist_prev  = ((l_prev - a_prev) / a_prev) * 100.0
    dist_prev3 = ((l_prev3 - a_prev3) / a_prev3) * 100.0

    # --- ESCÀNER 1: CREUAMENT ALCISTA (+-1%) ---
    res_creu = None
    if abs(dist) <= MAX_DIST_PCT:
        cross_up = (lsma > alma) & (lsma.shift(1) <= alma.shift(1))
        cross_dn = (lsma < alma) & (lsma.shift(1) >= alma.shift(1))
        rec_up = bool(cross_up.iloc[-(LOOKBACK + 1):].any())
        rec_dn = bool(cross_dn.iloc[-(LOOKBACK + 1):].any())

        if not rec_dn:
            impuls_alcista = (dist > dist_prev) and (dist > dist_prev3)
            estat, prio = None, 99
            if dist >= 0:
                if rec_up or impuls_alcista:
                    if (rec_up and c > a and k < 80) or (c > l and c > a and k <= 40):
                        estat, prio = "★ COMPRA (Post-creu)", 1
                    elif rec_up:
                        estat, prio = "CREU ALCISTA ▲", 2
                    else:
                        estat, prio = "POST-CREU ▲", 3
            elif impuls_alcista:
                estat, prio = "PRE-CREU ▲", 4

            if estat is not None:
                res_creu = {
                    "Prio": prio,
                    "AbsDist": round(abs(dist), 4),
                    "Categoria": cat,
                    "Ticker": tk_mostra,
                    "Empresa / ETF": obtenir_nom(tk_mostra, nom_cache),
                    "Preu": round(c, 2),
                    "Estat 4H": estat,
                    "LSMA(89)": round(l, 2),
                    "ALMA(233)": round(a, 2),
                    "Dist. %": round(dist, 2),
                    "StochRSI": round(k, 1),
                }

    # --- ESCÀNER 2: COMPRESSIÓ ALCISTA (ZONES TANCADES STOCHRSI) ---
    res_comp = None
    if l > a:
        closed_ob, closed_os = detectar_zones_tancades(df_4h, k_rsi, OB_NIVELL, OS_NIVELL, USAR_HIGH_LOW)
        if len(closed_ob) >= 2 and len(closed_os) >= 2:
            max_sc_1, _       = closed_ob[-2]
            max_sc_2, dt_sc_2 = closed_ob[-1]
            min_sv_1, _       = closed_os[-2]
            min_sv_2, dt_sv_2 = closed_os[-1]

            if (max_sc_1 >= max_sc_2) and (min_sv_1 <= min_sv_2):
                rang_pct = ((max_sc_2 - min_sv_2) / c) * 100.0 if c > 0 else 999.0
                if c > max_sc_2:
                    situacio, prio_c = "Trencant ↑", 1
                elif c < min_sv_2:
                    situacio, prio_c = "Per sota mín ↓", 3
                else:
                    situacio, prio_c = "Dins compressió", 2

                res_comp = {
                    "Prio": prio_c,
                    "Categoria": cat,
                    "Ticker": tk_mostra,
                    "Empresa / ETF": obtenir_nom(tk_mostra, nom_cache),
                    "Preu": round(c, 2),
                    "Situació Preu": situacio,
                    "Màx SC 1": round(max_sc_1, 2),
                    "Màx SC 2": round(max_sc_2, 2),
                    "Mín SV 1": round(min_sv_1, 2),
                    "Mín SV 2": round(min_sv_2, 2),
                    "Rang %": round(rang_pct, 2),
                    "Dist. Mitj. %": round(dist, 2),
                    "StochRSI": round(k, 1),
                    "Data Màx 2": dt_sc_2.strftime("%d/%m/%y"),
                    "Data Mín 2": dt_sv_2.strftime("%d/%m/%y"),
                }

    return res_creu, res_comp, True

# ==========================================
# 4. EXECUCIÓ PRINCIPAL I EXPORTACIÓ A JSON
# ==========================================
def executar_escaneig(progress_callback=None):
    tickers = []
    ticker_a_cat = {}
    for cat, lst in ACTIUS_PER_CATEGORIA.items():
        for tk in lst:
            tickers.append(tk)
            ticker_a_cat[tk] = cat

    creuaments = []
    compressions = []
    sense_dades = []
    nom_cache = {}
    analitzats = 0
    batch_size = 40
    total_batches = (len(tickers) + batch_size - 1) // batch_size

    for b_idx, i in enumerate(range(0, len(tickers), batch_size)):
        batch = tickers[i:i + batch_size]
        if progress_callback:
            progress_callback((b_idx + 0.2) / (total_batches + 1), f"Descarregant bloc {b_idx + 1}/{total_batches}...")
        try:
            data = yf.download(
                batch, period="700d", interval="1h",
                group_by="ticker", auto_adjust=True, threads=True, progress=False
            )
        except Exception:
            sense_dades.extend(batch)
            continue

        if data.empty:
            sense_dades.extend(batch)
            continue

        es_multi = isinstance(data.columns, pd.MultiIndex)
        for tk in batch:
            try:
                if es_multi:
                    if tk not in data.columns.get_level_values(0):
                        sense_dades.append(tk)
                        continue
                    df_1h = data[tk].dropna(how="all")
                else:
                    df_1h = data.dropna(how="all")

                r_creu, r_comp, ok = avaluar_actiu(tk, ticker_a_cat[tk], df_1h, nom_cache)
                if ok:
                    analitzats += 1
                    if r_creu:
                        creuaments.append(r_creu)
                    if r_comp:
                        compressions.append(r_comp)
                else:
                    sense_dades.append(tk)
            except Exception:
                sense_dades.append(tk)

    # Segona passada automàtica (futurs o borses alternatives)
    pendents_alt = [(tk, FALLBACK_ALT[tk]) for tk in sense_dades if tk in FALLBACK_ALT]
    no_recuperats = [tk for tk in sense_dades if tk not in FALLBACK_ALT]

    if pendents_alt:
        if progress_callback:
            progress_callback(total_batches / (total_batches + 1), "Verificant codis alternatius...")
        alt_batch = list(dict.fromkeys([u for _, u in pendents_alt]))
        try:
            data_alt = yf.download(
                alt_batch, period="700d", interval="1h",
                group_by="ticker", auto_adjust=True, threads=True, progress=False
            )
            if not data_alt.empty:
                es_multi_alt = isinstance(data_alt.columns, pd.MultiIndex)
                for tk_orig, tk_alt in pendents_alt:
                    try:
                        if es_multi_alt:
                            if tk_alt not in data_alt.columns.get_level_values(0):
                                no_recuperats.append(tk_orig)
                                continue
                            df_1h = data_alt[tk_alt].dropna(how="all")
                        else:
                            df_1h = data_alt.dropna(how="all")

                        r_creu, r_comp, ok = avaluar_actiu(tk_alt, ticker_a_cat[tk_orig], df_1h, nom_cache)
                        if ok:
                            analitzats += 1
                            if r_creu:
                                creuaments.append(r_creu)
                            if r_comp:
                                compressions.append(r_comp)
                        else:
                            no_recuperats.append(tk_orig)
                    except Exception:
                        no_recuperats.append(tk_orig)
            else:
                no_recuperats.extend([tk for tk, _ in pendents_alt])
        except Exception:
            no_recuperats.extend([tk for tk, _ in pendents_alt])

    creuaments.sort(key=lambda x: (x["Prio"], x["AbsDist"]))
    for r in creuaments:
        r.pop("Prio", None)
        r.pop("AbsDist", None)

    compressions.sort(key=lambda x: (x["Prio"], x["Rang %"]))
    for r in compressions:
        r.pop("Prio", None)

    ara = datetime.now(ZoneInfo("Europe/Madrid")).strftime("%d/%m/%Y %H:%M (%Z)")

    payload = {
        "actualitzat": ara,
        "total_actius": len(tickers),
        "analitzats": analitzats,
        "sense_dades": sorted(set(no_recuperats)),
        "parametres": {
            "lsma": f"LSMA({LSMA_LEN}, {LSMA_OFF})",
            "alma": f"ALMA({ALMA_LEN}, {ALMA_OFF}, {ALMA_SIGMA})",
            "stoch_rsi": f"StochRSI({RSI_LEN}, {STOCH_LEN}, {SMOOTH_K})",
            "max_dist_pct": MAX_DIST_PCT,
            "ob_os": f">{int(OB_NIVELL)} / <{int(OS_NIVELL)}",
        },
        "creuaments": creuaments,
        "compressions": compressions,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    if progress_callback:
        progress_callback(1.0, "Escaneig completat!")

    return payload

if __name__ == "__main__":
    print("Executant escàner unificat 4H (363 actius)...")
    res = executar_escaneig()
    print(f"Fet! Actualitzat: {res['actualitzat']}")
    print(f"Analitzats: {res['analitzats']} / {res['total_actius']}")
    print(f"Creuaments alcistes (±{MAX_DIST_PCT}%): {len(res['creuaments'])}")
    print(f"Compressions StochRSI: {len(res['compressions'])}")
