import json
import logging
from datetime import datetime
from urllib.parse import quote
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

# Parells FX de Yahoo Finance (unitats de divisa per 1 EUR)
FX_PAIRS = {
    "USD": "EURUSD=X",
    "GBP": "EURGBP=X",
    "CHF": "EURCHF=X",
    "DKK": "EURDKK=X",
    "SEK": "EURSEK=X",
}

# ==========================================
# 2. TOTS ELS 363 ACTIUS (EUA UNIFICATS A NYSE/NASDAQ + CONVERSIÓ A EUR)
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
        "AAPL", "GOOGL", "GOOG", "MSFT", "NVDA", "AMZN", "SPX1.DE", "AVGO",
        "META", "TSLA", "BRK-B", "LLY", "WMT", "MU", "V", "JPM",
        "AMD", "XOM", "JNJ", "MA", "CSCO", "ASME.DE", "PLTR", "PANW",
        "CVX", "PG", "KO", "ORCL", "GE", "MRK", "HD", "BAC",
        "INTC", "RTX", "R6C0.DE", "NFLX", "CAT", "IBM", "HSBA.L", "MS",
        "OR.PA", "AMGN", "GS", "WFC", "SAP.DE", "AMAT", "LIN", "DIS",
        "SIE.DE", "VZ", "BABA", "GILD", "MCD", "IXD1.DE", "MC.PA", "PEP",
        "ALV.DE", "ABT", "TTE.PA", "AIR.DE", "QCOM", "DE", "NOVO-B.CO", "IBE.MC",
        "SAN.MC", "T", "COP", "PFE", "ABI.BR", "SU.PA", "DTE.DE", "LMT",
        "UNV0.DE", "CRIN.DE", "RIO.L", "MO", "SAN.PA", "BA", "SPOT", "AIL.DE",
        "BBVA.MC", "CRM", "BATS.L", "ENR.DE", "SBUX", "MDT", "BMY", "BP.L",
        "BNP.PA", "ISP.MI", "ENEL.MI", "CS.PA", "MRNA", "GS71.DE", "MMM"
    ],
    "XETRA GRAN CAP": [
        "DWS.DE", "SY1.DE", "DHER.DE", "G1A.DE", "HAG.DE", "LHA.DE", "SPEA.DE", "FME.DE",
        "LULU", "NDX1.DE", "CA.PA", "SNAP", "QIA.DE", "EVK.DE", "8TI.DE", "ANDR.VI",
        "RNO.PA", "BNR.DE", "PAH3.DE", "EVD.DE", "HLE.DE", "RAA.DE", "UQA.VI", "DWNI.DE",
        "TKA.DE", "ZAL.DE", "NEM.DE", "G24.DE", "O5G.DE", "VOE.VI", "FRA.DE", "TKMS.DE",
        "1F80.DE", "H1W.DE", "NDA.DE", "FPE.DE", "FPE3.DE", "SHA0.DE", "IOS.DE", "SPG.DE",
        "UTDI.DE", "RRTL.DE", "BC8.DE", "OHB.DE", "NEX.PA", "LEG.DE", "NVJP.DE", "1U1.DE",
        "INN1.DE", "2FE.DE", "MUV2.DE", "GM", "CL", "ENI.DE", "G.MI", "FDX",
        "MRK.DE", "DDOG", "DHL.DE", "ENGI.PA", "BARC.L", "DG.PA", "LLOY.L", "IFX.DE",
        "DB1.DE", "SII.DE", "DBK.DE", "BAYN.DE", "ABR0.DE", "SHL.DE", "DGE.L", "EOAN.DE",
        "GLE.PA", "OXY", "F", "NKE", "FTE.DE", "PYPL", "NOKIA.HE", "P911.DE",
        "ARRD.DE", "BN.PA", "RWE.DE", "BAS.DE", "8ZQ.DE", "NGL0.DE", "EBS.VI", "EBAY",
        "TCO0.DE", "3RB0.DE", "RHM.DE", "H6D0.DE", "BMW.DE", "TLX.DE", "MBG.DE", "CBK.DE",
        "DTG.DE", "HNR1.DE", "SGO.PA", "VODI.DE", "VOW3.DE", "VOW.DE", "IMB.L", "0VD.DE",
        "HEN.DE", "HEN3.DE", "ERCB.DE", "ERIC-A.ST", "AD.AS", "HEI.DE", "REP.DE", "FRE.DE",
        "ZX6.DE", "RYA.IR", "ADS.DE", "690D.DE", "SMP0.DE", "HPQ", "KHC", "HOT.DE",
        "PHI1.DE", "VIE.PA", "COIN", "HM-B.ST", "HAL", "VER.VI", "HLAG.DE", "OMV.VI",
        "VWSB.DE", "TEF.MC", "VTRS", "EBK.DE", "QS51.DE", "KGC", "RBI.VI", "22UA.DE",
        "SRT3.DE", "SRT.DE", "8TRA.DE", "MTX.DE", "BEI.DE", "KBX.DE", "CON.DE", "GIS",
        "UN0.DE", "VNA.DE", "FSLR", "CBHD.DE"
    ],
    "XETRA MID CAP": [
        "AFR0.DE", "KGX.DE", "R3NK.DE", "WCH.DE", "TUI1.DE", "BION.SW", "AG1.DE", "AIXA.DE",
        "SIX3.DE", "SIX2.DE", "FIE.DE", "KRN.DE", "1SXP.DE", "FNTN.DE", "AMV0.DE", "SZG.DE",
        "AFX.DE", "FTK.DE", "PUM.DE", "ENPH", "BOSS.DE", "ALI1.DE", "SAX.DE", "OBCK.DE",
        "TEG.DE", "SDF.DE", "CEC.DE", "SZU.DE", "POST.VI", "AT1.DE", "GBF.DE", "E3B.DE",
        "JUN3.DE", "JEN.DE", "MVV1.DE", "ELG.DE", "DRW8.DE", "DRW3.DE", "S92.DE", "KWS.DE",
        "TKCC.DE", "YSN.DE", "GIL.DE"
    ],
}

# Símbols originals dels CSVs d'Investing.com per cercar directament l'actiu (en EUR / Xetra quan escau)
INVESTING_QUERY = {
    "EXS1.DE": "EXS1.VI", "EXSA.DE": "EXSA.VI", "COCO.L": "0FHM.MU", "SOYB.L": "OD7Q.DE", "COFF.L": "OD7B.DE",
    "SUGA.L": "OD7R.DE", "CORN.L": "OD7D.DE", "WEAT.L": "OD7S.DE", "AIGA.L": "OD7U.DE", "AIGE.L": "OD7W.DE",
    "TTFW.L": "EGASG.DE", "NGAS.L": "OD7L.DE", "CRUD.L": "OD7F.DE", "BRNT.L": "OOEA.DE", "NRGT.DE": "NRGTG.DE",
    "AIGI.L": "OD7Z.DE", "NICK.L": "OD7M.DE", "ALUM.L": "OD7A.DE", "COPA.L": "OD7C.DE", "PHPM.L": "VZLE.DE",
    "PHAG.L": "VZLC.DE", "DFEN.DE": "DFENG.DE", "AAPL": "AAPL.DE", "GOOGL": "ABEA.DE", "GOOG": "ABECG.DE",
    "MSFT": "MSFT.DE", "NVDA": "NVDA.DE", "AMZN": "AMZN.DE", "AVGO": "1YD.DE", "META": "FB2A.DE",
    "TSLA": "TSLA.DE", "BRK-B": "BRKb.DE", "LLY": "LLY.DE", "WMT": "WMT.DE", "MU": "MU.DE",
    "V": "Va.DE", "JPM": "JPM.DE", "AMD": "AMD.DE", "XOM": "7DZ.DE", "JNJ": "JNJ.DE",
    "MA": "MA.DE", "CSCO": "CSCO.DE", "PLTR": "PTXG.DE", "PANW": "5AP.DE", "CVX": "CVX.DE",
    "PG": "PG.DE", "KO": "KO.DE", "ORCL": "ORCL.DE", "GE": "GCP.DE", "MRK": "MRK.DE",
    "HD": "HD.DE", "BAC": "BAC.DE", "INTC": "INTC.DE", "RTX": "5UR.DE", "NFLX": "NFLO.DE",
    "CAT": "CAT1.DE", "IBM": "IBM.DE", "HSBA.L": "HSBA.DE", "MS": "MWD.DE", "OR.PA": "OREP.DE",
    "AMGN": "AMGN.DE", "GS": "GS.DE", "WFC": "NOB.DE", "SAP.DE": "SAPG", "AMAT": "AMAT.DE",
    "LIN": "LIN.DE", "DIS": "DIS.DE", "SIE.DE": "SIEGn", "VZ": "VZ.DE", "BABA": "AHLAy.DE",
    "GILD": "GILD.DE", "MCD": "MCD.DE", "MC.PA": "LVMH.DE", "PEP": "PEP.DE", "ALV.DE": "ALVG",
    "ABT": "ABT.DE", "TTE.PA": "TOTF.DE", "AIR.DE": "AIRG.DE", "QCOM": "QCOM.DE", "DE": "DE.DE",
    "NOVO-B.CO": "NOVG.DE", "IBE.MC": "IBE.DE", "SAN.MC": "SAN.DE", "T": "T.DE", "COP": "COP.DE",
    "PFE": "PFE.DE", "ABI.BR": "ABI.DE", "SU.PA": "SCHN.DE", "DTE.DE": "DTEGn", "LMT": "LMT.DE",
    "CRIN.DE": "CRIG.DE", "RIO.L": "RIO.DE", "MO": "MO.DE", "SAN.PA": "SASY.DE", "BA": "BA.DE",
    "SPOT": "639.DE", "BBVA.MC": "BBVA.DE", "CRM": "FOO.DE", "BATS.L": "BATS.DE", "ENR.DE": "ENR1n",
    "SBUX": "SBUX.DE", "MDT": "2M6.DE", "BMY": "BMY.DE", "BP.L": "BP.DE", "BNP.PA": "BNPP.DE",
    "ISP.MI": "ISP.DE", "ENEL.MI": "ENEI.DE", "CS.PA": "AXAF.DE", "MRNA": "0QF.DE", "MMM": "MMM.DE",
    "DWS.DE": "DWSG", "SY1.DE": "SY1G", "DHER.DE": "DHER", "G1A.DE": "G1AG", "HAG.DE": "HAGG.DE",
    "LHA.DE": "LHAG", "FME.DE": "FMEG", "LULU": "33L.DE", "NDX1.DE": "NDXG", "CA.PA": "CARR.DE",
    "SNAP": "1SI.DE", "QIA.DE": "QIA", "EVK.DE": "EVKn", "ANDR.VI": "ANDR.DE", "RNO.PA": "RENA.DE",
    "BNR.DE": "BNRGn", "PAH3.DE": "PSHG_p", "EVD.DE": "EVDG", "RAA.DE": "RAAG", "UQA.VI": "UNIQ.DE",
    "DWNI.DE": "DWNG", "TKA.DE": "TKAG", "ZAL.DE": "ZALG", "NEM.DE": "NEKG.DE", "G24.DE": "G24n",
    "VOE.VI": "VOES.DE", "FRA.DE": "FRAG", "NDA.DE": "NAFG", "FPE.DE": "FPEn.DE", "FPE3.DE": "FPE3_p",
    "SHA0.DE": "SHA0n.DE", "IOS.DE": "IOSn.DE", "SPG.DE": "SPGG.DE", "UTDI.DE": "UTDI", "RRTL.DE": "RRTL",
    "BC8.DE": "BC8G", "OHB.DE": "OHBG.DE", "NEX.PA": "NEXS.DE", "LEG.DE": "LEGn", "MUV2.DE": "MUVGn",
    "GM": "GMC.DE", "CL": "CL.DE", "G.MI": "GASI.DE", "FDX": "FDX.DE", "MRK.DE": "MRCG",
    "DDOG": "3QD.DE", "DHL.DE": "DHLn", "ENGI.PA": "GSZ.DE", "BARC.L": "BARC.DE", "DG.PA": "SGEF.DE",
    "LLOY.L": "LLOY.DE", "IFX.DE": "IFXGn", "DB1.DE": "DB1Gn", "SII.DE": "SIIG.DE", "DBK.DE": "DBKGn",
    "BAYN.DE": "BAYGn", "SHL.DE": "SHLG", "DGE.L": "DGE.DE", "EOAN.DE": "EONGn", "GLE.PA": "SOGN.DE",
    "OXY": "OXY.DE", "F": "F.DE", "NKE": "NKE.DE", "PYPL": "2PP.DE", "NOKIA.HE": "NOKS.DE",
    "P911.DE": "P911_p.DE", "BN.PA": "DANO.DE", "RWE.DE": "RWEG", "BAS.DE": "BASFn", "EBS.VI": "ERST.DE",
    "EBAY": "EBAY.DE", "RHM.DE": "RHMG", "BMW.DE": "BMWG", "TLX.DE": "TLXGn", "MBG.DE": "MBGn",
    "CBK.DE": "CBKG", "DTG.DE": "DTGGe", "HNR1.DE": "HNRGn", "SGO.PA": "SGOB.DE", "VOW3.DE": "VOWG_p",
    "VOW.DE": "VOWG", "IMB.L": "IMT.DE", "HEN.DE": "HNKG", "HEN3.DE": "HNKG_p", "ERCB.DE": "ERICb.DE",
    "ERIC-A.ST": "ERICa.DE", "AD.AS": "AHOG.DE", "HEI.DE": "HEIG", "FRE.DE": "FREn", "RYA.IR": "RYA.DE",
    "ADS.DE": "ADSGn", "HPQ": "7HP.DE", "KHC": "KHNZ.DE", "HOT.DE": "HOTG", "VIE.PA": "VIE.DE",
    "COIN": "1QZ.DE", "HM-B.ST": "HEMS.DE", "HAL": "HAL.DE", "VER.VI": "VERB.DE", "HLAG.DE": "HLAG",
    "OMV.VI": "OMVV.DE", "TEF.MC": "TEF.DE", "VTRS": "VIA1.DE", "EBK.DE": "EBKG.DE", "KGC": "KGC.DE",
    "RBI.VI": "RBIV.DE", "22UA.DE": "22UAy.DE", "SRT3.DE": "SATG_p.DE", "SRT.DE": "SATG.DE", "MTX.DE": "MTXGn",
    "BEI.DE": "BEIG", "KBX.DE": "KBX", "CON.DE": "CONG", "GIS": "GIS.DE", "UN0.DE": "UN0k",
    "VNA.DE": "VNAn", "FSLR": "FSLR.DE", "KGX.DE": "KGX", "WCH.DE": "WCHG", "TUI1.DE": "TUI1n",
    "BION.SW": "BIONn.DE", "AG1.DE": "AG1G.DE", "AIXA.DE": "AIXGn", "SIX3.DE": "SIXG_p.DE", "SIX2.DE": "SIXG",
    "FIE.DE": "FIEG", "KRN.DE": "KRNG", "FNTN.DE": "FNTGn", "AMV0.DE": "AMV0n.DE", "SZG.DE": "SZGG",
    "AFX.DE": "AFXG.DE", "FTK.DE": "FTKn", "PUM.DE": "PUMG", "ENPH": "E0P.DE", "BOSS.DE": "BOSSn",
    "SAX.DE": "SAXG", "TEG.DE": "TEGG", "SDF.DE": "SDFGn", "CEC.DE": "CECG", "SZU.DE": "SZUG",
    "POST.VI": "POST.DE", "GBF.DE": "GBFG", "JUN3.DE": "JUNG_p", "JEN.DE": "JENGn", "MVV1.DE": "MVVGn.DE",
    "ELG.DE": "ELGG", "DRW8.DE": "DRWG.DE", "DRW3.DE": "DRWG_p.DE", "S92.DE": "S92G", "KWS.DE": "KWSG.DE",
    "YSN.DE": "YSNG.DE", "GIL.DE": "GILG"
}

# Rescat secundari per a matèries primes (futurs subjacents) i borses europees alternatives
FALLBACK_ALT = {
    "COCO.L": "CC=F", "SOYB.L": "ZS=F", "COFF.L": "KC=F", "SUGA.L": "SB=F",
    "CORN.L": "ZC=F", "WEAT.L": "ZW=F", "NGAS.L": "NG=F", "CRUD.L": "CL=F",
    "BRNT.L": "BZ=F", "COPA.L": "HG=F", "PHAG.L": "SI=F", "PPFD.SG": "SI=F",
    "SPDM.MI": "PA=F", "SPLT.MI": "PL=F",
    "RYA.IR": "RYAAY", "SPX1.DE": "SPX1.F",
    "ANDR.VI": "ANDR.F", "UQA.VI": "UQA.F", "VOE.VI": "VOE.F",
    "EBS.VI": "EBS.F", "RBI.VI": "RBI.F", "OMV.VI": "OMV.F",
    "VER.VI": "VER.F", "POST.VI": "POST.F",
}

def url_investing(tk_orig):
    q = INVESTING_QUERY.get(tk_orig, tk_orig)
    return f"https://es.investing.com/search/?q={quote(q)}"

# ==========================================
# 3. GESTIÓ DE DIVISES I CONVERSIÓ A EUROS
# ==========================================
def descarregar_fx():
    """Descarrega sèries 1H de tipus de canvi EUR/XXX (700 dies)."""
    fx_map = {}
    symbols = list(FX_PAIRS.values())
    try:
        data = yf.download(
            symbols, period="700d", interval="1h",
            group_by="ticker", auto_adjust=False, threads=True, progress=False
        )
        if data.empty:
            return fx_map
        es_multi = isinstance(data.columns, pd.MultiIndex)
        for div, sym in FX_PAIRS.items():
            try:
                sub = data[sym] if (es_multi and sym in data.columns.get_level_values(0)) else (data if not es_multi else None)
                if sub is not None and "Close" in sub.columns:
                    s = sub["Close"].dropna()
                    if not s.empty:
                        fx_map[div] = s
            except Exception:
                continue
    except Exception:
        pass
    return fx_map

def obtenir_divisa(tk, cache):
    """Determina la divisa de cotització evitant peticions innecessàries per a borses conegudes."""
    if tk in cache:
        return cache[tk]

    eur_suffixes = (".DE", ".PA", ".MI", ".MC", ".AS", ".BR", ".VI", ".HE", ".IR", ".F")
    if tk.endswith(eur_suffixes):
        div = "EUR"
    elif tk.endswith(".CO"):
        div = "DKK"
    elif tk.endswith(".ST"):
        div = "SEK"
    elif tk.endswith(".SW"):
        div = "CHF"
    elif "." not in tk or tk.endswith("=F"):
        div = "USD"
    else:
        div = "EUR" if tk.endswith(".SG") else "USD"
        try:
            t_obj = yf.Ticker(tk)
            meta = t_obj.get_history_metadata() or {}
            detected = meta.get("currency")
            if not detected:
                info = t_obj.info or {}
                detected = info.get("currency")
            if detected:
                div = str(detected).strip()
        except Exception:
            pass

    cache[tk] = div
    return div

def convertir_ohlc_a_eur(df_1h, divisa, fx_map):
    """
    Converteix tota la sèrie OHLC 1H a EUR abans de muntar les espelmes de 4H i calcular indicadors.
    Divideix O/H/L/C per la mateixa taxa horària EUR/XXX per preservar la geometria de cada espelma.
    """
    if divisa == "EUR":
        return df_1h, "EUR"

    factor_escala = 1.0
    div_norm = divisa
    if divisa in ("GBp", "GBX", "GBx"):
        factor_escala = 0.01
        div_norm = "GBP"

    fx_s = fx_map.get(div_norm)
    if fx_s is None or fx_s.empty:
        return df_1h, f"{divisa} (sense FX)"

    out = df_1h.copy()
    idx_utc = pd.to_datetime(out.index, utc=True).astype("datetime64[ns, UTC]")
    fx_idx_utc = pd.to_datetime(fx_s.index, utc=True).astype("datetime64[ns, UTC]")

    left = pd.DataFrame({"ts": idx_utc, "_pos": np.arange(len(out))}).sort_values("ts")
    right = (
        pd.DataFrame({"ts": fx_idx_utc, "fx": pd.to_numeric(fx_s.to_numpy(), errors="coerce")})
        .dropna()
        .drop_duplicates(subset=["ts"], keep="last")
        .sort_values("ts")
    )
    if right.empty:
        return df_1h, f"{divisa} (sense FX)"

    merged = pd.merge_asof(left, right, on="ts", direction="backward")
    merged["fx"] = merged["fx"].bfill().fillna(float(right["fx"].iloc[0]))
    merged = merged.sort_values("_pos")
    rates = merged["fx"].to_numpy(dtype=float)

    if np.any(np.isnan(rates)) or np.any(rates <= 0):
        return df_1h, f"{divisa} (sense FX)"

    for col in ("Open", "High", "Low", "Close"):
        if col in out.columns:
            out[col] = (out[col].to_numpy(dtype=float) * factor_escala) / rates

    return out, f"{divisa}→EUR"

# ==========================================
# 4. FUNCIONS MATEMÀTIQUES I INDICADORS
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

def avaluar_actiu(tk_mostra, tk_orig, cat, df_1h, nom_cache, divisa_cache, fx_map):
    """Avalua un sol actiu en EUR i temporalitat 4H per a tots dos escàners d'una sola passada."""
    if df_1h.empty or len(df_1h) < 300:
        return None, None, False

    divisa = obtenir_divisa(tk_mostra, divisa_cache)
    df_1h_eur, etq_div = convertir_ohlc_a_eur(df_1h, divisa, fx_map)

    df_4h = df_1h_eur.resample("4h", origin="start_day").agg({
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

    enllac_inv = url_investing(tk_orig)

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
                    "Investing.com": enllac_inv,
                    "Divisa": etq_div,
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
                    "Investing.com": enllac_inv,
                    "Divisa": etq_div,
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
# 5. EXECUCIÓ PRINCIPAL I EXPORTACIÓ A JSON
# ==========================================
def executar_escaneig(progress_callback=None):
    tickers = []
    ticker_a_cat = {}
    for cat, lst in ACTIUS_PER_CATEGORIA.items():
        for tk in lst:
            tickers.append(tk)
            ticker_a_cat[tk] = cat

    if progress_callback:
        progress_callback(0.05, "Descarregant tipus de canvi horaris (FX → EUR)...")
    fx_map = descarregar_fx()

    creuaments = []
    compressions = []
    sense_dades = []
    nom_cache = {}
    divisa_cache = {}
    analitzats = 0
    batch_size = 40
    total_batches = (len(tickers) + batch_size - 1) // batch_size

    for b_idx, i in enumerate(range(0, len(tickers), batch_size)):
        batch = tickers[i:i + batch_size]
        if progress_callback:
            progress_callback(0.1 + 0.8 * (b_idx / total_batches), f"Descarregant bloc {b_idx + 1}/{total_batches}...")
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

                r_creu, r_comp, ok = avaluar_actiu(tk, tk, ticker_a_cat[tk], df_1h, nom_cache, divisa_cache, fx_map)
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
            progress_callback(0.92, "Verificant codis alternatius...")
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

                        r_creu, r_comp, ok = avaluar_actiu(tk_alt, tk_orig, ticker_a_cat[tk_orig], df_1h, nom_cache, divisa_cache, fx_map)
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
    fx_resum = {div: round(float(s.iloc[-1]), 4) for div, s in fx_map.items()}

    payload = {
        "actualitzat": ara,
        "total_actius": len(tickers),
        "analitzats": analitzats,
        "sense_dades": sorted(set(no_recuperats)),
        "fx_ultim": fx_resum,
        "parametres": {
            "divisa_base": "EUR (conversió horària OHLC)",
            "accions_eua": "Unificades a NYSE/Nasdaq (convertides a EUR)",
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
    print("Executant escàner unificat 4H en EUR (363 actius, EUA unificats a NYSE/Nasdaq)...")
    res = executar_escaneig()
    print(f"Fet! Actualitzat: {res['actualitzat']}")
    print(f"Tipus de canvi utilitzats: {res['fx_ultim']}")
    print(f"Analitzats: {res['analitzats']} / {res['total_actius']}")
    print(f"Creuaments alcistes (±{MAX_DIST_PCT}%): {len(res['creuaments'])}")
    print(f"Compressions StochRSI: {len(res['compressions'])}")
