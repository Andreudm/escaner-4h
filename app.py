import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Escàner 4H · LSMA / ALMA + StochRSI (EUR)",
    page_icon="📈",
    layout="wide",
)

DATA_PATH = Path("resultats.json")

def carregar_dades():
    if not DATA_PATH.exists():
        return None
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def assegurar_enllac_investing(df):
    """Garanteix que cada fila tingui la columna Investing.com fins i tot amb un JSON antic."""
    if "Investing.com" not in df.columns:
        df["Investing.com"] = df["Ticker"].astype(str).apply(
            lambda tk: f"https://es.investing.com/search/?q={quote(tk)}"
        )
    return df

def estil_creu(val):
    estils = {
        "★ COMPRA (Post-creu)": "background-color: #00A859; color: white; font-weight: bold",
        "CREU ALCISTA ▲":       "background-color: #00897B; color: white; font-weight: bold",
        "POST-CREU ▲":          "background-color: #2E7D32; color: white; font-weight: bold",
        "PRE-CREU ▲":           "background-color: #E65100; color: white; font-weight: bold",
    }
    return estils.get(val, "")

def estil_situacio(val):
    estils = {
        "Trencant ↑":      "background-color: #00A859; color: white; font-weight: bold",
        "Dins compressió": "background-color: #E65100; color: white; font-weight: bold",
        "Per sota mín ↓":  "background-color: #D32F2F; color: white; font-weight: bold",
    }
    return estils.get(val, "")

def estil_rsi(val):
    if val <= 20:
        return "background-color: #00897B; color: white"
    if val >= 80:
        return "background-color: #D32F2F; color: white"
    return ""

CONFIG_LINK_INV = {
    "Investing.com": st.column_config.LinkColumn(
        "Investing.com",
        display_text="Obrir ↗",
        help="Cerca l'actiu (en EUR / Xetra quan escau) a es.investing.com",
    )
}

st.title("📈 Escàner Tècnic 4H en EUR · LSMA(89) / ALMA(233) + StochRSI")

dades = carregar_dades()

if dades is None:
    st.warning("Encara no existeix `resultats.json`. Prem el botó de la barra lateral per fer la primera lectura o executa el flux a GitHub Actions.")

with st.sidebar:
    st.header("Filtres")
    cerca = st.text_input("Cerca per ticker o empresa", "").strip().lower()

    totes_cats = [
        "INDEX", "MATÈRIES PRIMES", "SECTORIALS", "TEMÀTICS",
        "XETRA MEGA CAP", "XETRA GRAN CAP", "XETRA MID CAP",
    ]
    cats_sel = st.multiselect("Categories", options=totes_cats, default=totes_cats)

    max_dist_ui = st.slider("Distància màx. creuament (±%)", 0.1, 1.0, 1.0, 0.05)

    estats_creu_opc = ["★ COMPRA (Post-creu)", "CREU ALCISTA ▲", "POST-CREU ▲", "PRE-CREU ▲"]
    estats_creu_sel = st.multiselect("Estats creuament", options=estats_creu_opc, default=estats_creu_opc)

    sit_opc = ["Trencant ↑", "Dins compressió", "Per sota mín ↓"]
    sit_sel = st.multiselect("Situació compressió", options=sit_opc, default=sit_opc)

    st.divider()
    st.subheader("Actualització")
    if dades:
        st.caption(f"Darrera lectura: **{dades['actualitzat']}**")
        st.caption(f"Actius analitzats: **{dades['analitzats']} / {dades['total_actius']}**")
        fx_ult = dades.get("fx_ultim", {})
        if "USD" in fx_ult:
            st.caption(f"EUR/USD aplicat: **{fx_ult['USD']:.4f}**")

    if st.button("🔄 Recalcular ara (~1–2 min)", use_container_width=True):
        import scanner
        barra = st.progress(0.0, text="Iniciant escaneig 4H...")
        def actualitza_barra(p, msg):
            barra.progress(min(max(p, 0.0), 1.0), text=msg)
        dades = scanner.executar_escaneig(progress_callback=actualitza_barra)
        st.success("Dades actualitzades en aquesta sessió!")
        st.rerun()

if dades is None:
    st.stop()

divisa_base = dades.get("parametres", {}).get("divisa_base", "")
simbol_preu = "€" if divisa_base.startswith("EUR") else ""
fmt_preu = f"{simbol_preu}{{:.2f}}"

df_creu_raw = pd.DataFrame(dades.get("creuaments", []))
df_comp_raw = pd.DataFrame(dades.get("compressions", []))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Darrera actualització", dades["actualitzat"].split(" (")[0])
c2.metric("Actius analitzats", f"{dades['analitzats']} / {dades['total_actius']}")
c3.metric("Creuaments alcistes (±1%)", len(df_creu_raw))
c4.metric("Compressions StochRSI", len(df_comp_raw))

tab1, tab2, tab3 = st.tabs([
    f"🚀 Creuaments Alcistes ({len(df_creu_raw)})",
    f"📐 Compressió StochRSI ({len(df_comp_raw)})",
    f"⚙️ Diagnòstic ({len(dades.get('sense_dades', []))})",
])

with tab1:
    if df_creu_raw.empty:
        st.info("Cap actiu presenta actualment un creuament alcista dins de ±1%.")
    else:
        df_c = df_creu_raw.copy()
        df_c = assegurar_enllac_investing(df_c)
        df_c = df_c[df_c["Categoria"].isin(cats_sel)]
        df_c = df_c[df_c["Estat 4H"].isin(estats_creu_sel)]
        df_c = df_c[df_c["Dist. %"].abs() <= max_dist_ui]
        if cerca:
            mask = (
                df_c["Ticker"].str.lower().str.contains(cerca, na=False)
                | df_c["Empresa / ETF"].str.lower().str.contains(cerca, na=False)
            )
            df_c = df_c[mask]

        if df_c.empty:
            st.warning("Cap valor coincideix amb els filtres seleccionats.")
        else:
            df_c = df_c.reset_index(drop=True)
            df_c.index = df_c.index + 1

            cols_c = [
                "Categoria", "Ticker", "Empresa / ETF", "Investing.com",
                "Preu", "Estat 4H", "LSMA(89)", "ALMA(233)", "Dist. %", "StochRSI",
            ]
            if "Divisa" in df_c.columns:
                cols_c.insert(4, "Divisa")
            df_c = df_c[cols_c]

            estil = (
                df_c.style
                .map(estil_creu, subset=["Estat 4H"])
                .map(estil_rsi, subset=["StochRSI"])
                .format({
                    "Preu": fmt_preu,
                    "LSMA(89)": fmt_preu,
                    "ALMA(233)": fmt_preu,
                    "Dist. %": "{:+.2f}%",
                    "StochRSI": "{:.1f}",
                })
            )
            st.dataframe(
                estil,
                use_container_width=True,
                height=min(600, 60 + 36 * len(df_c)),
                column_config=CONFIG_LINK_INV,
            )
            st.download_button(
                "⬇️ Descarregar CSV (Creuaments)",
                df_c.to_csv(index=False).encode("utf-8"),
                file_name="creuaments_alcistes_4h_eur.csv",
                mime="text/csv",
            )

with tab2:
    if df_comp_raw.empty:
        st.info("Cap actiu compleix actualment les tres condicions de compressió.")
    else:
        df_p = df_comp_raw.copy()
        df_p = assegurar_enllac_investing(df_p)
        df_p = df_p[df_p["Categoria"].isin(cats_sel)]
        df_p = df_p[df_p["Situació Preu"].isin(sit_sel)]
        if cerca:
            mask = (
                df_p["Ticker"].str.lower().str.contains(cerca, na=False)
                | df_p["Empresa / ETF"].str.lower().str.contains(cerca, na=False)
            )
            df_p = df_p[mask]

        if df_p.empty:
            st.warning("Cap valor coincideix amb els filtres seleccionats.")
        else:
            df_p = df_p.reset_index(drop=True)
            df_p.index = df_p.index + 1

            cols_ordre = [
                "Categoria", "Ticker", "Empresa / ETF", "Investing.com", "Preu", "Situació Preu",
                "Màx SC 1", "Màx SC 2", "Mín SV 1", "Mín SV 2", "Rang %",
                "Dist. Mitj. %", "StochRSI", "Data Màx 2", "Data Mín 2",
            ]
            if "Divisa" in df_p.columns:
                cols_ordre.insert(4, "Divisa")
            df_p = df_p[cols_ordre]

            estil_p = (
                df_p.style
                .map(estil_situacio, subset=["Situació Preu"])
                .map(estil_rsi, subset=["StochRSI"])
                .format({
                    "Preu": fmt_preu,
                    "Màx SC 1": fmt_preu,
                    "Màx SC 2": fmt_preu,
                    "Mín SV 1": fmt_preu,
                    "Mín SV 2": fmt_preu,
                    "Rang %": "{:.1f}%",
                    "Dist. Mitj. %": "{:+.2f}%",
                    "StochRSI": "{:.1f}",
                })
            )
            st.dataframe(
                estil_p,
                use_container_width=True,
                height=min(600, 60 + 36 * len(df_p)),
                column_config=CONFIG_LINK_INV,
            )
            st.download_button(
                "⬇️ Descarregar CSV (Compressions)",
                df_p.to_csv(index=False).encode("utf-8"),
                file_name="compressions_stochrsi_4h_eur.csv",
                mime="text/csv",
            )

with tab3:
    params = dades.get("parametres", {})
    st.markdown("**Paràmetres actius:**")
    st.write(params)
    fx_ult = dades.get("fx_ultim", {})
    if fx_ult:
        st.markdown("**Darrers tipus de canvi (1 EUR = X):**")
        st.write(fx_ult)
    sd = dades.get("sense_dades", [])
    if sd:
        st.markdown(f"**Actius sense prou historial 4H o no disponibles ({len(sd)}):**")
        st.code(", ".join(sd))
    else:
        st.success("Tots els actius han retornat dades correctament.")
