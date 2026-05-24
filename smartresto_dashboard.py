"""
╔══════════════════════════════════════════════════════════════════════════════╗
║   SmartResto & TalkTable — Dashboard Analytique Interactif (Streamlit)      ║
║   Auteur  : Gogaing Foguen Baudouin Legrand                                  ║
║   Projet  : Orange Digital Center — Cohorte MAKERS                          ║
╚══════════════════════════════════════════════════════════════════════════════╝

Lancement :
    streamlit run smartresto_dashboard.py --server.port 8501

Pages disponibles :
  🏠 Dashboard KPIs
  📈 Chiffre d'Affaires & Tendances
  🍽️  Analyse des Plats
  ⭐ Satisfaction Clients
  👥 Segmentation RFM
  📅 Réservations
  📦 Stock & Alertes
  🤖 Modèles ML (Prédiction & Classification)
  📋 Données Brutes
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import json
import warnings
from datetime import datetime, date, timedelta

# ML imports
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              accuracy_score, classification_report, confusion_matrix)
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")

# ── CONFIGURATION PAGE ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SmartResto — Analytics Dashboard",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── PALETTE COULEURS ──────────────────────────────────────────────────────────
COLORS = {
    "primary":   "#1A3A5C",
    "secondary": "#E74C3C",
    "gold":      "#F0A500",
    "success":   "#27AE60",
    "warning":   "#F39C12",
    "purple":    "#8E44AD",
    "teal":      "#16A085",
    "orange":    "#D35400",
}
PALETTE = list(COLORS.values())

# ── CSS GLOBAL ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Fond principal */
    .main { background-color: #F8FAFC; }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0D2137 0%, #1A3A5C 100%);
    }
    section[data-testid="stSidebar"] * { color: #ECF0F1 !important; }
    section[data-testid="stSidebar"] .stRadio label { font-size: 14px; }
    section[data-testid="stSidebar"] hr { border-color: #F0A500; }

    /* KPI Cards */
    .kpi-card {
        background: white;
        border-radius: 12px;
        padding: 20px 16px;
        text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        border-left: 5px solid #1A3A5C;
        margin-bottom: 10px;
        transition: transform 0.2s;
    }
    .kpi-card:hover { transform: translateY(-2px); box-shadow: 0 4px 20px rgba(0,0,0,0.12); }
    .kpi-value { font-size: 28px; font-weight: 800; color: #1A3A5C; margin: 6px 0; }
    .kpi-label { font-size: 12px; color: #7F8C8D; text-transform: uppercase; letter-spacing: 0.8px; }
    .kpi-delta { font-size: 12px; margin-top: 4px; }
    .kpi-up   { color: #27AE60; }
    .kpi-down { color: #E74C3C; }

    /* Section header */
    .section-header {
        background: linear-gradient(135deg, #1A3A5C 0%, #2E6DA4 100%);
        color: white !important;
        padding: 12px 20px;
        border-radius: 10px;
        margin: 20px 0 16px 0;
        font-size: 18px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    
    /* Alerte */
    .alerte-box {
        background: #FDEDEC;
        border-left: 5px solid #E74C3C;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 8px 0;
        font-size: 13px;
    }
    .ok-box {
        background: #EAFAF1;
        border-left: 5px solid #27AE60;
        padding: 12px 16px;
        border-radius: 6px;
        margin: 8px 0;
        font-size: 13px;
    }

    /* Table styling */
    .dataframe { font-size: 12px; }
    
    /* Footer */
    .footer {
        text-align: center;
        color: #95A5A6;
        font-size: 11px;
        padding: 20px;
        border-top: 1px solid #ECF0F1;
        margin-top: 40px;
    }
</style>
""", unsafe_allow_html=True)

# ── CHARGEMENT DONNÉES (cache) ────────────────────────────────────────────────
DATA_DIR = "/home/claude/smartresto_data"

@st.cache_data(ttl=300)
def load_data():
    files = {
        "commandes":      "11_commandes.csv",
        "lignes":         "12_lignes_commande.csv",
        "plats":          "01_plats.csv",
        "boissons":       "02_boissons.csv",
        "clients":        "09_clients_locaux.csv",
        "avis":           "13_avis_clients.csv",
        "reservations":   "14_reservations.csv",
        "ingredients":    "04_ingredients.csv",
        "stock_mouv":     "15_stock_mouvements.csv",
        "personnel":      "08_personnel.csv",
        "sessions":       "17_sessions_talktable.csv",
        "cmd_fourn":      "16_commandes_fournisseur.csv",
    }
    data = {}
    for k, f in files.items():
        path = os.path.join(DATA_DIR, f)
        if os.path.exists(path):
            data[k] = pd.read_csv(path, encoding="utf-8-sig")
    
    # Transformations
    df = data["commandes"]
    df["Date_Commande"]  = pd.to_datetime(df["Date_Commande"])
    df["Heure_Int"]      = pd.to_datetime(df["Heure_Commande"], format="%H:%M:%S", errors="coerce").dt.hour
    df["Annee_Mois"]     = df["Date_Commande"].dt.to_period("M").astype(str)
    df["Jour_Sem"]       = df["Date_Commande"].dt.day_name()
    df["Weekend"]        = df["Date_Commande"].dt.dayofweek >= 5
    df["Total_Commande"].fillna(df["Total_Commande"].median(), inplace=True)
    df["Temps_Attente_Min"].fillna(df["Temps_Attente_Min"].median(), inplace=True)
    data["commandes"] = df

    data["avis"]["Date_Avis"] = pd.to_datetime(data["avis"]["Date_Avis"])
    data["avis"]["Note_Globale"] = data["avis"][["Note_Plat","Note_Service","Note_Ambiance"]].mean(axis=1).round(2)
    data["reservations"]["Date_Reservation"] = pd.to_datetime(data["reservations"]["Date_Reservation"])
    data["ingredients"]["Alerte"] = data["ingredients"]["Quantite_Actuelle"] < data["ingredients"]["Seuil_Alerte_Stock"]
    data["ingredients"]["Valeur_Stock"] = data["ingredients"]["Quantite_Actuelle"] * data["ingredients"]["Prix_Unitaire"]

    return data

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
def sidebar():
    with st.sidebar:
        st.markdown("## 🍽️ SmartResto")
        st.markdown("**TalkTable Analytics**")
        st.markdown("---")
        
        page = st.radio("Navigation", [
            "🏠 Dashboard KPIs",
            "📈 CA & Tendances",
            "🍽️ Analyse des Plats",
            "⭐ Satisfaction Clients",
            "👥 Segmentation RFM",
            "📅 Réservations",
            "📦 Stock & Alertes",
            "🤖 Modèles ML",
            "📋 Données Brutes",
        ])
        
        st.markdown("---")
        st.markdown("### 🎛️ Filtres Globaux")
        
        data = load_data()
        df = data["commandes"]
        
        date_min = df["Date_Commande"].min().date()
        date_max = df["Date_Commande"].max().date()
        
        date_range = st.date_input(
            "Période d'analyse",
            value=(date_min, date_max),
            min_value=date_min,
            max_value=date_max,
        )
        
        annees = sorted(df["Annee"].unique().tolist())
        sel_annees = st.multiselect("Années", annees, default=annees)
        
        statuts = df["Statut_Commande"].unique().tolist()
        sel_statuts = st.multiselect("Statuts commande", statuts, default=["Livrée"])
        
        st.markdown("---")
        st.markdown(
            "<div style='font-size:11px;color:#95A5A6;text-align:center'>"
            "🇨🇲 Données contexte camerounais<br>"
            "Jan 2024 – Déc 2025<br>"
            f"Actualisé : {datetime.now().strftime('%d/%m/%Y %H:%M')}"
            "</div>",
            unsafe_allow_html=True
        )
    
    return page, date_range, sel_annees, sel_statuts, data

# ── HELPERS ───────────────────────────────────────────────────────────────────
def kpi_card(col, value, label, delta=None, color="#1A3A5C", icon=""):
    delta_html = ""
    if delta is not None:
        cls = "kpi-up" if delta >= 0 else "kpi-down"
        sym = "▲" if delta >= 0 else "▼"
        delta_html = f'<div class="kpi-delta {cls}">{sym} {abs(delta):.1f}%</div>'
    col.markdown(f"""
        <div class="kpi-card" style="border-left-color:{color}">
            <div class="kpi-label">{icon} {label}</div>
            <div class="kpi-value" style="color:{color}">{value}</div>
            {delta_html}
        </div>
    """, unsafe_allow_html=True)

def section(title, icon=""):
    st.markdown(f'<div class="section-header">{icon} {title}</div>', unsafe_allow_html=True)

def filter_df(df, date_range, sel_annees, sel_statuts):
    if len(date_range) == 2:
        df = df[(df["Date_Commande"].dt.date >= date_range[0]) & 
                (df["Date_Commande"].dt.date <= date_range[1])]
    if sel_annees:
        df = df[df["Annee"].isin(sel_annees)]
    if sel_statuts:
        df = df[df["Statut_Commande"].isin(sel_statuts)]
    return df


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — DASHBOARD KPIs
# ══════════════════════════════════════════════════════════════════════════════
def page_dashboard(data, date_range, sel_annees, sel_statuts):
    st.title("🏠 Dashboard — Tableau de Bord SmartResto")
    st.caption(f"Restaurant connecté — Douala, Cameroun  |  Données {date_range[0] if len(date_range)>0 else ''} → {date_range[1] if len(date_range)>1 else ''}")
    
    df = filter_df(data["commandes"], date_range, sel_annees, sel_statuts)
    df_all = data["commandes"]  # pour calculs globaux
    
    total_cmd   = len(df)
    ca_total    = df["Total_Commande"].sum()
    ca_moyen    = df["Total_Commande"].mean()
    taux_comp   = len(df[df["Statut_Commande"]=="Livrée"]) / len(df_all) * 100 if len(df_all) else 0
    taux_annul  = len(df_all[df_all["Statut_Commande"]=="Annulée"]) / len(df_all) * 100 if len(df_all) else 0
    temps_moy   = df["Temps_Attente_Min"].mean()
    note_moy    = data["avis"]["Note_Globale"].mean()
    nb_clients  = len(data["clients"])
    
    section("Indicateurs Clés de Performance", "📊")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpi_card(c1, f"{ca_total/1_000_000:.1f}M FCFA", "CA Total",       color=COLORS["primary"],   icon="💰")
    kpi_card(c2, f"{total_cmd:,}",                    "Commandes",      color=COLORS["teal"],      icon="📋")
    kpi_card(c3, f"{ca_moyen:,.0f}",                  "Panier Moyen",   color=COLORS["purple"],    icon="🛒")
    kpi_card(c4, f"{taux_comp:.1f}%",                 "Taux Complétion",color=COLORS["success"],   icon="✅")
    kpi_card(c5, f"{note_moy:.2f}/5",                 "Satisfaction",   color=COLORS["gold"],      icon="⭐")
    kpi_card(c6, f"{temps_moy:.0f} min",              "Attente Moy.",   color=COLORS["warning"],   icon="⏱")

    st.markdown("&nbsp;")
    c7, c8, c9, c10, c11, c12 = st.columns(6)
    kpi_card(c7,  f"{nb_clients:,}",                                       "Clients",          color=COLORS["primary"],   icon="👥")
    kpi_card(c8,  f"{len(data['clients'][data['clients']['Client_Fidele']])}", "Clients Fidèles", color=COLORS["gold"],  icon="💎")
    kpi_card(c9,  f"{len(data['reservations']):,}",                        "Réservations",     color=COLORS["teal"],      icon="📅")
    kpi_card(c10, f"{taux_annul:.1f}%",                                    "Taux Annulation",  color=COLORS["secondary"], icon="❌")
    kpi_card(c11, f"{data['ingredients']['Alerte'].sum()}",                 "Alertes Stock",    color=COLORS["orange"],    icon="⚠️")
    kpi_card(c12, f"{data['ingredients']['Valeur_Stock'].sum()/1000:.0f}k", "Valeur Stock",     color=COLORS["success"],   icon="📦")

    # Deux colonnes : CA mensuel + Répartition statuts
    section("Vue d'Ensemble", "📉")
    col_l, col_r = st.columns([3, 2])
    
    with col_l:
        monthly = (df_all[df_all["Statut_Commande"]=="Livrée"]
                   .groupby("Annee_Mois")["Total_Commande"].sum()
                   .reset_index().rename(columns={"Total_Commande":"CA","Annee_Mois":"Mois"}))
        fig = px.area(monthly, x="Mois", y="CA",
                      title="Évolution du CA Mensuel (FCFA)",
                      color_discrete_sequence=[COLORS["primary"]],
                      template="simple_white")
        fig.update_traces(fill="tozeroy", fillcolor="rgba(26,58,92,0.15)")
        fig.update_layout(height=300, margin=dict(t=40,b=20,l=20,r=20),
                          xaxis_tickangle=-45, yaxis_title="CA (FCFA)",
                          title_font_color=COLORS["primary"])
        st.plotly_chart(fig, use_container_width=True)
    
    with col_r:
        stat_cnt = df_all["Statut_Commande"].value_counts().reset_index()
        stat_cnt.columns = ["Statut","Nb"]
        fig2 = px.pie(stat_cnt, names="Statut", values="Nb",
                      title="Répartition des Statuts",
                      color_discrete_sequence=PALETTE,
                      hole=0.4, template="simple_white")
        fig2.update_layout(height=300, margin=dict(t=40,b=10,l=10,r=10),
                           title_font_color=COLORS["primary"])
        st.plotly_chart(fig2, use_container_width=True)

    # Commandes par heure + Mode paiement
    col_a, col_b = st.columns(2)
    with col_a:
        heure = df.groupby("Heure_Int")["ID_Commande"].count().reset_index(name="Nb")
        def heure_color(h):
            if 12 <= h <= 14: return COLORS["secondary"]
            if 19 <= h <= 22: return COLORS["primary"]
            if 7  <= h <= 10: return COLORS["gold"]
            return "#BDC3C7"
        heure["Couleur"] = heure["Heure_Int"].apply(heure_color)
        fig3 = px.bar(heure, x="Heure_Int", y="Nb",
                      title="Distribution par Heure de la Journée",
                      color="Couleur", color_discrete_map="identity",
                      template="simple_white")
        fig3.update_layout(height=280, showlegend=False,
                           xaxis_title="Heure", yaxis_title="Commandes",
                           margin=dict(t=40,b=10), title_font_color=COLORS["primary"])
        st.plotly_chart(fig3, use_container_width=True)

    with col_b:
        pmt = (df_all[df_all["Statut_Commande"]=="Livrée"]
               .groupby("Mode_Paiement")["Total_Commande"].sum()
               .reset_index().rename(columns={"Total_Commande":"CA"}))
        fig4 = px.bar(pmt.sort_values("CA"), x="CA", y="Mode_Paiement",
                      title="CA par Mode de Paiement",
                      orientation="h", color="Mode_Paiement",
                      color_discrete_sequence=PALETTE, template="simple_white")
        fig4.update_layout(height=280, showlegend=False,
                           xaxis_title="CA (FCFA)", yaxis_title="",
                           margin=dict(t=40,b=10), title_font_color=COLORS["primary"])
        st.plotly_chart(fig4, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — CA & TENDANCES
# ══════════════════════════════════════════════════════════════════════════════
def page_ca(data, date_range, sel_annees, sel_statuts):
    st.title("📈 Chiffre d'Affaires & Tendances")
    
    df = filter_df(data["commandes"], date_range, sel_annees, sel_statuts)
    livrees = df[df["Statut_Commande"]=="Livrée"]
    
    # KPIs ligne
    c1,c2,c3,c4,c5 = st.columns(5)
    kpi_card(c1, f"{livrees['Total_Commande'].sum()/1e6:.1f}M FCFA", "CA Total",      color=COLORS["primary"], icon="💰")
    kpi_card(c2, f"{livrees['Total_Commande'].mean():,.0f}",           "Panier Moyen",  color=COLORS["teal"],    icon="🛒")
    kpi_card(c3, f"{livrees['Total_Commande'].max():,.0f}",            "Commande Max",  color=COLORS["gold"],    icon="🏆")
    kpi_card(c4, f"{livrees['Total_Commande'].median():,.0f}",         "Médiane",       color=COLORS["purple"],  icon="📊")
    kpi_card(c5, f"{len(livrees):,}",                                  "Nb Livrées",    color=COLORS["success"], icon="✅")

    section("Évolution Mensuelle du CA", "📅")
    monthly = (livrees.groupby("Annee_Mois")["Total_Commande"]
               .agg(CA="sum", Nb_Cmd="count", Panier_Moy="mean")
               .reset_index())
    monthly["Croissance"] = monthly["CA"].pct_change() * 100
    
    tab1, tab2 = st.tabs(["📊 CA + Tendance", "📉 Croissance mensuelle"])
    with tab1:
        x = np.arange(len(monthly))
        z = np.polyfit(x, monthly["CA"].values, 1)
        p = np.poly1d(z)
        trend = p(x)
        
        fig = go.Figure()
        fig.add_trace(go.Bar(x=monthly["Annee_Mois"], y=monthly["CA"],
                             name="CA Réel", marker_color=COLORS["primary"],
                             opacity=0.75))
        fig.add_trace(go.Scatter(x=monthly["Annee_Mois"], y=trend,
                                 mode="lines", name="Tendance linéaire",
                                 line=dict(color=COLORS["secondary"], width=2.5, dash="dash")))
        fig.add_trace(go.Scatter(x=monthly["Annee_Mois"], y=monthly["Panier_Moy"],
                                 mode="lines+markers", name="Panier Moyen",
                                 line=dict(color=COLORS["gold"], width=1.5),
                                 yaxis="y2", opacity=0.8))
        fig.update_layout(
            height=420, template="simple_white",
            xaxis_tickangle=-45, xaxis_title="Mois",
            yaxis_title="CA (FCFA)", yaxis2=dict(title="Panier Moyen", overlaying="y", side="right"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            hovermode="x unified"
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        fig2 = px.bar(monthly.dropna(subset=["Croissance"]),
                      x="Annee_Mois", y="Croissance",
                      color=monthly.dropna(subset=["Croissance"])["Croissance"].apply(
                          lambda v: "Hausse" if v >= 0 else "Baisse"),
                      color_discrete_map={"Hausse": COLORS["success"], "Baisse": COLORS["secondary"]},
                      title="Croissance Mensuelle du CA (%)",
                      template="simple_white")
        fig2.add_hline(y=0, line_color="black", line_width=1)
        fig2.update_layout(height=380, xaxis_tickangle=-45, showlegend=True,
                           xaxis_title="Mois", yaxis_title="Variation (%)")
        st.plotly_chart(fig2, use_container_width=True)

    section("Prévisions sur 6 Mois (Régression Linéaire)", "🔮")
    x_arr = np.arange(len(monthly)).reshape(-1,1)
    y_arr = monthly["CA"].values
    model = LinearRegression().fit(x_arr, y_arr)
    n = len(monthly)
    prev_months = []
    last_period = pd.Period(monthly["Annee_Mois"].iloc[-1], "M")
    for i in range(1, 7):
        ca_pred = max(0, model.predict([[n+i-1]])[0])
        prev_months.append({
            "Mois": str(last_period + i),
            "CA_Prevu": round(ca_pred, 0),
            "Type": "Prévision",
        })
    df_prev = pd.DataFrame(prev_months)
    
    df_hist = monthly[["Annee_Mois","CA"]].rename(columns={"Annee_Mois":"Mois","CA":"CA_Prevu"})
    df_hist["Type"] = "Historique"
    df_combined = pd.concat([df_hist, df_prev], ignore_index=True)
    
    fig3 = px.line(df_combined, x="Mois", y="CA_Prevu", color="Type",
                   color_discrete_map={"Historique": COLORS["primary"], "Prévision": COLORS["secondary"]},
                   title="CA Historique + Prévisions 6 mois",
                   markers=True, template="simple_white")
    fig3.update_traces(selector=dict(name="Prévision"), line=dict(dash="dot", width=2.5))
    fig3.update_layout(height=380, xaxis_tickangle=-45,
                       yaxis_title="CA (FCFA)", hovermode="x unified")
    st.plotly_chart(fig3, use_container_width=True)
    
    col_t, _ = st.columns([2, 1])
    with col_t:
        st.dataframe(df_prev.style.format({"CA_Prevu": "{:,.0f} FCFA"}), use_container_width=True, hide_index=True)

    section("Distribution du Panier Client", "💳")
    col_a, col_b = st.columns(2)
    with col_a:
        fig_h = px.histogram(livrees, x="Total_Commande", nbins=50,
                             title="Distribution des Montants de Commande",
                             color_discrete_sequence=[COLORS["primary"]],
                             template="simple_white")
        fig_h.add_vline(x=livrees["Total_Commande"].mean(), line_dash="dash",
                        line_color=COLORS["secondary"],
                        annotation_text=f"Moy: {livrees['Total_Commande'].mean():,.0f}")
        fig_h.update_layout(height=320, xaxis_title="Montant (FCFA)", yaxis_title="Fréquence")
        st.plotly_chart(fig_h, use_container_width=True)
    with col_b:
        jours_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        jours_fr    = ["Lundi","Mardi","Mercredi","Jeudi","Vendredi","Samedi","Dimanche"]
        map_jour    = dict(zip(jours_order, jours_fr))
        livrees_cp  = livrees.copy()
        livrees_cp["Jour_FR"] = livrees_cp["Jour_Sem"].map(map_jour)
        day_ca = (livrees_cp.groupby("Jour_FR")["Total_Commande"].sum()
                  .reindex(jours_fr).reset_index(name="CA"))
        day_ca.columns = ["Jour","CA"]
        fig_d = px.bar(day_ca, x="Jour", y="CA",
                       title="CA par Jour de la Semaine",
                       color="Jour", color_discrete_sequence=PALETTE,
                       template="simple_white")
        fig_d.update_layout(height=320, showlegend=False,
                            xaxis_title="", yaxis_title="CA (FCFA)")
        st.plotly_chart(fig_d, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ANALYSE DES PLATS
# ══════════════════════════════════════════════════════════════════════════════
def page_plats(data, date_range, sel_annees, sel_statuts):
    st.title("🍽️ Analyse des Plats & Boissons")
    
    df_lc = data["lignes"]
    df_plats = data["plats"]
    
    top = (df_lc.groupby("Nom_Plat")
           .agg(Nb_Ventes=("Quantite","sum"), CA_Total=("Sous_Total","sum"))
           .reset_index().sort_values("Nb_Ventes", ascending=False))
    
    n_top = st.slider("Nombre de plats à afficher", 5, 25, 12)
    
    section("Top Plats par Ventes & CA", "🏆")
    col_l, col_r = st.columns(2)
    with col_l:
        fig = px.bar(top.head(n_top).sort_values("Nb_Ventes"),
                     x="Nb_Ventes", y="Nom_Plat", orientation="h",
                     title=f"Top {n_top} — Nombre de Ventes",
                     color="Nb_Ventes", color_continuous_scale="Blues",
                     template="simple_white")
        fig.update_layout(height=420, showlegend=False,
                          xaxis_title="Quantité vendue", yaxis_title="",
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with col_r:
        fig2 = px.bar(top.head(n_top).sort_values("CA_Total"),
                      x="CA_Total", y="Nom_Plat", orientation="h",
                      title=f"Top {n_top} — CA Total (FCFA)",
                      color="CA_Total", color_continuous_scale="Reds",
                      template="simple_white")
        fig2.update_layout(height=420, showlegend=False,
                           xaxis_title="CA (FCFA)", yaxis_title="",
                           coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    section("Carte de Chaleur — Ventes par Plat et Statut", "🔥")
    df_cmd = filter_df(data["commandes"], date_range, sel_annees, sel_statuts)
    merged = df_lc.merge(df_cmd[["ID_Commande","Statut_Commande"]], on="ID_Commande", how="left")
    heat = (merged.groupby(["Nom_Plat","Statut_Commande"])["Quantite"]
            .sum().reset_index())
    heat_pivot = heat.pivot(index="Nom_Plat", columns="Statut_Commande", values="Quantite").fillna(0)
    heat_pivot = heat_pivot.loc[top.head(15)["Nom_Plat"]]
    fig_h = px.imshow(heat_pivot, text_auto=True,
                      color_continuous_scale="Blues",
                      title="Quantités Vendues par Plat & Statut",
                      template="simple_white")
    fig_h.update_layout(height=400)
    st.plotly_chart(fig_h, use_container_width=True)

    section("Part de CA — Camembert", "🥧")
    col_pie, col_tbl = st.columns([2, 1])
    with col_pie:
        top5 = top.head(8).copy()
        top5.loc[len(top5)] = ["Autres", top.iloc[8:]["Nb_Ventes"].sum(), top.iloc[8:]["CA_Total"].sum()]
        fig_p = px.pie(top5, names="Nom_Plat", values="CA_Total",
                       title="Répartition du CA — Top Plats",
                       color_discrete_sequence=PALETTE,
                       hole=0.35, template="simple_white")
        fig_p.update_layout(height=380)
        st.plotly_chart(fig_p, use_container_width=True)
    with col_tbl:
        st.markdown("**Tableau des ventes**")
        st.dataframe(
            top.head(15).rename(columns={"Nom_Plat":"Plat","Nb_Ventes":"Ventes","CA_Total":"CA (FCFA)"})
            .style.format({"CA (FCFA)": "{:,.0f}", "Ventes": "{:,.0f}"})
            .background_gradient(subset=["Ventes"], cmap="Blues"),
            use_container_width=True, hide_index=True
        )

    section("Disponibilité & Catégories", "📋")
    col_a, col_b = st.columns(2)
    with col_a:
        cat = df_plats.groupby("Categorie")["ID_Plat"].count().reset_index(name="Nb")
        fig_c = px.pie(cat, names="Categorie", values="Nb",
                       title="Répartition par Catégorie",
                       color_discrete_sequence=PALETTE, template="simple_white")
        fig_c.update_layout(height=300)
        st.plotly_chart(fig_c, use_container_width=True)
    with col_b:
        prix = df_plats[["Nom_Plat","Prix_Plat","Categorie"]].sort_values("Prix_Plat", ascending=False)
        fig_px = px.bar(prix.head(15), x="Nom_Plat", y="Prix_Plat",
                        color="Categorie", title="Prix des Plats (FCFA)",
                        color_discrete_sequence=PALETTE, template="simple_white")
        fig_px.update_layout(height=300, xaxis_tickangle=-35,
                              xaxis_title="", yaxis_title="Prix (FCFA)", showlegend=True)
        st.plotly_chart(fig_px, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — SATISFACTION
# ══════════════════════════════════════════════════════════════════════════════
def page_satisfaction(data, date_range, sel_annees, sel_statuts):
    st.title("⭐ Satisfaction Clients")
    
    df_avis = data["avis"]
    
    c1,c2,c3,c4 = st.columns(4)
    kpi_card(c1, f"{df_avis['Note_Plat'].mean():.2f}/5",     "Note Plats",    color=COLORS["gold"],    icon="🍽️")
    kpi_card(c2, f"{df_avis['Note_Service'].mean():.2f}/5",  "Note Service",  color=COLORS["primary"], icon="🤝")
    kpi_card(c3, f"{df_avis['Note_Ambiance'].mean():.2f}/5", "Note Ambiance", color=COLORS["teal"],    icon="🏠")
    kpi_card(c4, f"{df_avis['Note_Globale'].mean():.2f}/5",  "Note Globale",  color=COLORS["success"], icon="⭐")

    section("Évolution Mensuelle de la Satisfaction", "📈")
    df_avis["Mois"] = df_avis["Date_Avis"].dt.to_period("M").astype(str)
    evol = df_avis.groupby("Mois")[["Note_Plat","Note_Service","Note_Ambiance","Note_Globale"]].mean().round(2).reset_index()
    
    fig = go.Figure()
    for col, color, label in [
        ("Note_Plat",     COLORS["secondary"], "Qualité Plats"),
        ("Note_Service",  COLORS["primary"],   "Service"),
        ("Note_Ambiance", COLORS["gold"],       "Ambiance"),
        ("Note_Globale",  COLORS["success"],    "Globale"),
    ]:
        fig.add_trace(go.Scatter(
            x=evol["Mois"], y=evol[col],
            name=label, mode="lines+markers",
            line=dict(color=color, width=2),
            marker=dict(size=5)
        ))
    fig.add_hline(y=4.0, line_dash="dot", line_color="gray",
                  annotation_text="Objectif 4★", annotation_position="right")
    fig.update_layout(height=380, template="simple_white",
                      xaxis_tickangle=-45, yaxis=dict(range=[1,5], title="Note /5"),
                      hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    section("Distribution des Notes", "📊")
    col_l, col_r = st.columns(2)
    with col_l:
        note_dist = df_avis["Note_Plat"].value_counts().sort_index().reset_index()
        note_dist.columns = ["Note","Nb"]
        note_dist["Etoiles"] = note_dist["Note"].apply(lambda n: "⭐"*int(n))
        fig2 = px.bar(note_dist, x="Etoiles", y="Nb",
                      title="Distribution des Notes (Plats)",
                      color="Note", color_continuous_scale="YlOrRd",
                      template="simple_white")
        fig2.update_layout(height=320, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)
    with col_r:
        via_tt = df_avis["Via_TalkTable"].value_counts()
        fig3 = px.pie(values=via_tt.values,
                      names=["Via TalkTable" if v else "Autre canal" for v in via_tt.index],
                      title="Canal de Dépôt des Avis",
                      color_discrete_sequence=[COLORS["primary"], COLORS["gold"]],
                      hole=0.4, template="simple_white")
        fig3.update_layout(height=320)
        st.plotly_chart(fig3, use_container_width=True)

    section("Commentaires Récents", "💬")
    col_p, col_n = st.columns(2)
    with col_p:
        st.markdown("**😊 Avis positifs (≥ 4★)**")
        pos = df_avis[(df_avis["Note_Globale"]>=4) & (df_avis["Commentaire"].notna()) & (df_avis["Commentaire"]!="")].tail(8)
        for _, r in pos.iterrows():
            st.markdown(f'<div class="ok-box">⭐ {r["Note_Globale"]:.1f} — {r["Commentaire"]}</div>',
                        unsafe_allow_html=True)
    with col_n:
        st.markdown("**😕 Avis négatifs (< 3★)**")
        neg = df_avis[(df_avis["Note_Globale"]<3) & (df_avis["Commentaire"].notna()) & (df_avis["Commentaire"]!="")].tail(8)
        for _, r in neg.iterrows():
            st.markdown(f'<div class="alerte-box">⭐ {r["Note_Globale"]:.1f} — {r["Commentaire"]}</div>',
                        unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — SEGMENTATION RFM
# ══════════════════════════════════════════════════════════════════════════════
def page_rfm(data, date_range, sel_annees, sel_statuts):
    st.title("👥 Segmentation Clients — Analyse RFM")
    
    df_cmd = data["commandes"]
    df_cmd = df_cmd[df_cmd["Statut_Commande"]=="Livrée"]
    
    ref_date = df_cmd["Date_Commande"].max()
    rfm = (df_cmd.groupby("ID_Client")
           .agg(Recence=("Date_Commande", lambda x: (ref_date-x.max()).days),
                Frequence=("ID_Commande","count"),
                Monetaire=("Total_Commande","sum"))
           .reset_index())
    rfm["R_Score"] = pd.qcut(rfm["Recence"],   q=3, labels=[3,2,1]).astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequence"], q=3, labels=[1,2,3], duplicates="drop").astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Monetaire"], q=3, labels=[1,2,3]).astype(int)
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    rfm["Segment"] = pd.cut(rfm["RFM_Score"], bins=[2,4,6,9],
                             labels=["Client Passif","Client Régulier","Client VIP"])
    
    seg_counts = rfm["Segment"].value_counts().reset_index()
    seg_counts.columns = ["Segment","Nb"]
    
    c1,c2,c3 = st.columns(3)
    for (seg, color) in [("Client VIP", COLORS["gold"]),
                          ("Client Régulier", COLORS["primary"]),
                          ("Client Passif", "#95A5A6")]:
        cnt = (rfm["Segment"]==seg).sum()
        pct = cnt/len(rfm)*100
        col_map = {COLORS["gold"]: c1, COLORS["primary"]: c2, "#95A5A6": c3}
        kpi_card(col_map[color], f"{cnt:,} ({pct:.1f}%)", seg, color=color, icon="👤")

    section("Segmentation & Distribution", "🎯")
    col_l, col_r = st.columns(2)
    with col_l:
        fig = px.pie(seg_counts, names="Segment", values="Nb",
                     title="Répartition des Segments",
                     color="Segment",
                     color_discrete_map={"Client VIP":COLORS["gold"],
                                          "Client Régulier":COLORS["primary"],
                                          "Client Passif":"#95A5A6"},
                     hole=0.4, template="simple_white")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)
    with col_r:
        fig2 = px.scatter(rfm.sample(min(500, len(rfm))),
                          x="Frequence", y="Monetaire",
                          color="Segment", size="RFM_Score",
                          title="Scatter RFM — Fréquence vs Dépense",
                          color_discrete_map={"Client VIP":COLORS["gold"],
                                               "Client Régulier":COLORS["primary"],
                                               "Client Passif":"#95A5A6"},
                          template="simple_white")
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)

    section("Distribution Récence, Fréquence & Monétaire", "📊")
    c1,c2,c3 = st.columns(3)
    with c1:
        fig = px.histogram(rfm, x="Recence", nbins=30,
                           title="Récence (jours depuis dernière commande)",
                           color_discrete_sequence=[COLORS["primary"]], template="simple_white")
        fig.update_layout(height=280, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.histogram(rfm, x="Frequence", nbins=30,
                           title="Fréquence (nb de commandes)",
                           color_discrete_sequence=[COLORS["teal"]], template="simple_white")
        fig.update_layout(height=280, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with c3:
        fig = px.histogram(rfm, x="Monetaire", nbins=30,
                           title="Monétaire (dépense totale FCFA)",
                           color_discrete_sequence=[COLORS["gold"]], template="simple_white")
        fig.update_layout(height=280, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    section("Top 20 Clients VIP", "💎")
    vip = rfm[rfm["Segment"]=="Client VIP"].sort_values("Monetaire", ascending=False).head(20)
    st.dataframe(
        vip[["ID_Client","Recence","Frequence","Monetaire","RFM_Score","Segment"]]
        .rename(columns={"Recence":"Récence (j)","Frequence":"Fréquence","Monetaire":"Dépense (FCFA)"})
        .style.format({"Dépense (FCFA)": "{:,.0f}"})
        .background_gradient(subset=["Dépense (FCFA)"], cmap="YlOrRd"),
        use_container_width=True, hide_index=True
    )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — RÉSERVATIONS
# ══════════════════════════════════════════════════════════════════════════════
def page_reservations(data, date_range, sel_annees, sel_statuts):
    st.title("📅 Analyse des Réservations")
    
    df_res = data["reservations"]
    
    c1,c2,c3,c4 = st.columns(4)
    kpi_card(c1, f"{len(df_res):,}",                                              "Total Réservations",  color=COLORS["primary"], icon="📅")
    kpi_card(c2, f"{(df_res['Statut']=='Honorée').sum():,}",                      "Honorées",            color=COLORS["success"], icon="✅")
    kpi_card(c3, f"{round((df_res['Statut']=='Honorée').mean()*100,1)}%",         "Taux Show-Up",        color=COLORS["gold"],    icon="🏁")
    kpi_card(c4, f"{round((df_res['Statut']=='Annulée').mean()*100,1)}%",         "Taux Annulation",     color=COLORS["secondary"],icon="❌")

    section("Réservations par Source & Statut", "📊")
    col_l, col_r = st.columns(2)
    with col_l:
        src = df_res.groupby("Source")["ID_Reservation"].count().reset_index(name="Nb")
        fig = px.bar(src.sort_values("Nb"), x="Nb", y="Source",
                     orientation="h", title="Réservations par Source",
                     color="Source", color_discrete_sequence=PALETTE,
                     template="simple_white")
        fig.update_layout(height=300, showlegend=False, xaxis_title="Nb Réservations", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
    with col_r:
        stat = df_res.groupby("Statut")["ID_Reservation"].count().reset_index(name="Nb")
        fig2 = px.pie(stat, names="Statut", values="Nb",
                      title="Répartition par Statut",
                      color_discrete_sequence=PALETTE, hole=0.4,
                      template="simple_white")
        fig2.update_layout(height=300)
        st.plotly_chart(fig2, use_container_width=True)

    section("Réservations par Nb de Personnes & Tendance Mensuelle", "👥")
    col_a, col_b = st.columns(2)
    with col_a:
        nb_pers = df_res.groupby("Nb_Personnes")["ID_Reservation"].count().reset_index(name="Nb")
        fig3 = px.bar(nb_pers, x="Nb_Personnes", y="Nb",
                      title="Distribution par Nb de Personnes",
                      color="Nb_Personnes", color_continuous_scale="Blues",
                      template="simple_white")
        fig3.update_layout(height=300, coloraxis_showscale=False,
                           xaxis_title="Nb Personnes", yaxis_title="Nb Réservations")
        st.plotly_chart(fig3, use_container_width=True)
    with col_b:
        df_res["Mois"] = df_res["Date_Reservation"].dt.to_period("M").astype(str)
        trend_res = df_res.groupby("Mois")["ID_Reservation"].count().reset_index(name="Nb")
        fig4 = px.line(trend_res, x="Mois", y="Nb",
                       title="Tendance des Réservations Mensuelle",
                       markers=True, template="simple_white",
                       color_discrete_sequence=[COLORS["teal"]])
        fig4.update_layout(height=300, xaxis_tickangle=-45,
                           xaxis_title="Mois", yaxis_title="Nb Réservations")
        st.plotly_chart(fig4, use_container_width=True)

    section("Tableau des Réservations Récentes", "📋")
    cols_show = ["ID_Reservation","Date_Reservation","Heure_Reservation",
                 "Nb_Personnes","ID_Table","Statut","Source","Notes_Speciales"]
    st.dataframe(df_res[cols_show].tail(100).style.applymap(
        lambda v: "background-color:#EAFAF1" if v=="Honorée"
                  else ("background-color:#FDEDEC" if v=="Annulée" else ""),
        subset=["Statut"]
    ), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 7 — STOCK & ALERTES
# ══════════════════════════════════════════════════════════════════════════════
def page_stock(data, date_range, sel_annees, sel_statuts):
    st.title("📦 Gestion du Stock & Alertes")
    
    df_ing = data["ingredients"]
    df_mv  = data["stock_mouv"]
    
    alertes = df_ing[df_ing["Alerte"]]
    ok_items = df_ing[~df_ing["Alerte"]]
    
    c1,c2,c3,c4 = st.columns(4)
    kpi_card(c1, f"{len(df_ing)}",                                "Total Ingrédients", color=COLORS["primary"], icon="🧾")
    kpi_card(c2, f"{len(alertes)}",                               "⚠ En Alerte",       color=COLORS["secondary"], icon="⚠️")
    kpi_card(c3, f"{len(ok_items)}",                              "✅ Stock OK",        color=COLORS["success"], icon="✅")
    kpi_card(c4, f"{df_ing['Valeur_Stock'].sum()/1000:.0f}k FCFA","Valeur Totale",     color=COLORS["gold"], icon="💰")

    if len(alertes) > 0:
        section("⚠ Ingrédients en Alerte de Stock", "🚨")
        alertes_disp = alertes.copy()
        alertes_disp["Déficit"] = (alertes_disp["Seuil_Alerte_Stock"] - alertes_disp["Quantite_Actuelle"]).round(2)
        fig_a = px.bar(alertes_disp.sort_values("Déficit", ascending=False),
                       x="Déficit", y="Nom_Ingredient",
                       orientation="h", title="Déficit par Ingrédient (quantité manquante)",
                       color="Déficit", color_continuous_scale="Reds",
                       template="simple_white")
        fig_a.update_layout(height=max(200, len(alertes)*30), coloraxis_showscale=False)
        st.plotly_chart(fig_a, use_container_width=True)
    else:
        st.markdown('<div class="ok-box">✅ Tous les stocks sont au-dessus du seuil d\'alerte.</div>', unsafe_allow_html=True)

    section("Inventaire Complet", "📋")
    col_l, col_r = st.columns([2,1])
    with col_l:
        fig_v = px.bar(df_ing.sort_values("Valeur_Stock", ascending=False),
                       x="Valeur_Stock", y="Nom_Ingredient",
                       orientation="h", title="Valeur du Stock par Ingrédient (FCFA)",
                       color="Alerte",
                       color_discrete_map={True: COLORS["secondary"], False: COLORS["success"]},
                       template="simple_white")
        fig_v.update_layout(height=500, xaxis_title="Valeur (FCFA)", yaxis_title="",
                             legend_title="Alerte")
        st.plotly_chart(fig_v, use_container_width=True)
    with col_r:
        st.dataframe(
            df_ing[["Nom_Ingredient","Quantite_Actuelle","Seuil_Alerte_Stock","Unite_Mesure","Alerte"]]
            .style.applymap(lambda v: "background-color:#FDEDEC" if v==True else "background-color:#EAFAF1",
                            subset=["Alerte"])
            .format({"Quantite_Actuelle": "{:.2f}", "Seuil_Alerte_Stock": "{:.2f}"}),
            use_container_width=True, hide_index=True
        )

    section("Mouvements de Stock", "🔄")
    df_mv["Date_Mouvement"] = pd.to_datetime(df_mv["Date_Mouvement"])
    df_mv["Mois"] = df_mv["Date_Mouvement"].dt.to_period("M").astype(str)
    mouv_mois = (df_mv.groupby(["Mois","Type_Mouvement"])["Quantite"]
                 .sum().reset_index())
    fig_m = px.bar(mouv_mois, x="Mois", y="Quantite",
                   color="Type_Mouvement",
                   color_discrete_map={"Entrée": COLORS["success"],
                                        "Sortie": COLORS["secondary"],
                                        "Perte": COLORS["orange"],
                                        "Inventaire": COLORS["teal"]},
                   title="Mouvements de Stock par Mois",
                   barmode="group", template="simple_white")
    fig_m.update_layout(height=350, xaxis_tickangle=-45,
                        xaxis_title="Mois", yaxis_title="Quantité")
    st.plotly_chart(fig_m, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 8 — MODÈLES ML
# ══════════════════════════════════════════════════════════════════════════════
def page_ml(data, date_range, sel_annees, sel_statuts):
    st.title("🤖 Modèles ML — Prédiction & Classification")
    
    model_choice = st.selectbox("Choisissez un modèle à appliquer :", [
        "📈 Prédiction du CA (Régression)",
        "🔮 Prédiction du Panier Moyen (Random Forest)",
        "🏷️ Classification Statut Commande (Random Forest)",
        "👥 Clustering Clients (K-Means)",
        "⭐ Prédiction Note de Satisfaction",
    ])

    # ── MODÈLE 1 : Régression CA ─────────────────────────────────────────────
    if model_choice == "📈 Prédiction du CA (Régression)":
        st.markdown("### 📈 Prédiction du CA Mensuel — Régression Linéaire & Polynomial")
        
        df = data["commandes"][data["commandes"]["Statut_Commande"]=="Livrée"]
        monthly = (df.groupby("Annee_Mois")["Total_Commande"].sum()
                   .reset_index().rename(columns={"Total_Commande":"CA"}))
        
        col_cfg, col_res = st.columns([1,2])
        with col_cfg:
            algo    = st.selectbox("Algorithme", ["Régression Linéaire","Régression Polynomiale (deg 2)","Gradient Boosting"])
            n_mois  = st.slider("Mois à prédire", 1, 12, 6)
            st.markdown("---")
            train_pct = st.slider("% données d'entraînement", 50, 90, 80)

        x = np.arange(len(monthly)).reshape(-1,1)
        y = monthly["CA"].values
        split = int(len(monthly)*train_pct/100)
        x_tr, x_te, y_tr, y_te = x[:split], x[split:], y[:split], y[split:]

        if algo == "Régression Linéaire":
            mdl = LinearRegression().fit(x_tr, y_tr)
            label = "Linéaire"
        elif algo == "Régression Polynomiale (deg 2)":
            from sklearn.preprocessing import PolynomialFeatures
            poly  = PolynomialFeatures(degree=2)
            x_p   = poly.fit_transform(x)
            x_tr2 = poly.fit_transform(x_tr)
            x_te2 = poly.transform(x_te)
            mdl   = LinearRegression().fit(x_tr2, y_tr)
            x_te  = x_te2
            label = "Polynomiale deg2"
        else:
            mdl = GradientBoostingRegressor(n_estimators=100, random_state=42).fit(x_tr, y_tr)
            label = "Gradient Boosting"

        y_pred_te = mdl.predict(x_te)
        mae  = mean_absolute_error(y_te, y_pred_te)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred_te))
        r2   = r2_score(y_te, y_pred_te)

        with col_cfg:
            st.metric("MAE",  f"{mae:,.0f} FCFA")
            st.metric("RMSE", f"{rmse:,.0f} FCFA")
            st.metric("R²",   f"{r2:.4f}")

        # Prévisions
        n = len(monthly)
        periods_fut = np.arange(n, n+n_mois).reshape(-1,1)
        if algo == "Régression Polynomiale (deg 2)":
            periods_fut_t = poly.transform(periods_fut)
            ca_prev = mdl.predict(periods_fut_t)
        else:
            ca_prev = mdl.predict(periods_fut)

        last_p = pd.Period(monthly["Annee_Mois"].iloc[-1], "M")
        prev_df = pd.DataFrame({
            "Mois": [str(last_p+i) for i in range(1, n_mois+1)],
            "CA_Prevu": np.maximum(ca_prev, 0).round(0),
            "Type": "Prévision"
        })
        
        with col_res:
            hist_df = monthly.rename(columns={"Annee_Mois":"Mois","CA":"CA_Prevu"})
            hist_df["Type"] = "Historique"
            combined = pd.concat([hist_df, prev_df], ignore_index=True)
            fig = px.line(combined, x="Mois", y="CA_Prevu", color="Type",
                          color_discrete_map={"Historique": COLORS["primary"],
                                              "Prévision": COLORS["secondary"]},
                          markers=True, title=f"Prévision CA — {label}",
                          template="simple_white")
            fig.update_traces(selector=dict(name="Prévision"), line=dict(dash="dot"))
            fig.update_layout(height=380, xaxis_tickangle=-45, hovermode="x unified")
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("**Tableau des prévisions :**")
        st.dataframe(
            prev_df[["Mois","CA_Prevu"]].style.format({"CA_Prevu":"{:,.0f} FCFA"}),
            use_container_width=True, hide_index=True
        )

    # ── MODÈLE 2 : Random Forest Panier ──────────────────────────────────────
    elif model_choice == "🔮 Prédiction du Panier Moyen (Random Forest)":
        st.markdown("### 🔮 Prédiction du Montant de Commande — Random Forest Regressor")
        
        df = data["commandes"].copy()
        JOURS = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4,"Saturday":5,"Sunday":6}
        df["Jour_Num"]  = df["Jour_Sem"].map(JOURS).fillna(0).astype(int)
        df["Weekend_N"] = df["Weekend"].astype(int)
        df["Type_Num"]  = LabelEncoder().fit_transform(df["Type_Commande"].fillna("Mixte"))
        
        features = ["Heure_Int","Jour_Num","Weekend_N","Mois","Type_Num","Nb_Plats_Commandes"]
        target   = "Total_Commande"
        df_ml = df[features + [target]].dropna()
        
        X = df_ml[features]
        y = df_ml[target]
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        
        col_cfg, col_res = st.columns([1, 2])
        with col_cfg:
            n_est = st.slider("Nombre d'arbres", 10, 200, 100, step=10)
            max_d = st.slider("Profondeur max", 2, 20, 8)
        
        with st.spinner("Entraînement du modèle..."):
            rf = RandomForestRegressor(n_estimators=n_est, max_depth=max_d,
                                       random_state=42, n_jobs=-1)
            rf.fit(X_tr, y_tr)
            y_pred = rf.predict(X_te)
        
        mae  = mean_absolute_error(y_te, y_pred)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        r2   = r2_score(y_te, y_pred)

        with col_cfg:
            st.markdown("**Métriques du modèle :**")
            st.metric("MAE",  f"{mae:,.0f} FCFA")
            st.metric("RMSE", f"{rmse:,.0f} FCFA")
            st.metric("R²",   f"{r2:.4f}")

        with col_res:
            # Résidus
            sample = min(500, len(y_te))
            idx = np.random.choice(len(y_te), sample, replace=False)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=y_te.values[idx], y=y_pred[idx],
                                     mode="markers", marker=dict(color=COLORS["primary"],
                                     opacity=0.5, size=4), name="Prédictions"))
            fig.add_trace(go.Scatter(x=[y_te.min(), y_te.max()],
                                     y=[y_te.min(), y_te.max()],
                                     mode="lines", line=dict(color=COLORS["secondary"],
                                     dash="dash"), name="Parfait"))
            fig.update_layout(title="Valeurs Réelles vs Prédites",
                               xaxis_title="Réel (FCFA)", yaxis_title="Prédit (FCFA)",
                               height=340, template="simple_white")
            st.plotly_chart(fig, use_container_width=True)

        # Importance des variables
        imp = pd.DataFrame({"Feature": features, "Importance": rf.feature_importances_})
        fig2 = px.bar(imp.sort_values("Importance"), x="Importance", y="Feature",
                      orientation="h", title="Importance des Variables",
                      color="Importance", color_continuous_scale="Blues",
                      template="simple_white")
        fig2.update_layout(height=300, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

        # Prédiction interactive
        st.markdown("### 🎮 Simulateur de Commande")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        h_sim  = c1.number_input("Heure", 0, 23, 12)
        j_sim  = c2.selectbox("Jour", list(JOURS.keys()), index=4)
        m_sim  = c3.number_input("Mois", 1, 12, 6)
        t_sim  = c4.selectbox("Type", df["Type_Commande"].dropna().unique())
        n_sim  = c5.number_input("Nb Plats", 1, 5, 2)
        we_sim = c6.checkbox("Week-end")
        
        le_type = LabelEncoder().fit(df["Type_Commande"].fillna("Mixte"))
        x_sim = np.array([[h_sim, JOURS[j_sim], int(we_sim),
                            m_sim, le_type.transform([t_sim])[0], n_sim]])
        pred_sim = rf.predict(x_sim)[0]
        
        st.markdown(f"""
        <div class="ok-box" style="font-size:16px;font-weight:700">
        🔮 Montant Prédit : <strong style="color:{COLORS['primary']};font-size:22px">{pred_sim:,.0f} FCFA</strong>
        </div>
        """, unsafe_allow_html=True)

    # ── MODÈLE 3 : Classification Statut ─────────────────────────────────────
    elif model_choice == "🏷️ Classification Statut Commande (Random Forest)":
        st.markdown("### 🏷️ Classification du Statut de Commande — Random Forest Classifier")
        
        df = data["commandes"].copy()
        JOURS = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4,"Saturday":5,"Sunday":6}
        df["Jour_Num"]  = df["Jour_Sem"].map(JOURS).fillna(0).astype(int)
        df["Weekend_N"] = df["Weekend"].astype(int)
        df["Type_Num"]  = LabelEncoder().fit_transform(df["Type_Commande"].fillna("Mixte"))
        
        # Réduire à 2 classes pour clarté
        df["Statut_Bin"] = df["Statut_Commande"].apply(lambda s: "Livrée" if s=="Livrée" else "Non Livrée")
        
        features = ["Heure_Int","Jour_Num","Weekend_N","Mois","Type_Num","Nb_Plats_Commandes","Total_Commande"]
        df_ml = df[features+["Statut_Bin"]].dropna()
        
        X = df_ml[features]
        y = LabelEncoder().fit_transform(df_ml["Statut_Bin"])
        le_stat = LabelEncoder().fit(df_ml["Statut_Bin"])
        
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
        
        col_cfg, col_res = st.columns([1,2])
        with col_cfg:
            n_est = st.slider("Nombre d'arbres", 10, 200, 100, step=10)
        
        with st.spinner("Entraînement..."):
            clf = RandomForestClassifier(n_estimators=n_est, random_state=42, n_jobs=-1)
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_te)
        
        acc = accuracy_score(y_te, y_pred)
        with col_cfg:
            st.metric("Accuracy", f"{acc*100:.1f}%")
            st.markdown("**Rapport de classification :**")
            rpt = classification_report(y_te, y_pred, target_names=le_stat.classes_, output_dict=True)
            df_rpt = pd.DataFrame(rpt).T.round(3)
            st.dataframe(df_rpt, use_container_width=True)
        
        with col_res:
            cm = confusion_matrix(y_te, y_pred)
            fig = px.imshow(cm, text_auto=True,
                            x=list(le_stat.classes_), y=list(le_stat.classes_),
                            color_continuous_scale="Blues",
                            title="Matrice de Confusion",
                            labels=dict(x="Prédit", y="Réel"))
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)
        
        imp = pd.DataFrame({"Feature": features, "Importance": clf.feature_importances_})
        fig2 = px.bar(imp.sort_values("Importance"), x="Importance", y="Feature",
                      orientation="h", title="Importance des Variables",
                      color="Importance", color_continuous_scale="Reds",
                      template="simple_white")
        fig2.update_layout(height=280, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)

    # ── MODÈLE 4 : K-Means Clustering ────────────────────────────────────────
    elif model_choice == "👥 Clustering Clients (K-Means)":
        st.markdown("### 👥 Clustering Clients — K-Means")
        
        df_cmd = data["commandes"][data["commandes"]["Statut_Commande"]=="Livrée"]
        ref_date = df_cmd["Date_Commande"].max()
        rfm = (df_cmd.groupby("ID_Client")
               .agg(Recence=("Date_Commande", lambda x:(ref_date-x.max()).days),
                    Frequence=("ID_Commande","count"),
                    Monetaire=("Total_Commande","sum"))
               .reset_index())
        
        scaler = StandardScaler()
        X = scaler.fit_transform(rfm[["Recence","Frequence","Monetaire"]])
        
        col_cfg, col_res = st.columns([1,2])
        with col_cfg:
            k = st.slider("Nombre de clusters (K)", 2, 8, 4)
        
        # Inertie (coude)
        inertias = []
        for ki in range(2,9):
            km = KMeans(n_clusters=ki, random_state=42, n_init=10)
            km.fit(X)
            inertias.append(ki)
        
        km_best = KMeans(n_clusters=k, random_state=42, n_init=10)
        rfm["Cluster"] = km_best.fit_predict(X).astype(str)
        
        with col_res:
            fig = px.scatter_3d(rfm.sample(min(500,len(rfm))),
                                x="Recence", y="Frequence", z="Monetaire",
                                color="Cluster",
                                title=f"Clustering K-Means (K={k}) — Espace RFM 3D",
                                color_discrete_sequence=PALETTE,
                                template="simple_white", opacity=0.7)
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)
        
        # Profil des clusters
        section("Profil des Clusters", "📊")
        profile = rfm.groupby("Cluster")[["Recence","Frequence","Monetaire"]].mean().round(1)
        profile["Taille"] = rfm.groupby("Cluster")["ID_Client"].count()
        st.dataframe(profile.style.background_gradient(cmap="Blues"), use_container_width=True)
        
        fig2 = px.bar(profile.reset_index(), x="Cluster",
                      y=["Recence","Frequence"],
                      title="Comparaison des Clusters (Récence & Fréquence)",
                      barmode="group", color_discrete_sequence=PALETTE,
                      template="simple_white")
        fig2.update_layout(height=320)
        st.plotly_chart(fig2, use_container_width=True)

    # ── MODÈLE 5 : Prédiction Satisfaction ───────────────────────────────────
    elif model_choice == "⭐ Prédiction Note de Satisfaction":
        st.markdown("### ⭐ Prédiction de la Note de Satisfaction — Régression")
        
        df_avis = data["avis"].copy()
        df_cmd  = data["commandes"].copy()
        df_cmd["Heure_Int"] = pd.to_datetime(df_cmd["Heure_Commande"], format="%H:%M:%S", errors="coerce").dt.hour
        
        merged = df_avis.merge(df_cmd[["ID_Commande","Heure_Int","Total_Commande","Temps_Attente_Min","Nb_Plats_Commandes"]],
                                on="ID_Commande", how="left")
        merged = merged.dropna(subset=["Heure_Int","Total_Commande","Temps_Attente_Min","Nb_Plats_Commandes"])
        
        features = ["Heure_Int","Total_Commande","Temps_Attente_Min","Nb_Plats_Commandes"]
        target   = "Note_Globale"
        X = merged[features]
        y = merged[target]
        
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
        
        col_cfg, col_res = st.columns([1,2])
        with col_cfg:
            n_est = st.slider("Arbres Random Forest", 50, 300, 100, step=50)
        
        with st.spinner("Entraînement..."):
            rf = RandomForestRegressor(n_estimators=n_est, random_state=42)
            rf.fit(X_tr, y_tr)
            y_pred = rf.predict(X_te)
        
        mae = mean_absolute_error(y_te, y_pred)
        r2  = r2_score(y_te, y_pred)
        with col_cfg:
            st.metric("MAE",  f"{mae:.3f} pts")
            st.metric("R²",   f"{r2:.4f}")
        
        with col_res:
            idx = np.random.choice(len(y_te), min(400, len(y_te)), replace=False)
            fig = px.scatter(x=y_te.values[idx], y=y_pred[idx],
                             labels={"x":"Note Réelle","y":"Note Prédite"},
                             title="Notes Réelles vs Prédites",
                             color=y_pred[idx], color_continuous_scale="RdYlGn",
                             template="simple_white", opacity=0.6)
            fig.add_shape(type="line", x0=1, y0=1, x1=5, y1=5,
                          line=dict(color="black", dash="dash"))
            fig.update_layout(height=380, coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        
        # Simulateur
        st.markdown("### 🎮 Simulateur de Satisfaction")
        c1,c2,c3,c4 = st.columns(4)
        h_s  = c1.number_input("Heure de commande", 0, 23, 19)
        tot_s= c2.number_input("Montant commande (FCFA)", 500, 20000, 3500, step=500)
        att_s= c3.number_input("Temps attente (min)", 1, 60, 20)
        np_s = c4.number_input("Nb de plats", 1, 5, 2)
        
        x_sim   = np.array([[h_s, tot_s, att_s, np_s]])
        note_pr = rf.predict(x_sim)[0]
        stars   = "⭐" * int(round(note_pr))
        
        col_sim, _ = st.columns([1,2])
        col_sim.markdown(f"""
        <div class="ok-box" style="font-size:18px">
        {stars}<br>
        <strong>Note prédite : {note_pr:.2f}/5</strong>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 9 — DONNÉES BRUTES
# ══════════════════════════════════════════════════════════════════════════════
def page_data_brutes(data, date_range, sel_annees, sel_statuts):
    st.title("📋 Données Brutes — Explorer & Télécharger")
    
    datasets = {
        "Commandes":              data["commandes"],
        "Lignes de Commande":     data["lignes"],
        "Plats":                  data["plats"],
        "Boissons":               data["boissons"],
        "Clients":                data["clients"],
        "Avis Clients":           data["avis"],
        "Réservations":           data["reservations"],
        "Ingrédients & Stock":    data["ingredients"],
        "Mouvements de Stock":    data["stock_mouv"],
        "Personnel":              data["personnel"],
        "Sessions TalkTable":     data["sessions"],
    }
    
    selected = st.selectbox("Choisissez un jeu de données", list(datasets.keys()))
    df_sel = datasets[selected]
    
    c1,c2,c3 = st.columns(3)
    c1.metric("Lignes", f"{len(df_sel):,}")
    c2.metric("Colonnes", f"{len(df_sel.columns)}")
    c3.metric("Taille mémoire", f"{df_sel.memory_usage(deep=True).sum()/1024:.1f} Ko")
    
    # Filtres texte
    search = st.text_input("🔍 Recherche dans le tableau", "")
    
    df_show = df_sel
    if search:
        mask = df_sel.apply(lambda col: col.astype(str).str.contains(search, case=False, na=False))
        df_show = df_sel[mask.any(axis=1)]
    
    n_rows = st.slider("Lignes à afficher", 10, 500, 50, step=10)
    st.dataframe(df_show.head(n_rows), use_container_width=True, hide_index=True)
    
    # Stats descriptives
    with st.expander("📊 Statistiques Descriptives"):
        st.dataframe(df_sel.describe().T.style.background_gradient(cmap="Blues", axis=0),
                     use_container_width=True)
    
    # Export CSV
    st.markdown("### 💾 Téléchargement")
    csv = df_show.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label=f"⬇️ Télécharger '{selected}' en CSV ({len(df_show):,} lignes)",
        data=csv,
        file_name=f"smartresto_{selected.lower().replace(' ','_')}.csv",
        mime="text/csv",
    )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    page, date_range, sel_annees, sel_statuts, data = sidebar()
    
    if   page == "🏠 Dashboard KPIs":           page_dashboard(data, date_range, sel_annees, sel_statuts)
    elif page == "📈 CA & Tendances":            page_ca(data, date_range, sel_annees, sel_statuts)
    elif page == "🍽️ Analyse des Plats":         page_plats(data, date_range, sel_annees, sel_statuts)
    elif page == "⭐ Satisfaction Clients":      page_satisfaction(data, date_range, sel_annees, sel_statuts)
    elif page == "👥 Segmentation RFM":          page_rfm(data, date_range, sel_annees, sel_statuts)
    elif page == "📅 Réservations":              page_reservations(data, date_range, sel_annees, sel_statuts)
    elif page == "📦 Stock & Alertes":           page_stock(data, date_range, sel_annees, sel_statuts)
    elif page == "🤖 Modèles ML":                page_ml(data, date_range, sel_annees, sel_statuts)
    elif page == "📋 Données Brutes":            page_data_brutes(data, date_range, sel_annees, sel_statuts)
    
    st.markdown(
        '<div class="footer">🍽️ SmartResto & TalkTable Analytics Dashboard — '
        'Gogaing Foguen Baudouin Legrand — Orange Digital Center, Cohorte MAKERS — 🇨🇲 Douala, Cameroun</div>',
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
