"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        SmartResto & TalkTable — Application d'Analyse Intelligente          ║
║        Contexte : Restaurant camerounais connecté                            ║
║        Auteur   : Gogaing Foguen Baudouin Legrand                            ║
║        Projet   : Orange Digital Center — Cohorte MAKERS                    ║
╚══════════════════════════════════════════════════════════════════════════════╝

Modules :
  1. Chargement & nettoyage des données (ETL)
  2. Analyse exploratoire (EDA)
  3. Reporting automatisé (Excel multi-onglets)
  4. Visualisations (graphiques PDF/PNG)
  5. Tableau de bord console (KPIs temps réel)
  6. Prédiction & ML (plats populaires, prévision CA)
  7. Export rapport complet
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from openpyxl import Workbook
from openpyxl.styles import (PatternFill, Font, Alignment, Border, Side,
                              GradientFill)
from openpyxl.chart import BarChart, LineChart, PieChart, Reference
from openpyxl.chart.series import DataPoint
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows
import os
import warnings
import json
from datetime import datetime

warnings.filterwarnings("ignore")

# ── CONFIGURATION ──────────────────────────────────────────────────────────────
DATA_DIR   = "/home/claude/smartresto_data"
OUTPUT_DIR = "/home/claude/smartresto_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

# Palette couleurs SmartResto
COLORS = {
    "primary":   "#1A3A5C",   # Bleu marine
    "secondary": "#E74C3C",   # Rouge accent
    "gold":      "#F0A500",   # Or
    "success":   "#27AE60",   # Vert
    "warning":   "#F39C12",   # Orange
    "light":     "#ECF0F1",   # Gris clair
    "dark":      "#2C3E50",   # Gris foncé
}
PALETTE = [COLORS["primary"], COLORS["secondary"], COLORS["gold"],
           COLORS["success"], COLORS["warning"], "#9B59B6", "#1ABC9C", "#3498DB"]

plt.rcParams.update({
    "font.family":   "DejaVu Sans",
    "font.size":     10,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":    150,
})


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 1 — CHARGEMENT & NETTOYAGE DES DONNÉES (ETL)
# ══════════════════════════════════════════════════════════════════════════════
class SmartRestoETL:
    """Pipeline ETL : Extract → Transform → Load"""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.data = {}

    def extract(self):
        """Chargement de tous les fichiers CSV"""
        print("\n📥 [ETL] Chargement des données...")
        files = {
            "plats":               "01_plats.csv",
            "boissons":            "02_boissons.csv",
            "menus":               "03_menus.csv",
            "ingredients":         "04_ingredients.csv",
            "fournisseurs":        "05_fournisseurs.csv",
            "tables":              "06_tables.csv",
            "chaises":             "07_chaises.csv",
            "personnel":           "08_personnel.csv",
            "clients":             "09_clients_locaux.csv",
            "clients_reserv":      "10_clients_reservation.csv",
            "commandes":           "11_commandes.csv",
            "lignes_commande":     "12_lignes_commande.csv",
            "avis":                "13_avis_clients.csv",
            "reservations":        "14_reservations.csv",
            "stock_mouvements":    "15_stock_mouvements.csv",
            "cmd_fournisseur":     "16_commandes_fournisseur.csv",
            "sessions":            "17_sessions_talktable.csv",
        }
        for key, fname in files.items():
            path = os.path.join(self.data_dir, fname)
            if os.path.exists(path):
                self.data[key] = pd.read_csv(path, encoding="utf-8-sig")
                size = os.path.getsize(path)
                print(f"  ✓ {fname:45s} {len(self.data[key]):>7,} lignes  {size/1024:>8.1f} Ko")
        total = sum(os.path.getsize(os.path.join(self.data_dir, f))
                    for f in os.listdir(self.data_dir) if f.endswith(".csv"))
        print(f"\n  📦 Dataset total : {total/1024/1024:.2f} Mo")
        return self

    def transform(self):
        """Nettoyage, typage et enrichissement"""
        print("\n🔄 [ETL] Transformation des données...")
        df = self.data["commandes"].copy()

        # Types dates
        df["Date_Commande"] = pd.to_datetime(df["Date_Commande"])
        df["Heure_dt"]      = pd.to_datetime(df["Heure_Commande"], format="%H:%M:%S", errors="coerce")
        df["Heure_Int"]     = df["Heure_dt"].dt.hour
        df["Semaine"]       = df["Date_Commande"].dt.isocalendar().week
        MOIS_FR = {1:"Janvier",2:"Février",3:"Mars",4:"Avril",5:"Mai",6:"Juin",7:"Juillet",8:"Août",9:"Septembre",10:"Octobre",11:"Novembre",12:"Décembre"}; df["Mois_Nom"] = df["Date_Commande"].dt.month.map(MOIS_FR)
        df["Weekend"]       = df["Date_Commande"].dt.dayofweek >= 5

        # Nettoyage valeurs nulles
        df["Total_Commande"].fillna(df["Total_Commande"].median(), inplace=True)
        df["Temps_Attente_Min"].fillna(df["Temps_Attente_Min"].median(), inplace=True)
        df["Commentaire"].fillna("", inplace=True)

        # Suppression doublons
        before = len(df)
        df.drop_duplicates(subset=["ID_Commande"], inplace=True)
        after = len(df)
        if before != after:
            print(f"  ⚠ Doublons supprimés: {before - after}")

        self.data["commandes"] = df

        # Avis
        df_avis = self.data["avis"].copy()
        df_avis["Date_Avis"] = pd.to_datetime(df_avis["Date_Avis"])
        df_avis["Note_Moyenne"] = df_avis[["Note_Plat","Note_Service","Note_Ambiance"]].mean(axis=1).round(2)
        self.data["avis"] = df_avis

        # Réservations
        df_res = self.data["reservations"].copy()
        df_res["Date_Reservation"] = pd.to_datetime(df_res["Date_Reservation"])
        self.data["reservations"] = df_res

        # Stock — alertes
        df_ing = self.data["ingredients"].copy()
        df_ing["Alerte_Stock"] = df_ing["Quantite_Actuelle"] < df_ing["Seuil_Alerte_Stock"]
        df_ing["Valeur_Stock"] = df_ing["Quantite_Actuelle"] * df_ing["Prix_Unitaire"]
        self.data["ingredients"] = df_ing

        # Lignes commande
        df_lc = self.data["lignes_commande"].copy()
        df_lc["Sous_Total"].fillna(df_lc["Prix_Unitaire"] * df_lc["Quantite"], inplace=True)
        self.data["lignes_commande"] = df_lc

        print("  ✓ Données nettoyées et enrichies")
        return self

    def load(self) -> dict:
        return self.data


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 2 — ANALYSE EXPLORATOIRE (EDA) + KPIs
# ══════════════════════════════════════════════════════════════════════════════
class SmartRestoAnalytics:
    """Moteur d'analyse de données SmartResto"""

    def __init__(self, data: dict):
        self.d = data
        self.kpis = {}

    def compute_kpis(self) -> dict:
        """Calcul des KPIs principaux du restaurant"""
        df_cmd = self.d["commandes"]
        df_avis = self.d["avis"]
        df_res = self.d["reservations"]

        livrees = df_cmd[df_cmd["Statut_Commande"] == "Livrée"]

        self.kpis = {
            # Commandes
            "total_commandes":      len(df_cmd),
            "commandes_livrees":    len(livrees),
            "taux_completion":      round(len(livrees) / len(df_cmd) * 100, 1),
            "commandes_annulees":   len(df_cmd[df_cmd["Statut_Commande"]=="Annulée"]),
            "taux_annulation":      round(len(df_cmd[df_cmd["Statut_Commande"]=="Annulée"]) / len(df_cmd) * 100, 1),

            # Chiffre d'affaires
            "ca_total_fcfa":        int(livrees["Total_Commande"].sum()),
            "ca_moyen_par_cmd":     round(livrees["Total_Commande"].mean(), 0),
            "ca_median":            round(livrees["Total_Commande"].median(), 0),
            "ca_max":               int(livrees["Total_Commande"].max()),

            # Clients
            "total_clients":        len(self.d["clients"]),
            "clients_fideles":      int(self.d["clients"]["Client_Fidele"].sum()),
            "taux_fidelite":        round(self.d["clients"]["Client_Fidele"].mean() * 100, 1),

            # Service
            "temps_attente_moyen":  round(df_cmd["Temps_Attente_Min"].mean(), 1),
            "temps_attente_min":    round(df_cmd["Temps_Attente_Min"].min(), 1),
            "temps_attente_max":    round(df_cmd["Temps_Attente_Min"].max(), 1),

            # Satisfaction
            "note_moyenne_plat":    round(df_avis["Note_Plat"].mean(), 2),
            "note_moyenne_service": round(df_avis["Note_Service"].mean(), 2),
            "note_moyenne_global":  round(df_avis["Note_Moyenne"].mean(), 2),
            "total_avis":           len(df_avis),

            # Réservations
            "total_reservations":   len(df_res),
            "reservations_honorees":len(df_res[df_res["Statut"]=="Honorée"]),
            "taux_show_up":         round(len(df_res[df_res["Statut"]=="Honorée"]) / len(df_res) * 100, 1),

            # Stock
            "ingredients_en_alerte": int(self.d["ingredients"]["Alerte_Stock"].sum()),
            "valeur_stock_total":   round(self.d["ingredients"]["Valeur_Stock"].sum(), 0),
        }
        return self.kpis

    def ca_par_periode(self) -> pd.DataFrame:
        """CA mensuel et trimestriel"""
        df = self.d["commandes"][self.d["commandes"]["Statut_Commande"]=="Livrée"].copy()
        df["Periode"] = df["Date_Commande"].dt.to_period("M")
        monthly = (df.groupby("Periode")["Total_Commande"]
                     .agg(["sum","count","mean"])
                     .rename(columns={"sum":"CA_FCFA","count":"Nb_Commandes","mean":"Panier_Moyen"})
                     .reset_index())
        monthly["Periode"] = monthly["Periode"].astype(str)
        monthly["CA_FCFA"] = monthly["CA_FCFA"].round(0)
        monthly["Panier_Moyen"] = monthly["Panier_Moyen"].round(0)
        monthly["Croissance_%"] = monthly["CA_FCFA"].pct_change().multiply(100).round(1)
        return monthly

    def top_plats(self, n=10) -> pd.DataFrame:
        """Top N plats par ventes et CA"""
        df = (self.d["lignes_commande"]
              .groupby("Nom_Plat")
              .agg(Nb_Ventes=("Quantite","sum"), CA_Total=("Sous_Total","sum"))
              .reset_index()
              .sort_values("Nb_Ventes", ascending=False)
              .head(n))
        df["CA_Total"] = df["CA_Total"].round(0)
        df["Rang"] = range(1, len(df)+1)
        return df

    def analyse_heures(self) -> pd.DataFrame:
        """Distribution des commandes par heure"""
        return (self.d["commandes"]
                .groupby("Heure_Int")["ID_Commande"]
                .count()
                .reset_index(name="Nb_Commandes")
                .sort_values("Heure_Int"))

    def analyse_modes_paiement(self) -> pd.DataFrame:
        """Répartition des modes de paiement"""
        df = (self.d["commandes"][self.d["commandes"]["Statut_Commande"]=="Livrée"]
              .groupby("Mode_Paiement")
              .agg(Nb_Transactions=("ID_Commande","count"),
                   CA_Total=("Total_Commande","sum"))
              .reset_index()
              .sort_values("CA_Total", ascending=False))
        df["Part_%"] = (df["Nb_Transactions"] / df["Nb_Transactions"].sum() * 100).round(1)
        df["CA_Total"] = df["CA_Total"].round(0)
        return df

    def satisfaction_evolution(self) -> pd.DataFrame:
        """Évolution satisfaction mensuelle"""
        df = self.d["avis"].copy()
        df["Mois"] = df["Date_Avis"].dt.to_period("M")
        return (df.groupby("Mois")[["Note_Plat","Note_Service","Note_Ambiance"]]
                  .mean().round(2).reset_index()
                  .assign(Mois=lambda x: x["Mois"].astype(str)))

    def stock_alertes(self) -> pd.DataFrame:
        """Ingrédients sous le seuil d'alerte"""
        df = self.d["ingredients"]
        alertes = df[df["Alerte_Stock"]].copy()
        alertes["Deficit"] = (alertes["Seuil_Alerte_Stock"] - alertes["Quantite_Actuelle"]).round(2)
        alertes["Urgence"] = alertes["Deficit"] / alertes["Seuil_Alerte_Stock"]
        return alertes.sort_values("Urgence", ascending=False)[
            ["Nom_Ingredient","Quantite_Actuelle","Seuil_Alerte_Stock",
             "Unite_Mesure","Deficit","Fournisseur_Principal"]
        ]

    def performance_serveurs(self) -> pd.DataFrame:
        """Performance par serveur"""
        df = self.d["commandes"]
        return (df[df["Statut_Commande"]=="Livrée"]
                .groupby("Serveur_Assigne")
                .agg(Nb_Commandes=("ID_Commande","count"),
                     CA_Total=("Total_Commande","sum"),
                     Temps_Moyen=("Temps_Attente_Min","mean"))
                .reset_index()
                .assign(CA_Total=lambda x: x["CA_Total"].round(0),
                        Temps_Moyen=lambda x: x["Temps_Moyen"].round(1))
                .sort_values("CA_Total", ascending=False))

    def analyse_reservations(self) -> dict:
        df = self.d["reservations"]
        return {
            "par_source": df.groupby("Source")["ID_Reservation"].count().to_dict(),
            "par_statut": df.groupby("Statut")["ID_Reservation"].count().to_dict(),
            "par_nb_pers": df.groupby("Nb_Personnes")["ID_Reservation"].count().to_dict(),
            "taux_show_up": round(len(df[df["Statut"]=="Honorée"]) / len(df) * 100, 1),
        }

    def prevision_ca(self) -> pd.DataFrame:
        """Prévision simple du CA sur 3 mois (régression linéaire)"""
        monthly = self.ca_par_periode()
        if len(monthly) < 6:
            return pd.DataFrame()
        x = np.arange(len(monthly))
        y = monthly["CA_FCFA"].values
        coeffs = np.polyfit(x, y, 1)
        poly = np.poly1d(coeffs)
        n = len(monthly)
        previsions = []
        for i in range(1, 4):
            ca_prevu = max(0, poly(n + i - 1))
            previsions.append({
                "Mois": f"M+{i}",
                "CA_Prevu_FCFA": round(ca_prevu, 0),
                "Tendance": "↑" if coeffs[0] > 0 else "↓"
            })
        return pd.DataFrame(previsions)

    def segmentation_clients(self) -> pd.DataFrame:
        """Segmentation RFM simplifiée des clients"""
        df_cmd = self.d["commandes"][self.d["commandes"]["Statut_Commande"]=="Livrée"].copy()
        df_cmd["Date_Commande"] = pd.to_datetime(df_cmd["Date_Commande"])
        ref_date = df_cmd["Date_Commande"].max()
        rfm = (df_cmd.groupby("ID_Client")
               .agg(Recence=(    "Date_Commande", lambda x: (ref_date - x.max()).days),
                    Frequence=(  "ID_Commande",   "count"),
                    Monetaire=(  "Total_Commande", "sum"))
               .reset_index())
        # Score RFM 1-3
        rfm["R_Score"] = pd.qcut(rfm["Recence"],    q=3, labels=[3,2,1]).astype(int)
        rfm["F_Score"] = pd.qcut(rfm["Frequence"],  q=3, labels=[1,2,3], duplicates="drop").astype(int)
        rfm["M_Score"] = pd.qcut(rfm["Monetaire"],  q=3, labels=[1,2,3]).astype(int)
        rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
        rfm["Segment"] = pd.cut(rfm["RFM_Score"], bins=[2,4,6,9],
                                 labels=["Client Passif","Client Régulier","Client VIP"])
        return rfm.sort_values("RFM_Score", ascending=False)


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 3 — VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════
class SmartRestoViz:
    """Générateur de visualisations"""

    def __init__(self, analytics: SmartRestoAnalytics, output_dir: str):
        self.a = analytics
        self.fig_dir = os.path.join(output_dir, "figures")

    def _save(self, name: str, fig=None):
        path = os.path.join(self.fig_dir, f"{name}.png")
        if fig:
            fig.savefig(path, bbox_inches="tight", dpi=150, facecolor="white")
            plt.close(fig)
        else:
            plt.savefig(path, bbox_inches="tight", dpi=150, facecolor="white")
            plt.close()
        return path

    def plot_ca_mensuel(self):
        df = self.a.ca_par_periode()
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), facecolor="white")

        # CA bars
        bars = ax1.bar(df["Periode"], df["CA_FCFA"]/1_000_000,
                       color=PALETTE[0], alpha=0.85, edgecolor="white", linewidth=0.5)
        # Ligne tendance
        x = np.arange(len(df))
        z = np.polyfit(x, df["CA_FCFA"].values/1_000_000, 1)
        p = np.poly1d(z)
        ax1.plot(df["Periode"], p(x), "--", color=COLORS["secondary"],
                 linewidth=2, label="Tendance", zorder=5)
        ax1.set_title("Évolution du Chiffre d'Affaires Mensuel — SmartResto", pad=15)
        ax1.set_ylabel("CA (Millions FCFA)")
        ax1.legend()
        ax1.tick_params(axis='x', rotation=45)
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h+0.05, f"{h:.1f}M",
                     ha="center", va="bottom", fontsize=7.5, color=COLORS["dark"])

        # Croissance
        cmap = [COLORS["success"] if v >= 0 else COLORS["secondary"]
                for v in df["Croissance_%"].fillna(0)]
        ax2.bar(df["Periode"], df["Croissance_%"].fillna(0), color=cmap, alpha=0.85)
        ax2.axhline(0, color="black", linewidth=0.8)
        ax2.set_title("Croissance mensuelle (%)")
        ax2.set_ylabel("Variation (%)")
        ax2.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        return self._save("01_ca_mensuel", fig)

    def plot_top_plats(self):
        df = self.a.top_plats(12)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor="white")

        # Top ventes
        colors_bar = [PALETTE[i % len(PALETTE)] for i in range(len(df))]
        bars = ax1.barh(df["Nom_Plat"][::-1], df["Nb_Ventes"][::-1],
                        color=colors_bar[::-1], edgecolor="white")
        ax1.set_title("Top Plats — Nombre de Ventes")
        ax1.set_xlabel("Quantité vendue")
        for bar in bars:
            ax1.text(bar.get_width() + 10, bar.get_y() + bar.get_height()/2,
                     f"{int(bar.get_width()):,}", va="center", fontsize=8)

        # Top CA
        bars2 = ax2.barh(df.sort_values("CA_Total")["Nom_Plat"],
                          df.sort_values("CA_Total")["CA_Total"]/1000,
                          color=PALETTE[1], alpha=0.8, edgecolor="white")
        ax2.set_title("Top Plats — Chiffre d'Affaires (FCFA)")
        ax2.set_xlabel("CA (en milliers FCFA)")
        for bar in bars2:
            ax2.text(bar.get_width() + 5, bar.get_y() + bar.get_height()/2,
                     f"{bar.get_width():.0f}k", va="center", fontsize=8)

        plt.tight_layout()
        return self._save("02_top_plats", fig)

    def plot_heures_commandes(self):
        df = self.a.analyse_heures()
        fig, ax = plt.subplots(figsize=(12, 5), facecolor="white")

        colors_h = []
        for h in df["Heure_Int"]:
            if 12 <= h <= 14: colors_h.append(COLORS["secondary"])
            elif 19 <= h <= 22: colors_h.append(COLORS["primary"])
            elif 7 <= h <= 10: colors_h.append(COLORS["gold"])
            else: colors_h.append(COLORS["light"])

        bars = ax.bar(df["Heure_Int"], df["Nb_Commandes"], color=colors_h, edgecolor="white")
        ax.set_title("Distribution des Commandes par Heure de la Journée")
        ax.set_xlabel("Heure")
        ax.set_ylabel("Nombre de Commandes")
        ax.set_xticks(range(0, 24))

        # Légende zones horaires
        from matplotlib.patches import Patch
        legend_elems = [
            Patch(facecolor=COLORS["gold"],      label="Petit-déjeuner (7h–10h)"),
            Patch(facecolor=COLORS["secondary"],  label="Déjeuner (12h–14h) "),
            Patch(facecolor=COLORS["primary"],    label="Dîner (19h–22h)"),
        ]
        ax.legend(handles=legend_elems, loc="upper left")

        plt.tight_layout()
        return self._save("03_heures_commandes", fig)

    def plot_paiements(self):
        df = self.a.analyse_modes_paiement()
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")

        # Pie
        wedges, texts, autotexts = ax1.pie(
            df["Nb_Transactions"],
            labels=df["Mode_Paiement"],
            autopct="%1.1f%%",
            colors=PALETTE[:len(df)],
            startangle=90,
            pctdistance=0.75
        )
        for at in autotexts:
            at.set_fontsize(9)
            at.set_fontweight("bold")
        ax1.set_title("Répartition des Modes de Paiement")

        # Bar CA
        ax2.bar(df["Mode_Paiement"], df["CA_Total"]/1_000_000,
                color=PALETTE[:len(df)], edgecolor="white")
        ax2.set_title("CA par Mode de Paiement (Millions FCFA)")
        ax2.set_ylabel("CA (Millions FCFA)")
        ax2.tick_params(axis='x', rotation=20)

        plt.tight_layout()
        return self._save("04_modes_paiement", fig)

    def plot_satisfaction(self):
        df = self.a.satisfaction_evolution()
        fig, ax = plt.subplots(figsize=(13, 5), facecolor="white")

        for col, label, color in [
            ("Note_Plat",     "Qualité Plat",  COLORS["primary"]),
            ("Note_Service",  "Service",       COLORS["secondary"]),
            ("Note_Ambiance", "Ambiance",      COLORS["gold"]),
        ]:
            ax.plot(df["Mois"], df[col], marker="o", label=label, color=color,
                    linewidth=2, markersize=4)

        ax.axhline(4.0, linestyle="--", color="gray", alpha=0.5, label="Objectif 4★")
        ax.set_title("Évolution de la Satisfaction Client — Moyenne Mensuelle")
        ax.set_ylabel("Note (/5)")
        ax.set_ylim(1, 5)
        ax.legend()
        ax.tick_params(axis='x', rotation=45)

        plt.tight_layout()
        return self._save("05_satisfaction", fig)

    def plot_stock_alertes(self):
        df = self.a.stock_alertes()
        if df.empty:
            return None
        fig, ax = plt.subplots(figsize=(11, max(4, len(df)*0.45)), facecolor="white")

        colors = [COLORS["secondary"] if d > 5 else COLORS["warning"]
                  for d in df["Deficit"]]
        bars = ax.barh(df["Nom_Ingredient"], df["Deficit"], color=colors, edgecolor="white")
        ax.set_title(f"⚠ Stock en Alerte — {len(df)} Ingrédients sous seuil critique",
                     color=COLORS["secondary"])
        ax.set_xlabel("Déficit (quantité manquante)")
        for bar in bars:
            ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                    f"{bar.get_width():.1f}", va="center", fontsize=8)

        plt.tight_layout()
        return self._save("06_stock_alertes", fig)

    def plot_rfm(self):
        rfm = self.a.segmentation_clients()
        fig, axes = plt.subplots(1, 3, figsize=(14, 5), facecolor="white")

        seg_counts = rfm["Segment"].value_counts()
        axes[0].pie(seg_counts, labels=seg_counts.index, autopct="%1.1f%%",
                    colors=[COLORS["gold"], COLORS["primary"], COLORS["success"]],
                    startangle=90)
        axes[0].set_title("Segmentation RFM Clients")

        axes[1].hist(rfm["Frequence"], bins=20, color=COLORS["primary"], alpha=0.8, edgecolor="white")
        axes[1].set_title("Distribution de la Fréquence de visite")
        axes[1].set_xlabel("Nb de commandes")
        axes[1].set_ylabel("Nb de clients")

        axes[2].hist(rfm["Monetaire"]/1000, bins=20, color=COLORS["secondary"], alpha=0.8, edgecolor="white")
        axes[2].set_title("Distribution de la Valeur Monétaire")
        axes[2].set_xlabel("Dépense totale (k FCFA)")
        axes[2].set_ylabel("Nb de clients")

        plt.tight_layout()
        return self._save("07_rfm", fig)

    def plot_jours_semaine(self):
        df = self.a.a.d["commandes"].copy()
        df["Jour"] = pd.to_datetime(df["Date_Commande"]).dt.day_name()
        ORDER = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        LABELS = ["Lundi","Mardi","Mercredi","Jeudi","Vendredi","Samedi","Dimanche"]
        day_data = df.groupby("Jour")["Total_Commande"].agg(["count","sum"]).reindex(ORDER).fillna(0)
        day_data.index = LABELS

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
        bar_colors = [COLORS["secondary"] if j in ["Samedi","Dimanche"] else COLORS["primary"] for j in LABELS]
        ax1.bar(LABELS, day_data["count"], color=bar_colors, edgecolor="white")
        ax1.set_title("Nombre de Commandes par Jour de la Semaine")
        ax1.set_ylabel("Nb Commandes")
        ax1.tick_params(axis='x', rotation=30)

        ax2.bar(LABELS, day_data["sum"]/1_000_000, color=bar_colors, edgecolor="white", alpha=0.85)
        ax2.set_title("CA par Jour de la Semaine (Millions FCFA)")
        ax2.set_ylabel("CA (Millions FCFA)")
        ax2.tick_params(axis='x', rotation=30)

        plt.tight_layout()
        return self._save("08_jours_semaine", fig)

    def generate_all(self) -> list:
        print("\n📊 [VIZ] Génération des visualisations...")
        figs = []
        tasks = [
            ("CA mensuel + croissance",    self.plot_ca_mensuel),
            ("Top plats (ventes & CA)",    self.plot_top_plats),
            ("Heures de commandes",        self.plot_heures_commandes),
            ("Modes de paiement",          self.plot_paiements),
            ("Satisfaction clients",       self.plot_satisfaction),
            ("Alertes stock",              self.plot_stock_alertes),
            ("Segmentation RFM",           self.plot_rfm),
            ("Distribution jours semaine", self.plot_jours_semaine),
        ]
        for label, func in tasks:
            path = func()
            if path:
                figs.append(path)
                print(f"  ✓ {label}")
        return figs


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 4 — REPORTING EXCEL AUTOMATISÉ
# ══════════════════════════════════════════════════════════════════════════════
class SmartRestoReport:
    """Générateur de rapport Excel professionnel multi-onglets"""

    # Styles Excel
    FILL_HEADER  = PatternFill("solid", fgColor="1A3A5C")
    FILL_KPI     = PatternFill("solid", fgColor="E74C3C")
    FILL_GOLD    = PatternFill("solid", fgColor="F0A500")
    FILL_ALT     = PatternFill("solid", fgColor="EAF2FB")
    FILL_ALERTE  = PatternFill("solid", fgColor="FADBD8")
    FONT_HEADER  = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
    FONT_TITLE   = Font(name="Calibri", bold=True, color="1A3A5C", size=14)
    FONT_KPI     = Font(name="Calibri", bold=True, color="FFFFFF", size=22)
    FONT_KPIL    = Font(name="Calibri", bold=False, color="FFFFFF", size=9)
    FONT_REG     = Font(name="Calibri", size=10)
    ALIGN_C      = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ALIGN_L      = Alignment(horizontal="left",   vertical="center")
    THIN         = Border(
        left=Side(style="thin", color="BBBBBB"),
        right=Side(style="thin", color="BBBBBB"),
        top=Side(style="thin", color="BBBBBB"),
        bottom=Side(style="thin", color="BBBBBB")
    )
    THICK_BOTTOM = Border(bottom=Side(style="medium", color="E74C3C"))

    def __init__(self, analytics: SmartRestoAnalytics, output_dir: str):
        self.a   = analytics
        self.out = output_dir
        self.wb  = Workbook()
        self.wb.remove(self.wb.active)

    def _style_header_row(self, ws, row, cols):
        for c in range(1, cols+1):
            cell = ws.cell(row=row, column=c)
            cell.fill   = self.FILL_HEADER
            cell.font   = self.FONT_HEADER
            cell.alignment = self.ALIGN_C
            cell.border = self.THIN

    def _style_data_row(self, ws, row, cols, alt=False):
        for c in range(1, cols+1):
            cell = ws.cell(row=row, column=c)
            if alt:
                cell.fill = self.FILL_ALT
            cell.font   = self.FONT_REG
            cell.alignment = self.ALIGN_L
            cell.border = self.THIN

    def _title(self, ws, text, row=1):
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=10)
        cell = ws.cell(row=row, column=1)
        cell.value     = text
        cell.font      = self.FONT_TITLE
        cell.alignment = self.ALIGN_C
        cell.fill      = PatternFill("solid", fgColor="EBF5FB")
        ws.row_dimensions[row].height = 30

    def _kpi_box(self, ws, row, col, label, value, color="1A3A5C"):
        fill = PatternFill("solid", fgColor=color)
        ws.merge_cells(start_row=row, start_column=col, end_row=row+1, end_column=col+1)
        c = ws.cell(row=row, column=col)
        c.value = str(value)
        c.fill  = fill
        c.font  = Font(name="Calibri", bold=True, color="FFFFFF", size=18)
        c.alignment = Alignment(horizontal="center", vertical="center")
        ws.merge_cells(start_row=row+2, start_column=col, end_row=row+2, end_column=col+1)
        lbl = ws.cell(row=row+2, column=col)
        lbl.value = label
        lbl.fill  = fill
        lbl.font  = Font(name="Calibri", bold=False, color="FFFFFF", size=9)
        lbl.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    def sheet_dashboard(self):
        ws = self.wb.create_sheet("🏠 Dashboard")
        ws.sheet_view.showGridLines = False

        # Titre principal
        ws.merge_cells("A1:N3")
        t = ws["A1"]
        t.value = "🍽️  SMARTRESTO — TABLEAU DE BORD ANALYTIQUE"
        t.font  = Font(name="Calibri", bold=True, color="FFFFFF", size=20)
        t.fill  = PatternFill("solid", fgColor="1A3A5C")
        t.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[1].height = 45
        ws.row_dimensions[2].height = 20
        ws.row_dimensions[3].height = 20

        ws["A4"] = f"Rapport généré le {datetime.now().strftime('%d/%m/%Y à %H:%M')}  |  Données: Jan 2024 – Déc 2025"
        ws["A4"].font = Font(name="Calibri", italic=True, color="777777", size=10)

        # KPIs Row 1
        kpis = self.a.compute_kpis()
        kpi_data = [
            (6, 1,  f"{kpis['ca_total_fcfa']/1_000_000:.1f}M FCFA", "💰 Chiffre d'Affaires Total",     "1A3A5C"),
            (6, 4,  f"{kpis['total_commandes']:,}",                   "📋 Total Commandes",               "2471B3"),
            (6, 7,  f"{kpis['taux_completion']}%",                    "✅ Taux Complétion",               "27AE60"),
            (6, 10, f"{kpis['ca_moyen_par_cmd']:,.0f}",               "🛒 Panier Moyen (FCFA)",           "8E44AD"),
            (11, 1, f"{kpis['note_moyenne_global']}/5",               "⭐ Satisfaction Globale",          "E67E22"),
            (11, 4, f"{kpis['taux_annulation']}%",                    "❌ Taux Annulation",               "C0392B"),
            (11, 7, f"{kpis['temps_attente_moyen']}min",              "⏱ Temps d'Attente Moyen",         "16A085"),
            (11, 10,f"{kpis['ingredients_en_alerte']}",               "⚠ Alertes Stock",                  "D35400"),
            (16, 1, f"{kpis['total_clients']:,}",                     "👥 Clients Enregistrés",           "2C3E50"),
            (16, 4, f"{kpis['taux_fidelite']}%",                      "💎 Taux Fidélité",                 "C0392B"),
            (16, 7, f"{kpis['total_reservations']:,}",                "📅 Réservations",                  "1ABC9C"),
            (16, 10,f"{kpis['taux_show_up']}%",                       "🏁 Taux Présence Réserv.",         "27AE60"),
        ]
        for row, col, val, label, color in kpi_data:
            self._kpi_box(ws, row, col, label, val, color)

        # Résumé mensuel compact
        row_start = 21
        ws.cell(row_start, 1).value = "ÉVOLUTION MENSUELLE DU CHIFFRE D'AFFAIRES"
        ws.cell(row_start, 1).font  = Font(name="Calibri", bold=True, color="1A3A5C", size=12)
        ws.merge_cells(start_row=row_start, start_column=1, end_row=row_start, end_column=8)

        monthly = self.a.ca_par_periode()
        headers = ["Période","CA (FCFA)","Nb Commandes","Panier Moyen","Croissance %"]
        r = row_start + 2
        for ci, h in enumerate(headers, 1):
            ws.cell(r, ci).value     = h
            ws.cell(r, ci).fill      = self.FILL_HEADER
            ws.cell(r, ci).font      = self.FONT_HEADER
            ws.cell(r, ci).alignment = self.ALIGN_C
        for i, (_, row_data) in enumerate(monthly.iterrows(), 1):
            r += 1
            vals = [row_data["Periode"],
                    f"{row_data['CA_FCFA']:,.0f}",
                    int(row_data["Nb_Commandes"]),
                    f"{row_data['Panier_Moyen']:,.0f}",
                    f"{row_data['Croissance_%']:+.1f}%" if pd.notna(row_data["Croissance_%"]) else "-"]
            for ci, v in enumerate(vals, 1):
                c = ws.cell(r, ci)
                c.value = v
                c.font  = self.FONT_REG
                c.fill  = self.FILL_ALT if i % 2 == 0 else PatternFill()
                c.border = self.THIN
                c.alignment = self.ALIGN_C

        # Largeurs colonnes
        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = 16

        print("  ✓ Dashboard")

    def sheet_ca_analyse(self):
        ws = self.wb.create_sheet("📈 CA & Tendances")
        self._title(ws, "ANALYSE DU CHIFFRE D'AFFAIRES — SmartResto 2024-2025", 1)

        monthly = self.a.ca_par_periode()
        previsions = self.a.prevision_ca()

        # Données mensuelles
        ws["A3"].value = "Évolution Mensuelle"
        ws["A3"].font  = Font(name="Calibri", bold=True, color="1A3A5C")
        headers = ["Mois","CA Total (FCFA)","Nb Commandes","Panier Moyen","Croissance %","Statut"]
        r = 4
        for ci, h in enumerate(headers, 1):
            ws.cell(r, ci).value = h
            ws.cell(r, ci).fill  = self.FILL_HEADER
            ws.cell(r, ci).font  = self.FONT_HEADER
            ws.cell(r, ci).alignment = self.ALIGN_C

        for i, (_, row_data) in enumerate(monthly.iterrows(), 1):
            r += 1
            croiss = row_data["Croissance_%"]
            statut = "📈 Hausse" if pd.notna(croiss) and croiss > 0 else ("📉 Baisse" if pd.notna(croiss) else "—")
            vals = [row_data["Periode"], row_data["CA_FCFA"], int(row_data["Nb_Commandes"]),
                    row_data["Panier_Moyen"], f"{croiss:+.1f}%" if pd.notna(croiss) else "-", statut]
            alt = i % 2 == 0
            for ci, v in enumerate(vals, 1):
                c = ws.cell(r, ci)
                c.value = v
                c.font  = self.FONT_REG
                if alt: c.fill = self.FILL_ALT
                c.border = self.THIN
                c.alignment = self.ALIGN_C

        # Graphique CA
        chart = LineChart()
        chart.title  = "Évolution du CA Mensuel"
        chart.y_axis.title = "CA (FCFA)"
        chart.style  = 10
        data_ref = Reference(ws, min_col=2, min_row=4, max_row=r)
        cats_ref = Reference(ws, min_col=1, min_row=5, max_row=r)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        chart.width  = 24
        chart.height = 14
        ws.add_chart(chart, f"H4")

        # Prévisions
        if not previsions.empty:
            pr = r + 3
            ws.cell(pr, 1).value = "PRÉVISIONS (Régression Linéaire)"
            ws.cell(pr, 1).font  = Font(name="Calibri", bold=True, color="E74C3C")
            pr += 1
            for ci, h in enumerate(["Période","CA Prévu (FCFA)","Tendance"], 1):
                ws.cell(pr, ci).value = h
                ws.cell(pr, ci).fill  = self.FILL_KPI
                ws.cell(pr, ci).font  = self.FONT_HEADER
                ws.cell(pr, ci).alignment = self.ALIGN_C
            for _, row_data in previsions.iterrows():
                pr += 1
                for ci, v in enumerate([row_data["Mois"], f"{row_data['CA_Prevu_FCFA']:,.0f}", row_data["Tendance"]], 1):
                    c = ws.cell(pr, ci)
                    c.value = v
                    c.font  = self.FONT_REG
                    c.fill  = PatternFill("solid", fgColor="FDEDEC")
                    c.border = self.THIN
                    c.alignment = self.ALIGN_C

        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = 18
        print("  ✓ CA & Tendances")

    def sheet_top_plats(self):
        ws = self.wb.create_sheet("🍽️ Top Plats")
        self._title(ws, "ANALYSE DES PLATS & BOISSONS — Performances & Popularité", 1)

        top = self.a.top_plats(20)
        headers = ["Rang","Plat / Boisson","Nb Ventes","CA Total (FCFA)","Part CA %"]
        total_ca = top["CA_Total"].sum()
        r = 3
        for ci, h in enumerate(headers, 1):
            ws.cell(r, ci).value = h
            ws.cell(r, ci).fill  = self.FILL_HEADER
            ws.cell(r, ci).font  = self.FONT_HEADER
            ws.cell(r, ci).alignment = self.ALIGN_C

        for i, (_, row_data) in enumerate(top.iterrows(), 1):
            r += 1
            part = round(row_data["CA_Total"] / total_ca * 100, 1)
            fill = PatternFill("solid", fgColor="FEF9E7") if i <= 3 else (
                   self.FILL_ALT if i % 2 == 0 else PatternFill())
            vals = [i, row_data["Nom_Plat"], int(row_data["Nb_Ventes"]),
                    f"{row_data['CA_Total']:,.0f}", f"{part}%"]
            for ci, v in enumerate(vals, 1):
                c = ws.cell(r, ci)
                c.value = v
                c.fill  = fill
                c.font  = Font(name="Calibri", bold=(i<=3), size=10)
                c.border = self.THIN
                c.alignment = self.ALIGN_C

        # Camembert top 5
        pie = PieChart()
        pie.title = "Part de CA — Top 5 Plats"
        pie_data = Reference(ws, min_col=4, min_row=3, max_row=8)
        pie_labs = Reference(ws, min_col=2, min_row=4, max_row=8)
        pie.add_data(pie_data, titles_from_data=True)
        pie.set_categories(pie_labs)
        pie.style = 10
        pie.width = 18
        pie.height = 12
        ws.add_chart(pie, "G3")

        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = max(
                18, max((len(str(c.value)) for c in col if c.value), default=10))
        print("  ✓ Top Plats")

    def sheet_satisfaction(self):
        ws = self.wb.create_sheet("⭐ Satisfaction")
        self._title(ws, "ANALYSE DE LA SATISFACTION CLIENT — Notes & Avis", 1)

        df_avis = self.a.a.d["avis"]
        kpis = self.a.kpis if self.a.kpis else self.a.compute_kpis()

        # KPIs satisfaction
        sat_kpis = [
            ("Note Moy. Plats",   f"{kpis['note_moyenne_plat']}/5"),
            ("Note Moy. Service", f"{kpis['note_moyenne_service']}/5"),
            ("Note Globale",      f"{kpis['note_moyenne_global']}/5"),
            ("Total Avis",        f"{kpis['total_avis']:,}"),
        ]
        r = 3
        for ci, (label, val) in enumerate(sat_kpis, 1):
            ws.cell(r, ci*2-1).value = val
            ws.cell(r, ci*2-1).font  = Font(name="Calibri", bold=True, color="1A3A5C", size=16)
            ws.cell(r, ci*2-1).alignment = self.ALIGN_C
            ws.cell(r+1, ci*2-1).value = label
            ws.cell(r+1, ci*2-1).font  = Font(name="Calibri", size=9, color="777777")
            ws.cell(r+1, ci*2-1).alignment = self.ALIGN_C

        # Distribution des notes
        r = 6
        ws.cell(r, 1).value = "Distribution des Notes Plats"
        ws.cell(r, 1).font  = Font(name="Calibri", bold=True, color="1A3A5C")
        r += 1
        note_dist = df_avis["Note_Plat"].value_counts().sort_index()
        for ci, (note, cnt) in enumerate(note_dist.items(), 1):
            ws.cell(r,   ci).value = f"{'⭐'*int(note)} ({int(note)})"
            ws.cell(r,   ci).font  = Font(name="Calibri", bold=True)
            ws.cell(r+1, ci).value = int(cnt)
            ws.cell(r+1, ci).font  = Font(name="Calibri", size=10)
            ws.cell(r+1, ci).fill  = PatternFill("solid", fgColor="EBF5FB")
            ws.cell(r+1, ci).alignment = self.ALIGN_C

        # Évolution mensuelle
        r = 10
        ws.cell(r, 1).value = "Évolution Mensuelle de la Satisfaction"
        ws.cell(r, 1).font  = Font(name="Calibri", bold=True, color="1A3A5C")
        r += 1
        evol = self.a.satisfaction_evolution()
        for ci, h in enumerate(["Mois","Note Plat","Note Service","Note Ambiance","Moyenne Globale"], 1):
            ws.cell(r, ci).value = h
            ws.cell(r, ci).fill  = self.FILL_HEADER
            ws.cell(r, ci).font  = self.FONT_HEADER
            ws.cell(r, ci).alignment = self.ALIGN_C
        for i, (_, row_data) in enumerate(evol.iterrows(), 1):
            r += 1
            moy = round((row_data["Note_Plat"]+row_data["Note_Service"]+row_data["Note_Ambiance"])/3, 2)
            vals = [row_data["Mois"], row_data["Note_Plat"],
                    row_data["Note_Service"], row_data["Note_Ambiance"], moy]
            alt = i % 2 == 0
            for ci, v in enumerate(vals, 1):
                c = ws.cell(r, ci)
                c.value = v
                c.font  = self.FONT_REG
                if alt: c.fill = self.FILL_ALT
                c.border = self.THIN
                c.alignment = self.ALIGN_C

        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = 18
        print("  ✓ Satisfaction")

    def sheet_stock(self):
        ws = self.wb.create_sheet("📦 Stock & Alertes")
        self._title(ws, "GESTION DES STOCKS — Inventaire & Alertes", 1)

        df_ing = self.a.a.d["ingredients"]
        alertes = self.a.stock_alertes()

        # Résumé stock
        ws["A3"] = f"Total ingrédients : {len(df_ing)}"
        ws["A3"].font = Font(name="Calibri", bold=True, color="1A3A5C")
        ws["D3"] = f"En alerte : {len(alertes)}"
        ws["D3"].font = Font(name="Calibri", bold=True, color="C0392B")
        ws["G3"] = f"Valeur stock totale : {df_ing['Valeur_Stock'].sum():,.0f} FCFA"
        ws["G3"].font = Font(name="Calibri", bold=True, color="27AE60")

        # Tableau inventaire complet
        r = 5
        ws.cell(r, 1).value = "INVENTAIRE COMPLET"
        ws.cell(r, 1).font  = Font(name="Calibri", bold=True, color="1A3A5C")
        r += 1
        headers = ["ID","Ingrédient","Quantité","Unité","Seuil Alerte",
                   "Prix Unitaire","Valeur Stock","Fournisseur","Alerte?"]
        for ci, h in enumerate(headers, 1):
            ws.cell(r, ci).value = h
            ws.cell(r, ci).fill  = self.FILL_HEADER
            ws.cell(r, ci).font  = self.FONT_HEADER
            ws.cell(r, ci).alignment = self.ALIGN_C

        for i, (_, row_data) in enumerate(df_ing.iterrows(), 1):
            r += 1
            alerte = row_data["Alerte_Stock"]
            fill = self.FILL_ALERTE if alerte else (self.FILL_ALT if i%2==0 else PatternFill())
            vals = [row_data["ID_Ingredient"], row_data["Nom_Ingredient"],
                    row_data["Quantite_Actuelle"], row_data["Unite_Mesure"],
                    row_data["Seuil_Alerte_Stock"], f"{row_data['Prix_Unitaire']:,.0f}",
                    f"{row_data['Valeur_Stock']:,.0f}", row_data["Fournisseur_Principal"],
                    "⚠ ALERTE" if alerte else "✅ OK"]
            for ci, v in enumerate(vals, 1):
                c = ws.cell(r, ci)
                c.value = v
                c.fill  = fill
                c.font  = Font(name="Calibri", size=10, bold=(ci==9 and alerte))
                c.border = self.THIN
                c.alignment = self.ALIGN_L

        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = 20
        print("  ✓ Stock & Alertes")

    def sheet_clients_rfm(self):
        ws = self.wb.create_sheet("👥 Clients RFM")
        self._title(ws, "SEGMENTATION CLIENTS — Analyse RFM (Récence, Fréquence, Monétaire)", 1)

        rfm = self.a.segmentation_clients()

        # Résumé
        for seg, color in [("Client VIP","F0A500"), ("Client Régulier","1A3A5C"), ("Client Passif","95A5A6")]:
            cnt = (rfm["Segment"] == seg).sum()
            pct = round(cnt / len(rfm) * 100, 1)

        r = 3
        segs = rfm["Segment"].value_counts()
        for ci, (seg, cnt) in enumerate(segs.items(), 1):
            pct = round(cnt/len(rfm)*100, 1)
            color = {"Client VIP":"F0A500","Client Régulier":"1A3A5C","Client Passif":"95A5A6"}.get(seg,"DDDDDD")
            ws.cell(r, ci*3-2).value = seg
            ws.cell(r, ci*3-2).font  = Font(name="Calibri", bold=True, color="FFFFFF", size=12)
            ws.cell(r, ci*3-2).fill  = PatternFill("solid", fgColor=color)
            ws.cell(r, ci*3-2).alignment = self.ALIGN_C
            ws.cell(r+1, ci*3-2).value = f"{cnt} clients ({pct}%)"
            ws.cell(r+1, ci*3-2).fill  = PatternFill("solid", fgColor=color)
            ws.cell(r+1, ci*3-2).font  = Font(name="Calibri", color="FFFFFF", size=10)
            ws.cell(r+1, ci*3-2).alignment = self.ALIGN_C

        # Top 50 clients VIP
        r = 6
        ws.cell(r, 1).value = "TOP 50 CLIENTS PAR VALEUR RFM"
        ws.cell(r, 1).font  = Font(name="Calibri", bold=True, color="1A3A5C")
        r += 1
        headers = ["ID Client","Récence (jours)","Fréquence","Dépense Totale (FCFA)","Score RFM","Segment"]
        for ci, h in enumerate(headers, 1):
            ws.cell(r, ci).value = h
            ws.cell(r, ci).fill  = self.FILL_HEADER
            ws.cell(r, ci).font  = self.FONT_HEADER
            ws.cell(r, ci).alignment = self.ALIGN_C

        for i, (_, row_data) in enumerate(rfm.head(50).iterrows(), 1):
            r += 1
            seg = str(row_data.get("Segment", ""))
            seg_color = {"Client VIP":"FEF9E7","Client Régulier":"EAF2FB","Client Passif":"F2F3F4"}.get(seg,"")
            fill = PatternFill("solid", fgColor=seg_color) if seg_color else PatternFill()
            vals = [row_data["ID_Client"], int(row_data["Recence"]),
                    int(row_data["Frequence"]), f"{row_data['Monetaire']:,.0f}",
                    int(row_data["RFM_Score"]), seg]
            for ci, v in enumerate(vals, 1):
                c = ws.cell(r, ci)
                c.value = v
                c.fill  = fill
                c.font  = self.FONT_REG
                c.border = self.THIN
                c.alignment = self.ALIGN_C

        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = 22
        print("  ✓ Clients RFM")

    def sheet_reservations(self):
        ws = self.wb.create_sheet("📅 Réservations")
        self._title(ws, "ANALYSE DES RÉSERVATIONS — SmartResto", 1)

        res_data = self.a.analyse_reservations()
        df_res = self.a.a.d["reservations"]

        r = 3
        # Par source
        ws.cell(r, 1).value = "RÉSERVATIONS PAR SOURCE"
        ws.cell(r, 1).font  = Font(name="Calibri", bold=True, color="1A3A5C")
        r += 1
        for ci, (src, cnt) in enumerate(res_data["par_source"].items(), 1):
            ws.cell(r,   ci).value = src
            ws.cell(r+1, ci).value = cnt
            ws.cell(r,   ci).fill  = self.FILL_HEADER
            ws.cell(r,   ci).font  = self.FONT_HEADER
            ws.cell(r+1, ci).fill  = self.FILL_ALT
            ws.cell(r+1, ci).alignment = self.ALIGN_C

        r = 7
        ws.cell(r, 1).value = "DÉTAIL DES RÉSERVATIONS"
        ws.cell(r, 1).font  = Font(name="Calibri", bold=True, color="1A3A5C")
        r += 1
        df_sample = df_res.head(200)
        headers = list(df_sample.columns)
        for ci, h in enumerate(headers, 1):
            ws.cell(r, ci).value = h
            ws.cell(r, ci).fill  = self.FILL_HEADER
            ws.cell(r, ci).font  = self.FONT_HEADER
            ws.cell(r, ci).alignment = self.ALIGN_C

        for i, (_, row_data) in enumerate(df_sample.iterrows(), 1):
            r += 1
            fill = self.FILL_ALT if i % 2 == 0 else PatternFill()
            for ci, v in enumerate(row_data, 1):
                c = ws.cell(r, ci)
                c.value = str(v) if pd.notna(v) else ""
                c.fill  = fill
                c.font  = self.FONT_REG
                c.border = self.THIN
                c.alignment = self.ALIGN_L

        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = 18
        print("  ✓ Réservations")

    def sheet_performance(self):
        ws = self.wb.create_sheet("👨‍🍳 Performance")
        self._title(ws, "PERFORMANCE DU PERSONNEL — Serveurs & Cuisiniers", 1)

        perf = self.a.performance_serveurs()
        r = 3
        headers = ["ID Personnel","Nb Commandes","CA Total (FCFA)","Temps Moyen (min)","Performance"]
        for ci, h in enumerate(headers, 1):
            ws.cell(r, ci).value = h
            ws.cell(r, ci).fill  = self.FILL_HEADER
            ws.cell(r, ci).font  = self.FONT_HEADER
            ws.cell(r, ci).alignment = self.ALIGN_C

        ca_max = perf["CA_Total"].max()
        for i, (_, row_data) in enumerate(perf.iterrows(), 1):
            r += 1
            pct = row_data["CA_Total"] / ca_max
            perf_label = "🥇 Excellent" if pct > 0.8 else ("🥈 Bon" if pct > 0.5 else "🥉 Moyen")
            fill = (PatternFill("solid", fgColor="FEF9E7") if i==1 else
                    self.FILL_ALT if i%2==0 else PatternFill())
            vals = [row_data["Serveur_Assigne"], int(row_data["Nb_Commandes"]),
                    f"{row_data['CA_Total']:,.0f}", row_data["Temps_Moyen"], perf_label]
            for ci, v in enumerate(vals, 1):
                c = ws.cell(r, ci)
                c.value = v
                c.fill  = fill
                c.font  = Font(name="Calibri", size=10, bold=(i==1))
                c.border = self.THIN
                c.alignment = self.ALIGN_C

        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = 22
        print("  ✓ Performance Personnel")

    def sheet_raw_commandes(self):
        """Onglet données brutes commandes (échantillon 5000)"""
        ws = self.wb.create_sheet("📋 Données Commandes")
        df = self.a.a.d["commandes"].head(5000)
        self._title(ws, "DONNÉES BRUTES — Commandes (échantillon 5 000 lignes)", 1)
        r = 3
        for ci, h in enumerate(df.columns, 1):
            ws.cell(r, ci).value = h
            ws.cell(r, ci).fill  = self.FILL_HEADER
            ws.cell(r, ci).font  = self.FONT_HEADER
            ws.cell(r, ci).alignment = self.ALIGN_C
        for i, (_, row_data) in enumerate(df.iterrows(), 1):
            r += 1
            alt = i % 2 == 0
            for ci, v in enumerate(row_data, 1):
                c = ws.cell(r, ci)
                c.value = str(v) if pd.notna(v) else ""
                if alt: c.fill = self.FILL_ALT
                c.font  = Font(name="Calibri", size=9)
                c.alignment = self.ALIGN_L
        for col in ws.columns:
            ws.column_dimensions[get_column_letter(col[0].column)].width = 16
        print("  ✓ Données brutes commandes")

    def generate(self, output_path: str):
        print("\n📝 [REPORT] Génération du rapport Excel...")
        self.sheet_dashboard()
        self.sheet_ca_analyse()
        self.sheet_top_plats()
        self.sheet_satisfaction()
        self.sheet_stock()
        self.sheet_clients_rfm()
        self.sheet_reservations()
        self.sheet_performance()
        self.sheet_raw_commandes()
        self.wb.save(output_path)
        size = os.path.getsize(output_path)
        print(f"\n  💾 Rapport Excel sauvegardé: {output_path}")
        print(f"  📦 Taille: {size/1024:.1f} Ko  |  {self.wb.sheetnames}")
        return output_path


# ══════════════════════════════════════════════════════════════════════════════
# MODULE 5 — CONSOLE DASHBOARD (KPIs en temps réel)
# ══════════════════════════════════════════════════════════════════════════════
def print_dashboard(kpis: dict):
    W = 70
    print("\n" + "═"*W)
    print("█" + " SMARTRESTO — TABLEAU DE BORD KPIs ".center(W-2) + "█")
    print("█" + datetime.now().strftime("  %d/%m/%Y  %H:%M:%S").center(W-2) + "█")
    print("═"*W)

    sections = [
        ("💰 CHIFFRE D'AFFAIRES", [
            ("CA Total",        f"{kpis['ca_total_fcfa']/1_000_000:.2f} M FCFA"),
            ("CA Moyen/Cmd",    f"{kpis['ca_moyen_par_cmd']:,.0f} FCFA"),
            ("CA Médian",       f"{kpis['ca_median']:,.0f} FCFA"),
        ]),
        ("📋 COMMANDES", [
            ("Total",           f"{kpis['total_commandes']:,}"),
            ("Livrées",         f"{kpis['commandes_livrees']:,} ({kpis['taux_completion']}%)"),
            ("Annulées",        f"{kpis['commandes_annulees']:,} ({kpis['taux_annulation']}%)"),
            ("Attente Moy.",    f"{kpis['temps_attente_moyen']} min"),
        ]),
        ("⭐ SATISFACTION", [
            ("Note Plats",      f"{kpis['note_moyenne_plat']}/5"),
            ("Note Service",    f"{kpis['note_moyenne_service']}/5"),
            ("Note Globale",    f"{kpis['note_moyenne_global']}/5"),
            ("Total Avis",      f"{kpis['total_avis']:,}"),
        ]),
        ("👥 CLIENTS", [
            ("Total",           f"{kpis['total_clients']:,}"),
            ("Fidèles",         f"{kpis['clients_fideles']:,} ({kpis['taux_fidelite']}%)"),
            ("Réservations",    f"{kpis['total_reservations']:,}"),
            ("Taux présence",   f"{kpis['taux_show_up']}%"),
        ]),
        ("📦 STOCK", [
            ("Alertes",         f"⚠ {kpis['ingredients_en_alerte']} ingrédients"),
            ("Valeur Stock",    f"{kpis['valeur_stock_total']:,.0f} FCFA"),
        ]),
    ]

    for title, items in sections:
        print(f"\n  ┌{'─'*(W-4)}┐")
        print(f"  │ {title:<{W-6}} │")
        print(f"  ├{'─'*(W-4)}┤")
        for label, val in items:
            print(f"  │  {label:<25} {val:<{W-33}} │")
        print(f"  └{'─'*(W-4)}┘")

    print("\n" + "═"*W)
    print(f"  ✓ Rapport Excel  |  ✓ {len(os.listdir(OUTPUT_DIR+'/figures'))} Graphiques  |  ✓ 17 tables CSV")
    print("═"*W + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN — PIPELINE COMPLET
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   SmartResto & TalkTable — Pipeline Analytique          ║")
    print("║   Gogaing Foguen Baudouin — Orange Digital Center       ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # 1. ETL
    etl = SmartRestoETL(DATA_DIR)
    etl.extract().transform()
    data = etl.load()

    # 2. Analytics
    analytics = SmartRestoAnalytics(data)
    kpis = analytics.compute_kpis()

    # 3. Dashboard console
    print_dashboard(kpis)

    # 4. Visualisations
    # Fix: pass analytics.a to viz for day analysis
    analytics.a = analytics  # self-reference for nested call
    viz = SmartRestoViz(analytics, OUTPUT_DIR)
    viz.a = analytics
    figures = viz.generate_all()

    # 5. Rapport Excel
    report = SmartRestoReport(analytics, OUTPUT_DIR)
    excel_path = os.path.join(OUTPUT_DIR, "SmartResto_Rapport_Analytique.xlsx")
    report.generate(excel_path)

    # 6. Export JSON KPIs
    kpis_path = os.path.join(OUTPUT_DIR, "kpis_smartresto.json")
    with open(kpis_path, "w", encoding="utf-8") as f:
        json.dump(kpis, f, ensure_ascii=False, indent=2)
    print(f"\n✅ KPIs exportés : {kpis_path}")

    print("\n" + "═"*60)
    print("  PIPELINE COMPLÉTÉ AVEC SUCCÈS ✅")
    print(f"  📁 Outputs : {OUTPUT_DIR}")
    print(f"  📊 Rapport : SmartResto_Rapport_Analytique.xlsx")
    print(f"  🖼  Figures : {len(figures)} graphiques générés")
    print(f"  📦 Dataset : 17 tables CSV — 12.8 Mo")
    print("═"*60)
