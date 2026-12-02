
# ============================================================
# APPLICATION STREAMLIT M2 SID
# Facteurs associés à l'amputation du pied diabétique
# Modèle prédictif : Random Forest optimisé
# Base de modélisation : 185 patients
# ============================================================

import os
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency, mannwhitneyu

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="APPLICATION Pieds Diabétique",
    page_icon="🏥",
    layout="wide"
)

BLEU_FONCE = "#12345A"
BLEU_PRINCIPAL = "#173F6B"
BLEU_SURVOL = "#0B2545"
BLEU_SECONDAIRE = "#42678F"
BLEU_CLAIR = "#A7D8F0"
BLEU_TRES_CLAIR = "#D9EFFA"

VARIABLE_CIBLE = "AMPUT"

SEUIL_DECISION = 0.50

VARIABLES_NUMERIQUES = [
    "AGE",
    "CLAIRANCE",
    "DUREE_EVOL_PIED(en jours)",
    "GLYCEMIE(g/l)"
]

# Les 11 variables explicatives retenues
VARIABLES_FORMULAIRE = [
    "AGE",
    "SEXE",
    "TEXAS_GRADE",
    "TYPE_LESION",
    "ARTERIOPATHIE",
    "HTA",
    "CLAIRANCE",
    "DUREE_EVOL_PIED(en jours)",
    "AVC",
    "INFECTION",
    "GLYCEMIE(g/l)"
]

# Les 16 colonnes exactes utilisées pendant la modélisation
COLONNES_ATTENDUES = [
    "AGE",
    "SEXE",
    "ARTERIOPATHIE",
    "CLAIRANCE",
    "AVC",
    "HTA",
    "DUREE_EVOL_PIED(en jours)",
    "GLYCEMIE(g/l)",
    "INFECTION",
    "TYPE_LESION_FASCIITE NECROSANTE",
    "TYPE_LESION_GANGRENE",
    "TYPE_LESION_PHLEGMON",
    "TYPE_LESION_ULCERE",
    "TEXAS_GRADE_GRADE 1",
    "TEXAS_GRADE_GRADE 2",
    "TEXAS_GRADE_GRADE 3"
]

MODALITES_SEXE = ["FEMININ", "MASCULIN"]
MODALITES_OUI_NON = ["NON", "OUI"]

MODALITES_TEXAS = [
    "GRADE 1",
    "GRADE 2",
    "GRADE 3"
]

MODALITES_LESION = [
    "FASCIITE NECROSANTE",
    "GANGRENE",
    "PHLEGMON",
    "ULCERE"
]


# ============================================================
# 2. DESIGN BLEU FONCÉ
# ============================================================

st.markdown(f"""
<style>
:root {{
    --bleu-fonce: {BLEU_FONCE};
    --bleu-principal: {BLEU_PRINCIPAL};
    --bleu-survol: {BLEU_SURVOL};
}}

.stApp {{
    background-color: #FFFFFF;
    color: #172B4D;
}}

h1, h2, h3, h4 {{
    color: {BLEU_FONCE} !important;
    font-weight: 700 !important;
}}

section[data-testid="stSidebar"] {{
    background-color: {BLEU_FONCE} !important;
}}

section[data-testid="stSidebar"] * {{
    color: #FFFFFF !important;
}}

section[data-testid="stSidebar"] [data-testid="stRadio"] label {{
    background-color: {BLEU_PRINCIPAL};
    border-radius: 8px;
    padding: 7px 9px;
    margin-bottom: 5px;
}}

.stButton > button,
.stFormSubmitButton > button,
button[kind="primary"] {{
    background-color: {BLEU_FONCE} !important;
    color: #FFFFFF !important;
    border: 1px solid {BLEU_FONCE} !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    min-height: 40px;
}}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
button[kind="primary"]:hover {{
    background-color: {BLEU_SURVOL} !important;
    color: #FFFFFF !important;
    border-color: {BLEU_SURVOL} !important;
}}

.stRadio label, .stCheckbox label {{
    color: {BLEU_FONCE} !important;
}}

.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
}}

.stTabs [data-baseweb="tab"] {{
    background-color: {BLEU_FONCE} !important;
    color: #FFFFFF !important;
    border-radius: 6px 6px 0 0;
}}

.stTabs [aria-selected="true"] {{
    background-color: {BLEU_SURVOL} !important;
    color: #FFFFFF !important;
}}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] input {{
    border-color: {BLEU_FONCE} !important;
}}

div[data-testid="stAlert"] {{
    border-left-color: {BLEU_FONCE} !important;
}}

div[data-testid="stMetric"] {{
    border: 1px solid {BLEU_FONCE};
    border-radius: 9px;
    padding: 6px 8px !important;
    background-color: #FFFFFF;
    min-width: 0 !important;
}}

div[data-testid="stMetricLabel"] {{
    color: {BLEU_FONCE} !important;
    font-size: 0.78rem !important;
    white-space: normal !important;
}}

div[data-testid="stMetricValue"] {{
    color: {BLEU_FONCE} !important;
    font-size: 1.05rem !important;
    white-space: normal !important;
}}

div[data-testid="stHorizontalBlock"]:has(div[data-testid="stMetric"]) {{
    flex-wrap: nowrap !important;
    gap: 6px !important;
}}

hr {{
    border-color: {BLEU_FONCE} !important;
}}

.accueil-hero {{
    background: {BLEU_FONCE};
    color: white;
    padding: 20px 26px;
    border-radius: 12px;
    margin-bottom: 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
}}

.accueil-hero h1 {{
    color: white !important;
    margin: 0;
    font-size: 1.7rem;
    line-height: 1.2;
}}

.accueil-hero p {{
    color: white !important;
    margin: 0;
    font-size: 1rem;
}}

.accueil-section {{
    border: 1px solid #D7E0EA;
    border-left: 5px solid {BLEU_FONCE};
    border-radius: 9px;
    padding: 15px 17px;
    margin-bottom: 10px;
    background: #FFFFFF;
}}

.footer-m2 {{
    text-align: center;
    color: {BLEU_FONCE};
    font-weight: 600;
    font-size: 0.85rem;
    padding: 16px 8px;
    border-top: 2px solid {BLEU_FONCE};
    margin-top: 28px;
}}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. CHARGEMENT DES FICHIERS
# ============================================================

DOSSIER = os.path.dirname(os.path.abspath(__file__))

CHEMIN_MODELE = os.path.join(
    DOSSIER, "modele_rf_opt.pkl"
)

CHEMIN_SCALER = os.path.join(
    DOSSIER, "robust_scaler_rf.pkl"
)

CHEMIN_COLONNES = os.path.join(
    DOSSIER, "colonnes_modele_rf.pkl"
)

CHEMIN_BASE = os.path.join(
    DOSSIER, "BASE_PROP2.xlsx"
)


@st.cache_resource
def charger_modele():
    return joblib.load(CHEMIN_MODELE)


@st.cache_resource
def charger_scaler():
    return joblib.load(CHEMIN_SCALER)


@st.cache_resource
def charger_colonnes():
    return joblib.load(CHEMIN_COLONNES)


@st.cache_data
def charger_base():
    return pd.read_excel(CHEMIN_BASE)


try:

    modele = charger_modele()
    scaler = charger_scaler()
    COLONNES_MODELE = list(charger_colonnes())
    base = charger_base()

except Exception as erreur:

    st.error(
        "Chargement impossible. Vérifie que les fichiers suivants "
        "sont présents dans le même dossier que application.py : "
        "modele_rf_opt.pkl, robust_scaler_rf.pkl, "
        "colonnes_modele_rf.pkl et BASE_PROP2.xlsx."
    )

    st.code(str(erreur))
    st.stop()


# ============================================================
# 4. VÉRIFICATION DES FICHIERS
# ============================================================

if not hasattr(modele, "predict") or not hasattr(modele, "predict_proba"):
    st.error("Le fichier chargé ne contient pas un modèle valide.")
    st.stop()

if not hasattr(modele, "classes_"):
    st.error("Les classes du modèle ne sont pas disponibles.")
    st.stop()

classes_modele = list(modele.classes_)

if 1 not in classes_modele or 0 not in classes_modele:
    st.error("Le modèle doit contenir les classes 0 et 1.")
    st.stop()

INDICE_CLASSE_OUI = classes_modele.index(1)
INDICE_CLASSE_NON = classes_modele.index(0)

if COLONNES_MODELE != COLONNES_ATTENDUES:

    st.error(
        "Les colonnes enregistrées ne correspondent pas aux 16 "
        "colonnes attendues pour le nouveau modèle."
    )

    st.write("Colonnes enregistrées :", COLONNES_MODELE)
    st.stop()

if not all(col in base.columns for col in VARIABLES_FORMULAIRE):

    st.error(
        "Certaines variables nécessaires sont absentes de BASE_PROP2.xlsx."
    )

    st.write(
        "Variables manquantes :",
        [
            col for col in VARIABLES_FORMULAIRE
            if col not in base.columns
        ]
    )

    st.stop()

if not hasattr(scaler, "transform"):

    st.error("Le scaler chargé n'est pas valide.")
    st.stop()


# ============================================================
# 5. VARIABLES DESCRIPTIVES
# ============================================================

COLONNES_EXCLUES_DESC = [
    VARIABLE_CIBLE,
    "UniqueKey"
]

VARIABLES_DESC = [
    col for col in base.columns
    if col not in COLONNES_EXCLUES_DESC
]

VARIABLES_DESC_NUM = [
    col for col in VARIABLES_DESC
    if pd.api.types.is_numeric_dtype(base[col])
]

VARIABLES_DESC_QUAL = [
    col for col in VARIABLES_DESC
    if not pd.api.types.is_numeric_dtype(base[col])
]


# ============================================================
# 6. FONCTIONS DE PRÉTRAITEMENT
# ============================================================

def normaliser_texte(valeur):

    if pd.isna(valeur):
        return ""

    return str(valeur).strip().upper()


def encoder_binaire(valeur, variable):

    valeur = normaliser_texte(valeur)

    if variable == "SEXE":

        correspondances = {
            "MASCULIN": 1,
            "HOMME": 1,
            "M": 1,
            "FEMININ": 0,
            "FÉMININ": 0,
            "FEMME": 0,
            "F": 0
        }

    else:

        correspondances = {
            "OUI": 1,
            "YES": 1,
            "1": 1,
            "NON": 0,
            "NO": 0,
            "0": 0
        }

    if valeur not in correspondances:
        raise ValueError(
            f"Modalité inconnue pour {variable} : {valeur}"
        )

    return correspondances[valeur]


def preparer_donnees_modele(donnees_brutes):

    donnees = donnees_brutes.copy()

    X = pd.DataFrame(
        0.0,
        index=donnees.index,
        columns=COLONNES_MODELE
    )

    # Variables quantitatives
    for variable in VARIABLES_NUMERIQUES:

        X[variable] = pd.to_numeric(
            donnees[variable],
            errors="coerce"
        )

    # Variables binaires
    variables_binaires = [
        "SEXE",
        "ARTERIOPATHIE",
        "AVC",
        "HTA",
        "INFECTION"
    ]

    for variable in variables_binaires:

        X[variable] = donnees[variable].apply(
            lambda valeur: encoder_binaire(valeur, variable)
        )

    # Encodage du type de lésion
    for modalite in MODALITES_LESION:

        colonne = f"TYPE_LESION_{modalite}"

        X[colonne] = donnees["TYPE_LESION"].apply(
            lambda valeur: int(
                normaliser_texte(valeur) == modalite
            )
        )

    # Encodage du grade Texas
    for modalite in MODALITES_TEXAS:

        colonne = f"TEXAS_GRADE_{modalite}"

        X[colonne] = donnees["TEXAS_GRADE"].apply(
            lambda valeur: int(
                normaliser_texte(valeur) == modalite
            )
        )

    # Respect de l'ordre des colonnes de l'entraînement
    X = X[COLONNES_MODELE].astype(float)

    # Vérification des valeurs manquantes
    if X.isna().any().any():

        variables_manquantes = X.columns[
            X.isna().any()
        ].tolist()

        raise ValueError(
            "Valeurs manquantes dans les variables : "
            + ", ".join(variables_manquantes)
        )

    # Transformation des variables quantitatives
    X.loc[:, VARIABLES_NUMERIQUES] = scaler.transform(
        X[VARIABLES_NUMERIQUES]
    )

    return X


def preparer_patient(donnees_patient):

    patient_brut = pd.DataFrame([donnees_patient])

    return preparer_donnees_modele(patient_brut)


# ============================================================
# 7. EXTRACTION DES VALEURS SHAP
# ============================================================

def extraire_shap_classe(
    shap_values,
    indice_classe,
    n_observations,
    n_variables
):

    if hasattr(shap_values, "values"):
        shap_values = shap_values.values

    if isinstance(shap_values, list):

        valeurs = np.asarray(
            shap_values[indice_classe]
        )

    else:

        valeurs = np.asarray(shap_values)

        if valeurs.ndim == 3:

            if (
                valeurs.shape[0] == n_observations
                and valeurs.shape[1] == n_variables
            ):

                valeurs = valeurs[:, :, indice_classe]

            elif (
                valeurs.shape[0] == n_observations
                and valeurs.shape[2] == n_variables
            ):

                valeurs = valeurs[:, indice_classe, :]

            else:

                raise ValueError(
                    f"Format SHAP non reconnu : {valeurs.shape}"
                )

    if valeurs.ndim == 1 and n_observations == 1:
        valeurs = valeurs.reshape(1, -1)

    if valeurs.shape != (n_observations, n_variables):

        raise ValueError(
            f"Dimensions SHAP incorrectes : {valeurs.shape}"
        )

    return valeurs


# ============================================================
# 8. PRÉPARATION DE LA BASE POUR SHAP
# ============================================================

def preparer_base_shap(base_source):

    donnees = base_source.copy()

    donnees = donnees.dropna(
        subset=VARIABLES_FORMULAIRE
    )

    X = preparer_donnees_modele(donnees)

    return X


# ============================================================
# 9. MENU LATÉRAL
# ============================================================

with st.sidebar:

    st.markdown(
        "<h1 style='text-align:center;color:white;'>Marème DIONE</h1>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "Accueil",
            "Analyse descriptive",
            "Modélisation prédictive"
        ]
    )

    st.markdown("---")

    st.markdown(
        """
        <div style="text-align:center;">
            <p><b>Étude sur le pied diabétique</b></p>
            <p>CHU Abass Ndao — Dakar</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 10. ACCUEIL
# ============================================================

if page == "Accueil":

    st.markdown(
        """
        <div class="accueil-hero">
            <h1>Étude du pied diabétique</h1>
            <p>CHU Abass Ndao — Dakar</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Objectif de l'étude")

    st.write(
        "Cette étude vise à identifier les facteurs associés à "
        "l'amputation chez les patients hospitalisés pour un pied "
        "diabétique au service de médecine interne du CHU Abass Ndao "
        "de Dakar. Elle mobilise des méthodes statistiques et un "
        "modèle prédictif pour explorer les données disponibles."
    )

    st.markdown("---")

    st.subheader("Les grandes parties de l'application")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            <div class="accueil-section">
                <h3>1. Analyse descriptive</h3>
                <p>
                    Description des patients, structure des données,
                    valeurs manquantes, statistiques descriptives
                    et graphiques.
                </p>
                <p>
                    L'analyse bivariée explore les associations entre
                    les caractéristiques des patients et le statut
                    d'amputation.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            """
            <div class="accueil-section">
                <h3>2. Modélisation prédictive</h3>
                <p>
                    Évaluation du Random Forest optimisé,
                    présentation des performances, interprétabilité
                    SHAP et prédiction individuelle.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")

    st.subheader("À propos des résultats")

    st.write(
        "Les résultats dépendent de la qualité et de la taille de la "
        "base utilisée. Les prédictions sont des estimations statistiques "
        "et ne constituent ni un diagnostic ni une décision médicale."
    )


# ============================================================
# 11. ANALYSE DESCRIPTIVE
# ============================================================

elif page == "Analyse descriptive":

    st.title("Analyse descriptive")

    st.write(
        "Cette section résume les caractéristiques des patients et "
        "explore les associations statistiques avec le statut d'amputation."
    )

    st.markdown("---")

    # --------------------------------------------------------
    # 11.1 Structure de la base
    # --------------------------------------------------------

    st.subheader("1. Structure de la base")

    col1, col2 = st.columns(2)

    col1.metric(
        "Nombre d'observations",
        f"{base.shape[0]:,}".replace(",", " ")
    )

    col2.metric(
        "Nombre de variables",
        f"{base.shape[1]:,}".replace(",", " ")
    )

    st.caption("Aperçu des cinq premières observations.")

    st.dataframe(
        base.head(5),
        use_container_width=True
    )

    # --------------------------------------------------------
    # 11.2 Valeurs manquantes
    # --------------------------------------------------------

    st.markdown("---")

    st.subheader("2. Valeurs manquantes")

    manquants = base.isna().sum()

    tableau_manquants = pd.DataFrame({
        "Variable": manquants.index,
        "Valeurs manquantes": manquants.values,
        "Pourcentage (%)": (
            manquants.values / len(base) * 100
        ).round(2)
    }).sort_values(
        "Valeurs manquantes",
        ascending=False
    )

    st.dataframe(
        tableau_manquants,
        use_container_width=True,
        hide_index=True
    )

    total_manquants = int(manquants.sum())

    if total_manquants == 0:

        st.success(
            "Aucune valeur manquante dans la base chargée."
        )

    else:

        st.warning(
            f"La base contient {total_manquants} valeur(s) manquante(s)."
        )

    # --------------------------------------------------------
    # 11.3 Statistiques descriptives
    # --------------------------------------------------------

    st.markdown("---")

    st.subheader("3. Statistiques descriptives")

    if VARIABLES_DESC_NUM:

        statistiques = base[
            VARIABLES_DESC_NUM
        ].describe().T.round(2)

        statistiques.index.name = "Variable"

        st.dataframe(
            statistiques,
            use_container_width=True
        )

    else:

        st.warning(
            "Aucune variable quantitative n'est présente dans la base."
        )

    # --------------------------------------------------------
    # 11.4 Graphiques quantitatifs
    # --------------------------------------------------------

    st.markdown("---")

    st.subheader("4. Graphiques des variables quantitatives")

    if VARIABLES_DESC_NUM:

        variable_quantitative = st.selectbox(
            "Variable quantitative",
            VARIABLES_DESC_NUM,
            key="desc_quant_var"
        )

        type_graphique = st.radio(
            "Graphique",
            ["Histogramme", "Boxplots"],
            horizontal=True,
            key="desc_quant_graph"
        )

        fig, ax = plt.subplots(figsize=(8, 3.8))

        if type_graphique == "Histogramme":

            sns.histplot(
                data=base,
                x=variable_quantitative,
                kde=True,
                color=BLEU_FONCE,
                ax=ax
            )

            ax.set_ylabel("Effectif")

            ax.set_title(
                f"Distribution : {variable_quantitative}"
            )

        else:

            sns.boxplot(
                data=base,
                x=variable_quantitative,
                color=BLEU_SECONDAIRE,
                ax=ax
            )

            ax.set_title(
                f"Boxplots : {variable_quantitative}"
            )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    # --------------------------------------------------------
    # 11.5 Graphiques qualitatifs
    # --------------------------------------------------------

    st.markdown("---")

    st.subheader("5. Graphiques des variables qualitatives")

    if VARIABLES_DESC_QUAL:

        variable_qualitative = st.selectbox(
            "Variable qualitative",
            VARIABLES_DESC_QUAL,
            key="desc_qual_var"
        )

        effectifs = (
            base[variable_qualitative]
            .fillna("Manquant")
            .astype(str)
            .value_counts()
        )

        pourcentages = effectifs / effectifs.sum() * 100

        fig, ax = plt.subplots(figsize=(8, 3.8))

        barres = effectifs.plot(
            kind="bar",
            color=BLEU_CLAIR,
            edgecolor=BLEU_SECONDAIRE,
            ax=ax
        )

        ax.set_title(
            f"Répartition : {variable_qualitative}"
        )

        ax.set_xlabel("")
        ax.set_ylabel("Effectif")
        ax.tick_params(axis="x", rotation=30)

        decalage = max(effectifs.max() * 0.015, 0.2)

        for barre, pct in zip(
            barres.patches,
            pourcentages
        ):

            ax.text(
                barre.get_x() + barre.get_width() / 2,
                barre.get_height() + decalage,
                f"{pct:.1f} %",
                ha="center",
                va="bottom",
                fontsize=9
            )

        ax.set_ylim(0, effectifs.max() * 1.18)

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    # --------------------------------------------------------
    # 11.6 Répartition de l'amputation
    # --------------------------------------------------------

    st.markdown("---")

    st.subheader("6. Répartition selon l'amputation")

    if VARIABLE_CIBLE in base.columns:

        effectifs_amput = (
            base[VARIABLE_CIBLE]
            .fillna("Manquant")
            .astype(str)
            .value_counts()
        )

        fig, ax = plt.subplots(figsize=(5.5, 4.2))

        palette_bleue = [
            "#A7D8F0",
            "#D9EFFA",
            "#78BFE3",
            "#C4E6F5"
        ]

        couleurs_amput = [
            palette_bleue[i % len(palette_bleue)]
            for i in range(len(effectifs_amput))
        ]

        ax.pie(
            effectifs_amput.values,
            labels=effectifs_amput.index,
            autopct="%1.1f%%",
            startangle=140,
            colors=couleurs_amput,
            textprops={
                "color": "black",
                "fontsize": 12
            },
            radius=0.95
        )

        ax.set_title(
            "Répartition des patients selon le statut d'amputation",
            fontsize=13,
            pad=15
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.warning(
            "La variable AMPUT est absente de la base."
        )

    # --------------------------------------------------------
    # 11.7 Analyse bivariée
    # --------------------------------------------------------

    st.markdown("---")

    st.subheader("7. Analyse bivariée avec AMPUT")

    st.write(
        "L'analyse bivariée compare chaque variable explicative au statut "
        "d'amputation. Le test utilisé dépend du type de variable."
    )

    if VARIABLE_CIBLE not in base.columns:

        st.warning(
            "La variable AMPUT est absente de la base."
        )

    else:

        type_analyse = st.radio(
            "Type de variable",
            [
                "Variables qualitatives",
                "Variables quantitatives"
            ],
            horizontal=True,
            key="type_analyse_biv"
        )

        base_bivariee = base.dropna(
            subset=[VARIABLE_CIBLE]
        ).copy()

        # Harmonisation du statut AMPUT pour les tests
        base_bivariee["_AMPUT_LABEL"] = (
            base_bivariee[VARIABLE_CIBLE]
            .apply(normaliser_texte)
            .replace({
                "1": "OUI",
                "0": "NON",
                "TRUE": "OUI",
                "FALSE": "NON"
            })
        )

        if type_analyse == "Variables qualitatives":

            candidats = [
                v for v in VARIABLES_DESC_QUAL
                if v != VARIABLE_CIBLE
            ]

            if candidats:

                variable_bivariee = st.selectbox(
                    "Variable à comparer avec AMPUT",
                    candidats,
                    key="biv_qual_var"
                )

                donnees_test = base_bivariee[
                    [variable_bivariee, "_AMPUT_LABEL"]
                ].dropna()

                tableau = pd.crosstab(
                    donnees_test[variable_bivariee],
                    donnees_test["_AMPUT_LABEL"]
                )

                st.caption(
                    "Le graphique présente la répartition en pourcentage "
                    "de chaque statut d'amputation selon les modalités "
                    "de la variable."
                )

                if (
                    not tableau.empty
                    and tableau.to_numpy().sum() > 0
                ):

                    tableau_pct = (
                        tableau.div(
                            tableau.sum(axis=1),
                            axis=0
                        ) * 100
                    )

                    fig, ax = plt.subplots(figsize=(8, 4))

                    tableau_pct.plot(
                        kind="bar",
                        stacked=True,
                        color=["#D9EFFA", "#8CCBEA"],
                        edgecolor="white",
                        ax=ax
                    )

                    ax.set_title(
                        f"Répartition de AMPUT selon {variable_bivariee} (en %)"
                    )

                    ax.set_xlabel(variable_bivariee)
                    ax.set_ylabel("Pourcentage (%)")
                    ax.set_ylim(0, 100)
                    ax.tick_params(axis="x", rotation=30)

                    for conteneur in ax.containers:

                        etiquettes = [
                            f"{barre.get_height():.1f} %"
                            if barre.get_height() >= 5
                            else ""
                            for barre in conteneur
                        ]

                        ax.bar_label(
                            conteneur,
                            labels=etiquettes,
                            label_type="center",
                            fontsize=8,
                            color="#17324D"
                        )

                    ax.legend(
                        title="AMPUT",
                        bbox_to_anchor=(1.02, 1),
                        loc="upper left"
                    )

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)

                if (
                    tableau.shape[0] >= 2
                    and tableau.shape[1] >= 2
                ):

                    chi2, p_value, ddl, attendus = (
                        chi2_contingency(tableau)
                    )

                    n = tableau.to_numpy().sum()

                    dimension = min(
                        tableau.shape[0] - 1,
                        tableau.shape[1] - 1
                    )

                    cramers_v = (
                        np.sqrt(chi2 / (n * dimension))
                        if n > 0 and dimension > 0
                        else np.nan
                    )

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "P-value (Chi-deux)",
                        f"{p_value:.4f}"
                    )

                    col2.metric(
                        "V de Cramér",
                        f"{cramers_v:.3f}"
                    )

                    faibles = (
                        (attendus < 5).sum()
                        / attendus.size * 100
                    )

                    st.write(
                        f"Cellules avec effectif théorique inférieur "
                        f"à 5 : {faibles:.1f} %."
                    )

                    if p_value < 0.05:

                        st.success(
                            "Association statistique détectée au seuil de 5 %."
                        )

                    else:

                        st.info(
                            "Association non significative au seuil de 5 %."
                        )

                    st.caption(
                        "Si les effectifs théoriques sont faibles, "
                        "interpréter le test du Chi-deux avec prudence."
                    )

                else:

                    st.warning(
                        "Le test nécessite au moins deux modalités "
                        "par variable."
                    )

            else:

                st.info(
                    "Aucune variable qualitative disponible pour ce test."
                )

        else:

            candidats_num = [
                v for v in VARIABLES_DESC_NUM
                if v in base_bivariee.columns
            ]

            if candidats_num:

                variable_bivariee = st.selectbox(
                    "Variable quantitative à comparer avec AMPUT",
                    candidats_num,
                    key="biv_num_var"
                )

                donnees_test = base_bivariee[
                    [variable_bivariee, "_AMPUT_LABEL"]
                ].dropna()

                valeurs_non = donnees_test.loc[
                    donnees_test["_AMPUT_LABEL"] == "NON",
                    variable_bivariee
                ]

                valeurs_oui = donnees_test.loc[
                    donnees_test["_AMPUT_LABEL"] == "OUI",
                    variable_bivariee
                ]

                if (
                    len(valeurs_non) > 0
                    and len(valeurs_oui) > 0
                ):

                    resultat_test = mannwhitneyu(
                        valeurs_non,
                        valeurs_oui,
                        alternative="two-sided"
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "P-value (Mann–Whitney)",
                        f"{resultat_test.pvalue:.4f}"
                    )

                    col2.metric(
                        "Médiane NON",
                        f"{valeurs_non.median():.2f}"
                    )

                    col3.metric(
                        "Médiane OUI",
                        f"{valeurs_oui.median():.2f}"
                    )

                    fig, ax = plt.subplots(figsize=(7.5, 3.8))

                    graphique_biv = donnees_test.copy()
                    graphique_biv["_AMPUT_LABEL"] = pd.Categorical(
                        graphique_biv["_AMPUT_LABEL"],
                        categories=["NON", "OUI"],
                        ordered=True
                    )

                    sns.boxplot(
                        data=graphique_biv,
                        x="_AMPUT_LABEL",
                        y=variable_bivariee,
                        order=["NON", "OUI"],
                        color=BLEU_SECONDAIRE,
                        ax=ax
                    )

                    ax.set_xlabel("AMPUT")
                    ax.set_title(
                        f"{variable_bivariee} selon AMPUT"
                    )

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)

                    if resultat_test.pvalue < 0.05:

                        st.success(
                            "Différence statistiquement significative "
                            "au seuil de 5 %."
                        )

                    else:

                        st.info(
                            "Différence non significative au seuil de 5 %."
                        )

                else:

                    st.warning(
                        "Les deux groupes NON et OUI doivent contenir "
                        "des observations."
                    )

            else:

                st.info(
                    "Aucune variable quantitative disponible pour ce test."
                )


# ============================================================
# 12. MODÉLISATION PRÉDICTIVE
# ============================================================

elif page == "Modélisation prédictive":

    st.title("Modélisation prédictive")

    st.write(
        "Le Random Forest optimisé estime la classe d'amputation "
        "à partir des caractéristiques renseignées."
    )

    st.markdown("---")

    onglet_performances, onglet_shap, onglet_patient = st.tabs([
        "Performances",
        "Interprétabilité SHAP",
        "Prédiction patient"
    ])

    # ========================================================
    # 12.1 PERFORMANCES DU RANDOM FOREST
    # ========================================================

    with onglet_performances:

        st.subheader(
            "Performances du Random Forest optimisé"
        )

        st.caption(
            "Résultats obtenus sur le jeu de test de 56 patients."
        )

        col1, col2, col3, col4, col5 = st.columns(5, gap="small")

        col1.metric("Accuracy", "67,9 %")
        col2.metric("Précision", "66,7 %")
        col3.metric("Rappel", "87,5 %")
        col4.metric("F1-score", "75,7 %")
        col5.metric("AUC", "65,9 %")

        st.markdown("#### Lecture des métriques")

        st.write(
            "**Accuracy (67,9 %) :** proportion totale de prédictions correctes."
        )

        st.write(
            "**Précision (66,7 %) :** parmi les patients prédits OUI, "
            "proportion de ceux qui ont réellement été amputés."
        )

        st.write(
            "**Rappel (87,5 %) :** proportion des patients réellement "
            "amputés correctement identifiés par le modèle."
        )

        st.write(
            "**F1-score (75,7 %) :** moyenne harmonique de la précision "
            "et du rappel."
        )

        st.write(
            "**AUC (65,9 %) :** capacité du modèle à distinguer les "
            "patients amputés des non-amputés."
        )

        st.markdown("---")

        st.subheader("Matrice de confusion")

        matrice = np.array([
            [10, 14],
            [4, 28]
        ])

        fig, ax = plt.subplots(figsize=(4.8, 3.5))

        sns.heatmap(
            matrice,
            annot=True,
            fmt="d",
            cmap=sns.light_palette(
                BLEU_FONCE,
                as_cmap=True
            ),
            xticklabels=["NON prédit", "OUI prédit"],
            yticklabels=["NON réel", "OUI réel"],
            ax=ax,
            annot_kws={"fontsize": 11}
        )

        ax.set_xlabel("Classe prédite")
        ax.set_ylabel("Classe réelle")
        ax.set_title(
            "Matrice de confusion — Random Forest"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.info(
            "Le modèle a correctement classé 10 patients NON et "
            "28 patients OUI. Il a classé à tort 14 patients NON "
            "comme OUI et 4 patients OUI comme NON."
        )

        st.warning(
            "Le rappel de la classe NON est plus faible : le modèle "
            "identifie moins bien les patients non amputés. Les "
            "performances doivent être interprétées avec prudence "
            "compte tenu de la taille du jeu de test."
        )

    # ========================================================
    # 12.2 INTERPRÉTABILITÉ SHAP
    # ========================================================

    with onglet_shap:

        st.subheader(
            "Interprétabilité globale avec SHAP"
        )

        st.write(
            "SHAP permet d'évaluer la contribution des variables "
            "aux prédictions du Random Forest, notamment pour "
            "la classe OUI (amputation)."
        )

        if st.button(
            "Calculer les valeurs SHAP",
            type="primary",
            key="bouton_shap"
        ):

            try:

                import shap

                X_shap = preparer_base_shap(base)

                if X_shap.empty:

                    st.error(
                        "Aucune observation exploitable pour SHAP."
                    )

                else:

                    X_shap = X_shap.head(150)

                    with st.spinner(
                        "Calcul des valeurs SHAP en cours..."
                    ):

                        explainer = shap.TreeExplainer(modele)

                        shap_brut = explainer.shap_values(
                            X_shap
                        )

                        valeurs_oui = extraire_shap_classe(
                            shap_brut,
                            INDICE_CLASSE_OUI,
                            X_shap.shape[0],
                            X_shap.shape[1]
                        )

                    importance = np.abs(
                        valeurs_oui
                    ).mean(axis=0)

                    ordre = np.argsort(importance)

                    fig, ax = plt.subplots(figsize=(8.5, 5.2))

                    ax.barh(
                        np.array(X_shap.columns)[ordre],
                        importance[ordre],
                        color=BLEU_FONCE
                    )

                    ax.set_xlabel(
                        "Importance SHAP moyenne"
                    )

                    ax.set_ylabel("")

                    ax.set_title(
                        "Importance des variables — Random Forest optimisé"
                    )

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)

                    st.caption(
                        "Une importance SHAP élevée indique qu'une variable "
                        "contribue davantage aux prédictions du modèle. "
                        "Cette contribution ne démontre pas une relation causale."
                    )

            except ImportError:

                st.error(
                    "SHAP n'est pas installé. Exécute : pip install shap"
                )

            except Exception as erreur:

                st.error(
                    "Le calcul SHAP global a échoué."
                )

                st.code(str(erreur))

    # ========================================================
    # 12.3 PRÉDICTION INDIVIDUELLE
    # ========================================================

    with onglet_patient:

        st.subheader("Prédiction individuelle")

        st.write(
            "Renseigne les onze caractéristiques du patient, "
            "puis clique sur le bouton Prédire."
        )

        donnees_patient = {}

        with st.form("formulaire_patient"):

            st.markdown(
                "#### Caractéristiques du patient"
            )

            col1, col2 = st.columns(2)

            # Âge
            with col1:

                valeurs_age = pd.to_numeric(
                    base["AGE"],
                    errors="coerce"
                ).dropna()

                age_defaut = (
                    float(valeurs_age.median())
                    if len(valeurs_age) > 0
                    else 60.0
                )

                donnees_patient["AGE"] = st.number_input(
                    "Âge (années)",
                    min_value=0.0,
                    max_value=120.0,
                    value=age_defaut,
                    step=1.0
                )

            # Sexe
            with col2:

                donnees_patient["SEXE"] = st.selectbox(
                    "Sexe",
                    MODALITES_SEXE
                )

            # Grade Texas
            with col1:

                donnees_patient["TEXAS_GRADE"] = st.selectbox(
                    "Grade Texas",
                    MODALITES_TEXAS
                )

            # Type de lésion
            with col2:

                donnees_patient["TYPE_LESION"] = st.selectbox(
                    "Type de lésion",
                    MODALITES_LESION
                )

            # Artériopathie
            with col1:

                donnees_patient["ARTERIOPATHIE"] = st.selectbox(
                    "Artériopathie",
                    MODALITES_OUI_NON
                )

            # HTA
            with col2:

                donnees_patient["HTA"] = st.selectbox(
                    "Hypertension artérielle (HTA)",
                    MODALITES_OUI_NON
                )

            # Clairance
            with col1:

                valeurs_clairance = pd.to_numeric(
                    base["CLAIRANCE"],
                    errors="coerce"
                ).dropna()

                clairance_defaut = (
                    float(valeurs_clairance.median())
                    if len(valeurs_clairance) > 0
                    else 60.0
                )

                donnees_patient["CLAIRANCE"] = st.number_input(
                    "Clairance rénale",
                    min_value=0.0,
                    value=clairance_defaut,
                    step=1.0
                )

            # Durée d'évolution
            with col2:

                valeurs_duree = pd.to_numeric(
                    base["DUREE_EVOL_PIED(en jours)"],
                    errors="coerce"
                ).dropna()

                duree_defaut = (
                    float(valeurs_duree.median())
                    if len(valeurs_duree) > 0
                    else 30.0
                )

                donnees_patient["DUREE_EVOL_PIED(en jours)"] = (
                    st.number_input(
                        "Durée d'évolution du pied diabétique (jours)",
                        min_value=0.0,
                        value=duree_defaut,
                        step=1.0
                    )
                )

            # AVC
            with col1:

                donnees_patient["AVC"] = st.selectbox(
                    "AVC",
                    MODALITES_OUI_NON
                )

            # Infection
            with col2:

                donnees_patient["INFECTION"] = st.selectbox(
                    "Infection",
                    MODALITES_OUI_NON
                )

            # Glycémie
            with col1:

                valeurs_glycemie = pd.to_numeric(
                    base["GLYCEMIE(g/l)"],
                    errors="coerce"
                ).dropna()

                glycemie_defaut = (
                    float(valeurs_glycemie.median())
                    if len(valeurs_glycemie) > 0
                    else 1.0
                )

                donnees_patient["GLYCEMIE(g/l)"] = (
                    st.number_input(
                        "Glycémie (g/l)",
                        min_value=0.0,
                        value=glycemie_defaut,
                        step=0.1
                    )
                )

            bouton_predire = st.form_submit_button(
                "Prédire",
                type="primary",
                use_container_width=True
            )

        if bouton_predire:

            try:

                patient_modele = preparer_patient(
                    donnees_patient
                )

                # --------------------------------------------
                # PRÉDICTION AVEC UN SEUIL DE 50 %
                # --------------------------------------------

                probabilites = modele.predict_proba(
                    patient_modele
                )[0]

                probabilite_oui = float(
                    probabilites[INDICE_CLASSE_OUI]
                )

                prediction = (
                    1
                    if probabilite_oui >= SEUIL_DECISION
                    else 0
                )

                # Probabilité correspondant à la classe prédite
                if prediction == 1:

                    pourcentage_classe_predite = (
                        probabilite_oui * 100
                    )

                    classe_texte = "OUI — PATIENT AMPUTÉ"

                    explication = (
                        "Le modèle classe ce patient dans la catégorie OUI."
                    )

                else:

                    probabilite_non = float(
                        probabilites[INDICE_CLASSE_NON]
                    )

                    pourcentage_classe_predite = (
                        probabilite_non * 100
                    )

                    classe_texte = "NON — PATIENT NON AMPUTÉ"

                    explication = (
                        "Le modèle classe ce patient dans la catégorie NON."
                    )

                st.markdown("---")

                st.subheader(
                    "Résultat de la prédiction"
                )

                st.markdown(
                    f"""
                    <div style="
                        background:{BLEU_FONCE};
                        padding:15px;
                        border-radius:9px;
                        text-align:center;
                        color:white;
                    ">
                        <h3 style="color:white !important;">
                            Classe prédite : {classe_texte}
                        </h3>
                        <p>{explication}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.metric(
                    label="Pourcentage de la classe prédite",
                    value=f"{pourcentage_classe_predite:.2f} %"
                )

                st.progress(
                    min(
                        max(
                            pourcentage_classe_predite / 100,
                            0
                        ),
                        1
                    )
                )

                st.caption(
                    "Le seuil de classification est fixé à 50 %. "
                    "Le pourcentage affiché correspond uniquement à la "
                    "probabilité de la classe retenue (OUI ou NON). "
                    "Il s'agit d'une estimation du modèle et non d'une "
                    "certitude ni d'un diagnostic médical."
                )

                with st.expander(
                    "Caractéristiques saisies"
                ):

                    st.dataframe(
                        pd.DataFrame(
                            [donnees_patient]
                        ).T.rename(
                            columns={0: "Valeur saisie"}
                        ),
                        use_container_width=True
                    )

                # --------------------------------------------
                # SHAP INDIVIDUEL
                # --------------------------------------------

                st.markdown("---")

                st.subheader(
                    "Contributions SHAP pour ce patient"
                )

                try:

                    import shap

                    with st.spinner(
                        "Calcul des contributions SHAP du patient..."
                    ):

                        explainer_local = shap.TreeExplainer(
                            modele
                        )

                        explication_patient = (
                            explainer_local(patient_modele)
                        )

                        indice_classe_predite = (
                            classes_modele.index(prediction)
                        )

                        valeurs_shap = extraire_shap_classe(
                            explication_patient.values,
                            indice_classe_predite,
                            1,
                            patient_modele.shape[1]
                        )[0]

                    # Valeurs du patient dans leur unité d'origine
                    valeurs_affichage = patient_modele.iloc[0].copy()

                    valeurs_numeriques = (
                        patient_modele[VARIABLES_NUMERIQUES]
                    )

                    valeurs_affichage.loc[
                        VARIABLES_NUMERIQUES
                    ] = scaler.inverse_transform(
                        valeurs_numeriques
                    )[0]

                    contributions = pd.DataFrame({
                        "Variable": patient_modele.columns,
                        "Valeur du patient": (
                            valeurs_affichage.reindex(
                                patient_modele.columns
                            ).to_numpy()
                        ),
                        "Contribution SHAP": valeurs_shap
                    })

                    contributions["Valeur absolue"] = (
                        contributions["Contribution SHAP"].abs()
                    )

                    contributions = contributions.sort_values(
                        "Valeur absolue",
                        ascending=False
                    )

                    contributions_top = (
                        contributions.head(10).copy()
                    )

                    ordre = contributions_top.sort_values(
                        "Contribution SHAP"
                    )

                    etiquettes = []

                    for _, ligne in ordre.iterrows():

                        valeur = ligne["Valeur du patient"]

                        if isinstance(
                            valeur,
                            (
                                int,
                                float,
                                np.integer,
                                np.floating
                            )
                        ):

                            valeur_texte = (
                                f"{float(valeur):.2f}"
                            )

                        else:

                            valeur_texte = str(valeur)

                        etiquettes.append(
                            f"{ligne['Variable']} (valeur : {valeur_texte})"
                        )

                    couleurs = [
                        BLEU_PRINCIPAL
                        if valeur >= 0
                        else "#7B91A8"
                        for valeur in ordre["Contribution SHAP"]
                    ]

                    fig, ax = plt.subplots(
                        figsize=(10, 5.5)
                    )

                    ax.barh(
                        etiquettes,
                        ordre["Contribution SHAP"],
                        color=couleurs
                    )

                    ax.axvline(
                        0,
                        color="black",
                        linewidth=0.8
                    )

                    ax.set_xlabel(
                        "Contribution SHAP à la classe expliquée"
                    )

                    ax.set_ylabel("")

                    ax.set_title(
                        "Variables les plus contributives — Random Forest"
                    )

                    ax.tick_params(
                        axis="y",
                        labelsize=8
                    )

                    plt.tight_layout()

                    st.pyplot(fig)

                    plt.close(fig)

                    st.caption(
                        "Les contributions positives orientent la "
                        "prédiction vers la classe expliquée et les "
                        "contributions négatives dans le sens opposé. "
                        "Les valeurs entre parenthèses correspondent "
                        "aux valeurs du patient. Les variables "
                        "quantitatives sont présentées dans leur unité "
                        "d'origine. SHAP explique le modèle et ne "
                        "démontre pas une relation causale."
                    )

                except ImportError:

                    st.info(
                        "Pour afficher SHAP, installe la bibliothèque : "
                        "pip install shap"
                    )

                except Exception as erreur_shap:

                    st.warning(
                        "La prédiction a réussi, mais les contributions "
                        "SHAP n'ont pas pu être calculées."
                    )

                    st.code(str(erreur_shap))

            except Exception as erreur:

                st.error(
                    "La prédiction a échoué. Vérifie les modalités "
                    "saisies et le prétraitement des données."
                )

                st.code(str(erreur))


# ============================================================
# 13. PIED DE PAGE
# ============================================================

st.markdown(
    """
    <div class="footer-m2">
        Étude des facteurs associés à l'amputation chez les patients
        hospitalisés pour un pied diabétique au CHU Abass Ndao de Dakar
    </div>
    """,
    unsafe_allow_html=True
)
