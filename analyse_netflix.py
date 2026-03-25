# -*- coding: utf-8 -*-


print("=" * 50)


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

print(" Bibliothèques importées avec succès!")

# 2. Chargement des données
print("\n Chargement des données...")

possible_paths = [
    'netflix.xlsx',  # Même dossier que le script
    'netflix.csv',  # Même dossier que le script
    os.path.expanduser('netflix.xls'),  # Bureau
    os.path.expanduser('netflix.csv'),  # Bureau
]

df = None
file_path = None

for path in possible_paths:
    if os.path.exists(path):
        file_path = path
        print(f"Fichier trouvé : {path}")
        try:
            if path.endswith('.xlsx'):
                df = pd.read_excel(path)
            else:
                df = pd.read_csv(path)
            print(" Données chargées avec succès!")
            break
        except Exception as e:
            print(f" Erreur avec {path}: {e}")
            continue

if df is None:
    print(" Aucun fichier netflix trouvé!")
    print(" Assurez-vous que le fichier est nommé 'netflix.xlsx' ou 'netflix.csv'")
    print(" Et qu'il est dans le même dossier que ce script ou sur le Bureau")
    exit()

print("\n" + "=" * 50)
print(" EXPLORATION DES DONNÉES")
print("=" * 50)


print(f" TAILLE DU DATASET:")
print(f"   • Lignes (utilisateurs) : {df.shape[0]:,}")
print(f"   • Colonnes (variables)  : {df.shape[1]}")

# 3.2. Noms des colonnes
print(f"\n COLONNES DISPONIBLES:")
for i, col in enumerate(df.columns, 1):
    print(f"   {i}. {col}")

# 3.3. Types de données
print(f"\n TYPES DE DONNÉES:")
print(df.dtypes)

# 3.4. Valeurs manquantes
print(f"\n VALEURS MANQUANTES:")
missing_values = df.isnull().sum()
if missing_values.sum() == 0:
    print("   Aucune valeur manquante!")
else:
    for col, missing in missing_values.items():
        if missing > 0:
            print(f"   • {col}: {missing} valeurs manquantes")

# 4. Analyse détaillée par variable
print("\n" + "=" * 50)
print(" ANALYSE DÉTAILLÉE")
print("=" * 50)

# 4.1. Analyse de l'âge
print(f"\n ANALYSE PAR ÂGE:")
print(f"   • Âge minimum    : {df['Age'].min()} ans")
print(f"   • Âge maximum    : {df['Age'].max()} ans")
print(f"   • Âge moyen      : {df['Age'].mean():.1f} ans")
print(f"   • Âge médian     : {df['Age'].median()} ans")

# 4.2. Analyse des pays
print(f"\n ANALYSE PAR PAYS:")
print(f"   • Nombre de pays différents : {df['Pays'].nunique()}")
print(f"   • Top 5 des pays :")
top_countries = df['Pays'].value_counts().head()
for pays, count in top_countries.items():
    print(f"      - {pays}: {count} utilisateurs")

# 4.3. Analyse des genres
print(f"\n ANALYSE PAR GENRE:")
print(f"   • Nombre de genres différents : {df['Genre_favori'].nunique()}")
print(f"   • Top 5 des genres :")
top_genres = df['Genre_favori'].value_counts().head()
for genre, count in top_genres.items():
    print(f"      - {genre}: {count} utilisateurs")

# 4.4. Analyse des abonnements
print(f"\n ANALYSE DES ABONNEMENTS:")
subscription_counts = df['Type_d\'abonnement'].value_counts()
for sub_type, count in subscription_counts.items():
    percentage = (count / len(df)) * 100
    print(f"   • {sub_type}: {count} utilisateurs ({percentage:.1f}%)")

# 4.5. Analyse du visionnage
print(f"\n ANALYSE DU VISIONNAGE:")
print(f"   • Heures totales regardées : {df['Heures_regardées'].sum():,.0f} h")
print(f"   • Moyenne par utilisateur  : {df['Heures_regardées'].mean():.1f} h")
print(f"   • Maximum                  : {df['Heures_regardées'].max():.1f} h")
print(f"   • Minimum                  : {df['Heures_regardées'].min():.1f} h")

# 5. Réponses à vos questions de recherche
print("\n" + "=" * 50)
print(" RÉPONSES À VOS QUESTIONS")
print("=" * 50)

# 5.1. Quelle catégorie d'âge regarde le plus Netflix ?
print(f"\n QUEL ÂGE REGARDE LE PLUS NETFLIX?")

# Création de groupes d'âge
bins = [0, 18, 25, 35, 50, 65, 100]
labels = ['<18', '18-25', '26-35', '36-50', '51-65', '65+']
df['Groupe_age'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)

# LIGNE CORRIGÉE - ajout de observed=False
age_analysis = df.groupby('Groupe_age', observed=False).agg({
    'Heures_regardées': 'mean',
    'User_ID': 'count'
}).rename(columns={'Heures_regardées': 'Heures_moyennes', 'User_ID': 'Nombre_utilisateurs'})

print("    Heures moyennes par groupe d'âge:")
for age_group, data in age_analysis.iterrows():
    print(f"      • {age_group}: {data['Heures_moyennes']:.1f} heures ({data['Nombre_utilisateurs']} users)")

# Groupe qui regarde le plus
max_group = age_analysis['Heures_moyennes'].idxmax()
max_hours = age_analysis['Heures_moyennes'].max()
print(f"    Le groupe d'âge qui regarde le plus: {max_group} avec {max_hours:.1f} heures en moyenne")
# 5.2. Leurs genres de films préférés par âge
print(f"\n GENRES PRÉFÉRÉS PAR GROUPE D'ÂGE:")

for age_group in labels:
    group_data = df[df['Groupe_age'] == age_group]
    if len(group_data) > 0:
        top_genre = group_data['Genre_favori'].mode()[0]
        print(f"   • {age_group}: {top_genre}")

# 5.3. Les pays qui utilisent le plus la plateforme
print(f"\n PAYS LES PLUS ACTIFS SUR NETFLIX:")

country_analysis = df.groupby('Pays').agg({
    'Heures_regardées': ['sum', 'mean'],
    'User_ID': 'count'
}).round(1)

country_analysis.columns = ['Heures_totales', 'Heures_moyennes', 'Nombre_utilisateurs']
top_countries_hours = country_analysis.nlargest(5, 'Heures_totales')

print("    Top 5 des pays par heures totales regardées:")
for i, (country, data) in enumerate(top_countries_hours.iterrows(), 1):
    print(f"      {i}. {country}: {data['Heures_totales']:,.0f} heures ({data['Nombre_utilisateurs']} users)")

# 6. Visualisations simples
print("\n" + "=" * 50)
print(" CRÉATION DES GRAPHIQUES...")
print("=" * 50)

try:
    # Configuration des graphiques
    plt.rcParams['font.size'] = 10
    plt.rcParams['figure.figsize'] = (12, 8)

    # Graphique 1: Répartition par âge
    plt.figure(figsize=(15, 10))

    plt.subplot(2, 2, 1)
    df['Groupe_age'].value_counts().sort_index().plot(kind='bar', color='skyblue')
    plt.title('Répartition des utilisateurs par groupe d\'âge')
    plt.xlabel('Groupe d\'âge')
    plt.ylabel('Nombre d\'utilisateurs')
    plt.xticks(rotation=45)

    # Graphique 2: Top 10 des pays
    plt.subplot(2, 2, 2)
    df['Pays'].value_counts().head(10).plot(kind='bar', color='lightcoral')
    plt.title('Top 10 des pays')
    plt.xlabel('Pays')
    plt.ylabel('Nombre d\'utilisateurs')
    plt.xticks(rotation=45)

    # Graphique 3: Top 10 des genres
    plt.subplot(2, 2, 3)
    df['Genre_favori'].value_counts().head(10).plot(kind='bar', color='lightgreen')
    plt.title('Top 10 des genres favoris')
    plt.xlabel('Genre')
    plt.ylabel('Nombre d\'utilisateurs')
    plt.xticks(rotation=45)

    # Graphique 4: Types d'abonnement
    plt.subplot(2, 2, 4)
    df['Type_d\'abonnement'].value_counts().plot(kind='pie', autopct='%1.1f%%')
    plt.title('Répartition des types d\'abonnement')

    plt.tight_layout()
    plt.savefig('analyse_netflix.png', dpi=300, bbox_inches='tight')
    plt.show()

    print(" Graphiques créés et sauvegardés!")

except Exception as e:
    print(f" Erreur avec les graphiques: {e}")
    print(" Mais l'analyse textuelle fonctionne!")


print("\n" + "=" * 50)
print(" ANALYSE TERMINÉE AVEC SUCCÈS!")
print("=" * 50)
print(f"\n RÉCAPITULATIF:")
print(f"   • Dataset analysé: {len(df):,} utilisateurs")
print(f"   • Groupe d'âge le plus actif: {max_group}")
print(f"   • Pays le plus représenté: {top_countries.index[0]}")
print(f"   • Genre le plus populaire: {top_genres.index[0]}")
print(f"\n Fichier source: {file_path}")
print(" Graphique sauvegardé: analyse_netflix.png")

