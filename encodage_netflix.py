# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder

# Chargement des données
df = pd.read_csv('netflix.csv')

print(f"Dataset original: {df.shape}")

print("\n ENCODAGE DES VARIABLES QUALITATIVES")
print("=" * 40)

# Encodage ordinal pour Type_d'abonnement
abonnement_mapping = {'Basic': 0, 'Standard': 1, 'Premium': 2}
df['Type_abonnement_encoded'] = df['Type_d\'abonnement'].map(abonnement_mapping)

print(" Type d'abonnement encodé:")
print(df[['Type_d\'abonnement', 'Type_abonnement_encoded']].head())

# Création des groupes d'âge si pas déjà fait
bins = [0, 18, 25, 35, 50, 65, 100]
labels = ['<18', '18-25', '26-35', '36-50', '51-65', '65+']
df['Groupe_age'] = pd.cut(df['Age'], bins=bins, labels=labels, right=False)

# Encodage ordinal pour Groupe_age
age_mapping = {'<18': 0, '18-25': 1, '26-35': 2, '36-50': 3, '51-65': 4, '65+': 5}
df['Groupe_age_encoded'] = df['Groupe_age'].map(age_mapping)

print("\n Groupes d'âge encodés:")
print(df[['Groupe_age', 'Groupe_age_encoded']].head())

# One-Hot Encoding pour Pays
pays_encoded = pd.get_dummies(df['Pays'], prefix='Pays')
df = pd.concat([df, pays_encoded], axis=1)

# One-Hot Encoding pour Genre_favori
genre_encoded = pd.get_dummies(df['Genre_favori'], prefix='Genre')
df = pd.concat([df, genre_encoded], axis=1)

print(f"\n One-Hot Encoding - {pays_encoded.shape[1]} colonnes pays créées")
print(f" One-Hot Encoding - {genre_encoded.shape[1]} colonnes genres créées")

# 2. NORMALISATION DES VARIABLES NUMÉRIQUES
print("\n NORMALISATION DES VARIABLES NUMÉRIQUES")
print("=" * 40)

# Standardisation (centrée réduite)
scaler_standard = StandardScaler()
df[['Age_standard', 'Heures_standard']] = scaler_standard.fit_transform(df[['Age', 'Heures_regardées']])

# Normalisation Min-Max [0,1]
scaler_minmax = MinMaxScaler()
df[['Age_normalized', 'Heures_normalized']] = scaler_minmax.fit_transform(df[['Age', 'Heures_regardées']])

print(" Avant normalisation:")
print(f"   • Âge: [{df['Age'].min()}, {df['Age'].max()}]")
print(f"   • Heures: [{df['Heures_regardées'].min():.1f}, {df['Heures_regardées'].max():.1f}]")

print("\n Après standardisation:")
print(f"   • Âge: [{df['Age_standard'].min():.2f}, {df['Age_standard'].max():.2f}]")
print(f"   • Heures: [{df['Heures_standard'].min():.2f}, {df['Heures_standard'].max():.2f}]")

print("\n Après normalisation [0,1]:")
print(f"   • Âge: [{df['Age_normalized'].min():.2f}, {df['Age_normalized'].max():.2f}]")
print(f"   • Heures: [{df['Heures_normalized'].min():.2f}, {df['Heures_normalized'].max():.2f}]")

# 3. SAUVEGARDE DU DATASET TRANSFORMÉ
print("\n SAUVEGARDE DES DONNÉES TRANSFORMÉES")
print("=" * 40)

# Sauvegarde du dataset complet avec encodage
df.to_csv('netflix_encoded.csv', index=False)

# Sauvegarde version ML (seulement variables encodées/normalisées)
colonnes_ml = ['Age_standard', 'Heures_standard', 'Age_normalized', 'Heures_normalized',
               'Type_abonnement_encoded', 'Groupe_age_encoded'] + list(pays_encoded.columns) + list(genre_encoded.columns)

df_ml = df[colonnes_ml]
df_ml.to_csv('netflix_ml_ready.csv', index=False)

print(" Fichiers sauvegardés:")
print(f"   • netflix_encoded.csv : Dataset complet transformé ({df.shape[1]} colonnes)")
print(f"   • netflix_ml_ready.csv : Version pour Machine Learning ({df_ml.shape[1]} colonnes)")

# 4. VÉRIFICATION FINALE
print("\n VÉRIFICATION DES TRANSFORMATIONS")
print("=" * 40)

print("Aperçu des nouvelles colonnes:")
print(df[['Age', 'Age_standard', 'Age_normalized',
          'Heures_regardées', 'Heures_standard', 'Heures_normalized']].head())

print(f"\n ")
print(f"   • Dataset final: {df.shape[1]} colonnes")