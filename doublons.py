# -*- coding: utf-8 -*-
"""
ANALYSE DES DOUBLONS - DATASET NETFLIX
"""

print(" ANALYSE DES DOUBLONS DANS LE DATASET NETFLIX")
print("=" * 50)

# Importation des bibliothèques
import pandas as pd

# Chargement des données
df = pd.read_csv('netflix.csv')

print(f"Taille initiale du dataset: {df.shape[0]} lignes, {df.shape[1]} colonnes")

# 1. VÉRIFICATION DES DOUBLONS COMPLETS
print("\nRECHERCHE DES DOUBLONS COMPLETS (toutes colonnes identiques)")
doublons_complets = df.duplicated().sum()
print(f"   • Doublons complets trouvés: {doublons_complets}")
print(f"   • Proportion: {(doublons_complets / len(df)) * 100:.2f}%")

# 2. VÉRIFICATION DES DOUBLONS SUR USER_ID (doit être unique)
print(f"\n VÉRIFICATION DES USER_ID UNIQUES")
user_id_uniques = df['User_ID'].nunique()
user_id_doublons = len(df) - user_id_uniques
print(f"   • User_ID uniques: {user_id_uniques}")
print(f"   • User_ID en double: {user_id_doublons}")
print(f"   • Cohérence: {' OK' if user_id_uniques == len(df) else '❌ PROBLÈME'}")

# 3. VÉRIFICATION DES DOUBLONS SUR NOM (peut avoir des homonymes)
print(f"\n ANALYSE DES NOMS EN DOUBLE (homonymes possibles)")
noms_doublons = df['Nom'].duplicated().sum()
print(f"   • Noms en double: {noms_doublons}")
print(f"   • Proportion: {(noms_doublons / len(df)) * 100:.2f}%")

# Afficher quelques exemples de noms en double
if noms_doublons > 0:
    noms_doubliques = df[df['Nom'].duplicated(keep=False)]['Nom'].value_counts().head(5)
    print(f"   • Top 5 des noms les plus fréquents:")
    for nom, count in noms_doubliques.items():
        print(f"      - {nom}: {count} occurrences")

# 4. VÉRIFICATION DES COMBINAISONS USER_ID + NOM
print(f"\n VÉRIFICATION DES COMBINAISONS USER_ID + NOM")
combinaison_doublons = df.duplicated(subset=['User_ID', 'Nom']).sum()
print(f"   • Doublons User_ID + Nom: {combinaison_doublons}")

# 5. ANALYSE DES DOUBLONS PARTIELS (même nom mais ID différent = homonymes)
if noms_doublons > 0 and user_id_doublons == 0:
    print(f"\n ANALYSE DES HOMONYMES")
    # Trouver les noms qui apparaissent avec différents User_ID
    homonymes = df.groupby('Nom')['User_ID'].nunique()
    vrai_homonymes = homonymes[homonymes > 1]
    print(f"   • Vrais homonymes (même nom, ID différent): {len(vrai_homonymes)}")

# 6. STRATÉGIE DE TRAITEMENT
print(f"\n" + "=" * 50)
print("  STRATÉGIE DE TRAITEMENT DES DOUBLONS")
print("=" * 50)

if doublons_complets == 0 and user_id_doublons == 0:
    print(" AUCUNE ACTION NÉCESSAIRE")
    print("   • Aucun doublon complet détecté")
    print("   • Tous les User_ID sont uniques")
    print("   • Dataset prêt pour l'analyse!")

else:
    print(" PLAN D'ACTION:")

    if doublons_complets > 0:
        print(f"   • Supprimer {doublons_complets} doublons complets")
        df_clean = df.drop_duplicates()
        print(f"   → Nouvelle taille: {df_clean.shape[0]} lignes")

    if user_id_doublons > 0:
        print(f"   • Résoudre {user_id_doublons} User_ID en double")
        print("   → Stratégie: Garder la dernière occurrence")
        df_clean = df.drop_duplicates(subset=['User_ID'], keep='last')

    if noms_doublons > 0 and user_id_doublons == 0:
        print("   • Les noms en double sont des homonymes - CONSERVER")
        print("   → Chaque User_ID est unique, donc pas de vrai doublon")

# 7. VÉRIFICATION FINALE
print(f"\n" + "=" * 50)
print(" VÉRIFICATION FINALE DE L'INTÉGRITÉ DES DONNÉES")
print("=" * 50)

# Vérifications supplémentaires
print(f" CHECKLIST D'INTÉGRITÉ:")
print(f"   • User_ID uniques: {df['User_ID'].nunique() == len(df)}")
print(f"   • Plage User_ID: {df['User_ID'].min()} à {df['User_ID'].max()}")
print(f"   • Gaps dans User_ID: {df['User_ID'].max() - df['User_ID'].nunique()}")

# Vérifier s'il y a des gaps dans la séquence des User_ID
user_ids_uniques = sorted(df['User_ID'].unique())
gaps = [user_ids_uniques[i + 1] - user_ids_uniques[i] for i in range(len(user_ids_uniques) - 1)]
gaps_exist = any(gap > 1 for gap in gaps)

print(f"   • Séquences manquantes dans User_ID: {'❌ OUI' if gaps_exist else 'NON'}")

print(f"\n CONCLUSION:")
if doublons_complets == 0 and user_id_doublons == 0:
    print(" DATASET NETFLIX EXEMPT DE DOUBLONS - QUALITÉ OPTIMALE")
else:
    print(" DOUBLONS DÉTECTÉS - NETTOYAGE RECOMMANDÉ AVANT ANALYSE")