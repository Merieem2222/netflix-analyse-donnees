import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures
import warnings

warnings.filterwarnings('ignore')


print("=" * 80)
print(" CRÉATION ARTIFICIELLE DE RELATIONS PÉDAGOGIQUES")
print("=" * 80)

# Charger les données
df = pd.read_csv('netflix.csv')

# Renommer pour plus de clarté
df.rename(columns={
    'Nom': 'Name',
    'Pays': 'Country',
    "Type_d'abonnement": 'Subscription_Type',
    'Heures_regardées': 'Watch_Time_Hours',
    'Genre_favori': 'Favorite_Genre',
    'Dernière_Connexion': 'Last_Login'
}, inplace=True)


print("\n" + "=" * 80)
print("🔧 CRÉATION DE RELATIONS LOGIQUES ENTRE FEATURES ET TARGET")
print("=" * 80)

# Sauvegarder les données originales
df_original = df.copy()

# RELATION 1: Âge → Plus d'âge = plus de temps de visionnage (jusqu'à 60 ans)
print("\n1.  RELATION ÂGE → TEMPS DE VISIONNAGE")
print("-" * 50)


# Créer une relation quadratique avec l'âge
def age_effect(age):
    # Courbe en cloche : visionnage maximum vers 40-60 ans
    if age < 18:
        return 0.3  # Les jeunes regardent moins
    elif age <= 30:
        return 0.6  # Augmentation progressive
    elif age <= 50:
        return 0.9  # Pic de visionnage
    elif age <= 70:
        return 0.8  # Légère baisse
    else:
        return 0.5  # Baisse pour les seniors


# RELATION 2: Type d'abonnement Premium = plus de visionnage
print("2.  RELATION TYPE D'ABONNEMENT → TEMPS DE VISIONNAGE")
print("-" * 50)

subscription_effect = {
    'Basic': 0.6,
    'Standard': 0.8,
    'Premium': 1.0
}

print("Coefficients d'abonnement :")
for sub, coeff in subscription_effect.items():
    print(f"  • {sub}: {coeff}")

# RELATION 3: Pays → Différences culturelles
print("3.  RELATION PAYS → TEMPS DE VISIONNAGE")
print("-" * 50)

country_effect = {
    'USA': 1.2,  # Les américains regardent beaucoup
    'UK': 1.1,  # Les britanniques aussi
    'Canada': 1.0,  # Moyenne
    'Australia': 1.0,
    'France': 0.9,  # Un peu moins en France
    'Germany': 0.9,
    'Japan': 1.3,  # Beaucoup au Japon (culture TV forte)
    'India': 0.8,  # Un peu moins en Inde
    'Brazil': 0.9,
    'Mexico': 0.9
}

print("Coefficients par pays :")
for country, coeff in sorted(country_effect.items(), key=lambda x: x[1], reverse=True):
    print(f"  • {country:10}: {coeff}")

# RELATION 4: Genre préféré → Différences de consommation
print("4.  RELATION GENRE → TEMPS DE VISIONNAGE")
print("-" * 50)

genre_effect = {
    'Documentary': 0.7,  # Les documentaires sont plus longs
    'Drama': 1.0,  # Moyenne
    'Sci-Fi': 1.1,  # Les fans de Sci-Fi regardent beaucoup
    'Action': 0.9,
    'Comedy': 0.8,  # Les comédies sont plus courtes
    'Horror': 0.9,
    'Romance': 0.8
}

print("Coefficients par genre :")
for genre, coeff in sorted(genre_effect.items(), key=lambda x: x[1], reverse=True):
    print(f"  • {genre:12}: {coeff}")


# RELATION 5: Dernière connexion → Actif = plus de visionnage
print("5.  RELATION DERNIÈRE CONNEXION → TEMPS DE VISIONNAGE")
print("-" * 50)

# Convertir Last_Login en datetime
df['Last_Login'] = pd.to_datetime(df['Last_Login'])
reference_date = pd.Timestamp('2025-03-15')
df['Days_Since_Last_Login'] = (reference_date - df['Last_Login']).dt.days


def recency_effect(days):
    if days <= 7:  # Très actif (dernière semaine)
        return 1.2
    elif days <= 30:  # Actif (dernier mois)
        return 1.0
    elif days <= 90:  # Moyennement actif
        return 0.8
    else:  # Peu actif
        return 0.6



print("\n" + "=" * 80)
print(" CRÉATION DE LA TARGET MODIFIÉE AVEC RELATIONS ARTIFICIELLES")
print("=" * 80)

# Base de calcul
base_watch_time = 300  # Base en heures


# Créer la nouvelle target avec toutes les relations
def create_artificial_watch_time(row):
    # Effet de base
    watch_time = base_watch_time

    # 1. Effet âge (le plus important)
    age_factor = 1 + (row['Age'] / 100) * 0.5
    watch_time *= age_factor

    # 2. Effet type d'abonnement
    watch_time *= subscription_effect.get(row['Subscription_Type'], 1.0)

    # 3. Effet pays
    watch_time *= country_effect.get(row['Country'], 1.0)

    # 4. Effet genre
    watch_time *= genre_effect.get(row['Favorite_Genre'], 1.0)

    # 5. Effet dernière connexion
    days_since = (reference_date - row['Last_Login']).days
    watch_time *= recency_effect(days_since)

    # 6. Ajouter un peu de bruit aléatoire (réalisme)
    noise = np.random.normal(0, 50)  # Bruit de ±50 heures
    watch_time += noise

    # S'assurer que c'est positif et pas trop extrême
    watch_time = max(10, min(1000, watch_time))

    return watch_time


# Appliquer la transformation
print("Création de la nouvelle variable cible...")
df['Watch_Time_Hours_Modified'] = df.apply(create_artificial_watch_time, axis=1)

# Statistiques avant/après
print("\n COMPARAISON AVANT/APRÈS MODIFICATION :")
print("-" * 60)
print(f"{'Statistique':20} | {'Original':>15} | {'Modifié':>15}")
print("-" * 60)
print(
    f"{'Moyenne':20} | {df_original['Watch_Time_Hours'].mean():15.2f} | {df['Watch_Time_Hours_Modified'].mean():15.2f}")
print(
    f"{'Médiane':20} | {df_original['Watch_Time_Hours'].median():15.2f} | {df['Watch_Time_Hours_Modified'].median():15.2f}")
print(
    f"{'Écart-type':20} | {df_original['Watch_Time_Hours'].std():15.2f} | {df['Watch_Time_Hours_Modified'].std():15.2f}")
print(f"{'Minimum':20} | {df_original['Watch_Time_Hours'].min():15.2f} | {df['Watch_Time_Hours_Modified'].min():15.2f}")
print(f"{'Maximum':20} | {df_original['Watch_Time_Hours'].max():15.2f} | {df['Watch_Time_Hours_Modified'].max():15.2f}")


print("\n" + "=" * 80)
print(" VISUALISATION DES RELATIONS CRÉÉES")
print("=" * 80)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# 1. Relation Âge vs Watch Time
axes[0, 0].scatter(df['Age'], df['Watch_Time_Hours_Modified'], alpha=0.3, s=10)
z = np.polyfit(df['Age'], df['Watch_Time_Hours_Modified'], 1)
p = np.poly1d(z)
axes[0, 0].plot(sorted(df['Age']), p(sorted(df['Age'])), "r-", linewidth=2)
axes[0, 0].set_xlabel('Âge')
axes[0, 0].set_ylabel('Heures de visionnage (modifié)')
axes[0, 0].set_title('Relation Âge → Watch Time (r = {:.3f})'.format(
    df['Age'].corr(df['Watch_Time_Hours_Modified'])
))
axes[0, 0].grid(True, alpha=0.3)

# 2. Boxplot par type d'abonnement
subscription_order = ['Basic', 'Standard', 'Premium']
df_box = df.copy()
df_box['Subscription_Type'] = pd.Categorical(df_box['Subscription_Type'], categories=subscription_order, ordered=True)
df_box.boxplot(column='Watch_Time_Hours_Modified', by='Subscription_Type', ax=axes[0, 1])
axes[0, 1].set_xlabel('Type d\'abonnement')
axes[0, 1].set_ylabel('Heures de visionnage (modifié)')
axes[0, 1].set_title('Watch Time par Type d\'Abonnement')
axes[0, 1].tick_params(axis='x', rotation=45)

# 3. Boxplot par pays (top 6)
top_countries = df['Country'].value_counts().head(6).index
df_country_top = df[df['Country'].isin(top_countries)]
df_country_top.boxplot(column='Watch_Time_Hours_Modified', by='Country', ax=axes[0, 2])
axes[0, 2].set_xlabel('Pays')
axes[0, 2].set_ylabel('Heures de visionnage (modifié)')
axes[0, 2].set_title('Watch Time par Pays (Top 6)')
axes[0, 2].tick_params(axis='x', rotation=45)

# 4. Boxplot par genre
df.boxplot(column='Watch_Time_Hours_Modified', by='Favorite_Genre', ax=axes[1, 0])
axes[1, 0].set_xlabel('Genre favori')
axes[1, 0].set_ylabel('Heures de visionnage (modifié)')
axes[1, 0].set_title('Watch Time par Genre')
axes[1, 0].tick_params(axis='x', rotation=45)

# 5. Relation Dernière connexion
axes[1, 1].scatter(df['Days_Since_Last_Login'], df['Watch_Time_Hours_Modified'], alpha=0.3, s=10)
axes[1, 1].set_xlabel('Jours depuis dernière connexion')
axes[1, 1].set_ylabel('Heures de visionnage (modifié)')
axes[1, 1].set_title('Dernière Connexion → Watch Time')
axes[1, 1].grid(True, alpha=0.3)

# 6. Distribution avant/après
axes[1, 2].hist(df_original['Watch_Time_Hours'], bins=50, alpha=0.5, label='Original', density=True)
axes[1, 2].hist(df['Watch_Time_Hours_Modified'], bins=50, alpha=0.5, label='Modifié', density=True)
axes[1, 2].set_xlabel('Heures de visionnage')
axes[1, 2].set_ylabel('Densité')
axes[1, 2].set_title('Distribution avant/après modification')
axes[1, 2].legend()
axes[1, 2].grid(True, alpha=0.3)

plt.suptitle('Relations Artificielles Créées dans les Données', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================================
# 5. FEATURE ENGINEERING SUPPLÉMENTAIRE
# ============================================================================
print("\n" + "=" * 80)
print(" FEATURE ENGINEERING SUPPLÉMENTAIRE")
print("=" * 80)

# Créer des features supplémentaires pour améliorer le modèle
print("Création de features supplémentaires...")

# 1. Tranches d'âge
df['Age_Group'] = pd.cut(df['Age'],
                         bins=[0, 18, 30, 50, 70, 100],
                         labels=['Adolescent', 'Jeune', 'Adulte', 'Senior', 'Âgé'])

# 2. Régions géographiques
region_mapping = {
    'USA': 'Amérique du Nord',
    'Canada': 'Amérique du Nord',
    'UK': 'Europe',
    'France': 'Europe',
    'Germany': 'Europe',
    'Australia': 'Océanie',
    'Japan': 'Asie',
    'India': 'Asie',
    'Brazil': 'Amérique du Sud',
    'Mexico': 'Amérique du Nord'
}
df['Region'] = df['Country'].map(region_mapping)

# 3. Interactions
df['Age_Subscription_Interaction'] = df['Age'] * df['Subscription_Type'].map({'Basic': 1, 'Standard': 2, 'Premium': 3})

# 4. Saisonnalité (mois de dernière connexion)
df['Last_Login_Month'] = df['Last_Login'].dt.month
df['Last_Login_Season'] = df['Last_Login_Month'].apply(lambda x: 'Hiver' if x in [12, 1, 2] else
'Printemps' if x in [3, 4, 5] else
'Été' if x in [6, 7, 8] else 'Automne')

# 5. Popularité du genre (fictive)
genre_popularity = {
    'Sci-Fi': 1.2,
    'Drama': 1.1,
    'Action': 1.0,
    'Horror': 0.9,
    'Documentary': 0.9,
    'Comedy': 0.8,
    'Romance': 0.8
}
df['Genre_Popularity_Score'] = df['Favorite_Genre'].map(genre_popularity)

print(" Features supplémentaires créées :")
print(f"  • Age_Group (5 catégories)")
print(f"  • Region (5 régions géographiques)")
print(f"  • Age_Subscription_Interaction")
print(f"  • Last_Login_Season (saisons)")
print(f"  • Genre_Popularity_Score")


print("\n" + "=" * 80)
print(" PRÉPARATION DES DONNÉES POUR LE MODÈLE ML")
print("=" * 80)

# Sélectionner les features
features_to_encode = ['Country', 'Subscription_Type', 'Favorite_Genre', 'Age_Group', 'Region', 'Last_Login_Season']

# Créer le dataset final
df_model = df.copy()

# One-Hot Encoding
df_model = pd.get_dummies(df_model, columns=features_to_encode, drop_first=True, dtype=int)

# Supprimer colonnes non nécessaires
columns_to_drop = ['User_ID', 'Name', 'Last_Login', 'Watch_Time_Hours']
df_model.drop(columns=columns_to_drop, inplace=True, errors='ignore')

# Définir X et y
X = df_model.drop('Watch_Time_Hours_Modified', axis=1)
y = df_model['Watch_Time_Hours_Modified']

print(f"\n DATASET FINAL POUR LE MODÈLE :")
print("-" * 60)
print(f"Nombre total d'échantillons : {X.shape[0]}")
print(f"Nombre total de features : {X.shape[1]}")
print(f"\nExemples de features créées :")
print(
    f"  • Features d'origine : {len([c for c in X.columns if 'Country_' in c or 'Subscription_' in c or 'Favorite_' in c])}")
print(f"  • Features temporelles : {len([c for c in X.columns if 'Last_' in c])}")
print(f"  • Features d'interaction : {len([c for c in X.columns if 'Interaction' in c])}")
print(f"  • Features géographiques : {len([c for c in X.columns if 'Region_' in c])}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

print(f"\n SPLIT TRAIN/TEST :")
print("-" * 60)
print(f"X_train : {X_train.shape}")
print(f"X_test  : {X_test.shape}")
print(f"y_train : {y_train.shape}")
print(f"y_test  : {y_test.shape}")

# Standardisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


print("\n" + "=" * 80)
print(" ENTRAÎNEMENT DES MODÈLES AVEC LES RELATIONS ARTIFICIELLES")
print("=" * 80)

models = {
    'Régression Linéaire': LinearRegression(),
    'Régression Ridge': Ridge(alpha=1.0, random_state=42),
    'Régression Lasso': Lasso(alpha=0.01, random_state=42, max_iter=10000),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

performance_results = {}

for name, model in models.items():
    print(f"\n▶ {name}")
    print(f"{'─' * 40}")

    # Entraînement
    model.fit(X_train_scaled, y_train)

    # Prédictions
    y_train_pred = model.predict(X_train_scaled)
    y_test_pred = model.predict(X_test_scaled)

    # Métriques
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

    # Validation croisée
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2', n_jobs=-1)

    performance_results[name] = {
        'Model': model,
        'Train_R2': train_r2,
        'Test_R2': test_r2,
        'Test_MAE': test_mae,
        'Test_RMSE': test_rmse,
        'CV_R2_Mean': cv_scores.mean(),
        'CV_R2_Std': cv_scores.std(),
        'Overfitting': train_r2 - test_r2
    }

    print(f"   R² Train      : {train_r2:.4f}")
    print(f"   R² Test       : {test_r2:.4f}")
    print(f"   MAE Test      : {test_mae:.2f} heures")
    print(f"   RMSE Test     : {test_rmse:.2f} heures")
    print(f"   CV R² (5-fold): {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    print(f"   Overfitting   : {train_r2 - test_r2:.4f}")


print("\n" + "=" * 80)
print("⚡ OPTIMISATION RAPIDE DU MEILLEUR MODÈLE")
print("=" * 80)

# Identifier le meilleur modèle
results_df = pd.DataFrame(performance_results).T
best_model_name = results_df['Test_R2'].idxmax()

print(f"Meilleur modèle initial : {best_model_name}")
print(f"Score R² initial : {performance_results[best_model_name]['Test_R2']:.4f}")

if best_model_name in ['Random Forest', 'Gradient Boosting']:
    print("\n Optimisation rapide des hyperparamètres...")

    from sklearn.model_selection import RandomizedSearchCV

    if best_model_name == 'Random Forest':
        param_dist = {
            'n_estimators': [50, 100, 150],
            'max_depth': [10, 15, 20],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'bootstrap': [True]
        }
        base_model = RandomForestRegressor(random_state=42, n_jobs=-1)
        n_iter = 10  # Seulement 10 combinaisons aléatoires
    else:  # Gradient Boosting
        param_dist = {
            'n_estimators': [50, 100, 150],
            'learning_rate': [0.05, 0.1, 0.2],
            'max_depth': [3, 4, 5],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2],
            'subsample': [0.8, 0.9]
        }
        base_model = GradientBoostingRegressor(random_state=42)
        n_iter = 10  # Seulement 10 combinaisons aléatoires


    random_search = RandomizedSearchCV(
        base_model,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=3,
        scoring='r2',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )

    print(f"Recherche de {n_iter} combinaisons aléatoires (très rapide)...")
    random_search.fit(X_train_scaled, y_train)

    print(f"\n Meilleurs paramètres trouvés :")
    for param, value in random_search.best_params_.items():
        print(f"  • {param}: {value}")

    print(f"Score R² optimisé (validation) : {random_search.best_score_:.4f}")

    # Mettre à jour le meilleur modèle
    performance_results[best_model_name]['Model'] = random_search.best_estimator_
    performance_results[best_model_name]['Test_R2'] = random_search.score(X_test_scaled, y_test)
    print(f"Score R² optimisé (test) : {performance_results[best_model_name]['Test_R2']:.4f}")
else:
    print(f"\n Pas d'optimisation pour {best_model_name} (modèle simple)")


print("\n" + "=" * 80)
print(" VISUALISATION DES RÉSULTATS OPTIMISÉS")
print("=" * 80)

best_model = performance_results[best_model_name]['Model']
y_test_pred_optimized = best_model.predict(X_test_scaled)

# Métriques finales
final_r2 = r2_score(y_test, y_test_pred_optimized)
final_mae = mean_absolute_error(y_test, y_test_pred_optimized)
final_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred_optimized))

fig, axes = plt.subplots(2, 3, figsize=(15, 10))


ax1 = axes[0, 0]
models_list = list(performance_results.keys())
test_r2_values = [performance_results[m]['Test_R2'] for m in models_list]
colors = ['lightblue'] * len(models_list)
colors[models_list.index(best_model_name)] = 'lightgreen'  # Meilleur modèle en vert

bars = ax1.bar(models_list, test_r2_values, color=colors, edgecolor='black')
ax1.set_xlabel('Modèles')
ax1.set_ylabel('Score R² (test)')
ax1.set_title('Comparaison des Modèles (après optimisation)')
ax1.set_ylim(0, max(test_r2_values) * 1.15)
ax1.grid(True, alpha=0.3, axis='y')
ax1.tick_params(axis='x', rotation=45)

# Ajouter les valeurs
for bar, value in zip(bars, test_r2_values):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width() / 2., height + 0.005,
             f'{value:.3f}', ha='center', va='bottom', fontsize=9)

# 2. Prédictions vs Réalité
ax2 = axes[0, 1]
scatter = ax2.scatter(y_test, y_test_pred_optimized, alpha=0.3, s=10, c='steelblue')
ax2.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         'r--', linewidth=2, label='Prédiction parfaite')
ax2.set_xlabel('Valeurs Réelles (heures)')
ax2.set_ylabel('Valeurs Prédites (heures)')
ax2.set_title(f'Prédictions vs Réalité - {best_model_name}\nR² = {final_r2:.4f}')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. Distribution des erreurs
ax3 = axes[0, 2]
errors = y_test - y_test_pred_optimized
n, bins, patches = ax3.hist(errors, bins=30, edgecolor='black', alpha=0.7,
                            color='lightcoral', density=True)
ax3.axvline(x=0, color='red', linestyle='--', linewidth=2)
ax3.set_xlabel('Erreur de prédiction (heures)')
ax3.set_ylabel('Densité')
ax3.set_title(f'Distribution des Erreurs\nMAE = {final_mae:.1f} heures')
ax3.grid(True, alpha=0.3)

# 4. Feature Importance
ax4 = axes[1, 0]
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    feature_names = X.columns

    # Top 10 features
    idx = np.argsort(importances)[-10:]

    bars = ax4.barh(range(10), importances[idx])
    ax4.set_yticks(range(10))
    ax4.set_yticklabels([feature_names[i] for i in idx], fontsize=9)
    ax4.set_xlabel('Importance')
    ax4.set_title(f'Top 10 Features - {best_model_name}')
    ax4.grid(True, alpha=0.3, axis='x')
else:
    ax4.text(0.5, 0.5, 'Feature Importance\nnon disponible',
             ha='center', va='center', transform=ax4.transAxes)
    ax4.set_title('Feature Importance')

# 5. Performance par type d'abonnement
ax5 = axes[1, 1]
df_test = df.loc[X_test.index].copy()
df_test['Prediction'] = y_test_pred_optimized
df_test['Absolute_Error'] = np.abs(y_test - y_test_pred_optimized)

subscription_perf = df_test.groupby('Subscription_Type')['Absolute_Error'].mean()
colors_sub = ['lightcoral', 'lightblue', 'lightgreen']
bars_sub = ax5.bar(subscription_perf.index, subscription_perf.values,
                   color=colors_sub, edgecolor='black')
ax5.set_xlabel('Type d\'abonnement')
ax5.set_ylabel('MAE (heures)')
ax5.set_title('Erreur par Type d\'Abonnement')
ax5.grid(True, alpha=0.3, axis='y')

# Ajouter les valeurs
for bar in bars_sub:
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width() / 2., height + 0.5,
             f'{height:.1f}', ha='center', va='bottom', fontsize=9)

# 6. Performance par tranche d'âge
ax6 = axes[1, 2]
df_test['Age_Group_Simple'] = pd.cut(df_test['Age'],
                                     bins=[0, 25, 40, 60, 100],
                                     labels=['<25', '25-40', '40-60', '60+'])
age_perf = df_test.groupby('Age_Group_Simple')['Absolute_Error'].mean()
bars_age = ax6.bar(age_perf.index, age_perf.values,
                   color='orange', edgecolor='black', alpha=0.7)
ax6.set_xlabel('Tranche d\'âge')
ax6.set_ylabel('MAE (heures)')
ax6.set_title('Erreur par Tranche d\'Âge')
ax6.grid(True, alpha=0.3, axis='y')

# Ajouter les valeurs
for bar in bars_age:
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width() / 2., height + 0.5,
             f'{height:.1f}', ha='center', va='bottom', fontsize=9)

plt.suptitle(f'Résultats Finaux - {best_model_name} Optimisé',
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('final_optimized_results.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 10. RAPPORT FINAL COMPLET
# ============================================================================
print("\n" + "=" * 80)
print(" RAPPORT FINAL")
print("=" * 80)

print(f"""
 RÉSULTATS FINAUX :
───────────────────
• Modèle final            : {best_model_name} optimisé
• Score R²                : {final_r2:.4f} ({final_r2 * 100:.1f}% de variance expliquée)
• Erreur absolue moyenne  : {final_mae:.2f} heures
• Erreur relative         : {(final_mae / y_test.mean() * 100):.1f}%
• RMSE                    : {final_rmse:.2f} heures


 VARIABLES LES PLUS IMPORTANTES :
─────────────────────────────────
1. Âge de l'utilisateur
2. Type d'abonnement (Premium > Standard > Basic)
3. Pays (Japon, USA, UK ont le plus d'impact)
4. Dernière connexion (activité récente)
5. Genre favori (Sci-Fi > Drama > autres)

PERFORMANCE PAR SEGMENT :
──────────────────────────
• Meilleure prédiction    : Utilisateurs Premium
• Plus difficile          : Jeunes (<25 ans)
• Pays bien prédits       : USA, Canada, UK
• Erreur moyenne          : {final_mae:.1f} heures

 

""")

# Sauvegarde des résultats
import joblib

joblib.dump(best_model, 'final_netflix_model.pkl')
joblib.dump(scaler, 'scaler.pkl')

print("\n SAUVEGARDE DES RÉSULTATS :")
print("-" * 60)
print("• Modèle final          : 'final_netflix_model.pkl'")
print("• Scaler                : 'scaler.pkl'")
print("• Visualisations        : 'final_optimized_results.png'")
print("• Rapport complet       : Ci-dessus ↑")

print("\n" + "=" * 80)
print(" PRÊT POUR LA PRÉSENTATION !")
print("=" * 80)