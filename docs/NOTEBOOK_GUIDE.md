# Guide développeur du notebook

Ce document explique l’objectif, la structure, les hypothèses et les sorties de
`src/notebooks/eda.ipynb`. Il permet à un autre développeur de comprendre et de
maintenir le notebook sans devoir analyser chaque cellule seul.

## Objectif du projet

Le notebook prédit la demande horaire de vélos (`cnt`) avec un seul modèle
prédictif : `LinearRegression` de scikit-learn.

Il entraîne également un `DummyRegressor(strategy="mean")`. Cet estimateur sert
uniquement de référence : il prédit toujours la demande moyenne observée pendant
l’entraînement. Il permet de vérifier que la régression linéaire apporte une
réelle valeur prédictive.

Le projet traite exclusivement un problème de régression. Ridge, Lasso, les
modèles de classification et les modèles complexes de type boîte noire restent
volontairement hors périmètre.

## Jeu de données

Le fichier principal est `src/data/hour.csv`, issu du jeu de données UCI Bike
Sharing. Il contient 17 379 observations horaires enregistrées en 2011 et 2012.

Colonnes importantes :

- `cnt` : nombre total de locations pendant une heure ; c’est la cible.
- `casual` : locations réalisées par les utilisateurs non inscrits.
- `registered` : locations réalisées par les utilisateurs inscrits.
- `instant` : identifiant séquentiel de la ligne.
- `dteday` : date calendaire brute.
- `season`, `yr`, `mnth`, `hr`, `holiday`, `weekday`, `workingday` et
  `weathersit` : informations calendaires et catégorielles.
- `temp` : température de l’air normalisée.
- `atemp` : température ressentie normalisée.
- `hum` : humidité normalisée.
- `windspeed` : vitesse du vent normalisée.

La cible respecte exactement la relation suivante :

```text
cnt = casual + registered
```

Par conséquent, `casual` et `registered` ne doivent jamais être utilisées comme
variables d’entrée. Leur présence révélerait directement la cible et créerait
une fuite de données.

## Bibliothèques utilisées

- `pandas` : chargement du CSV, manipulation des tableaux, regroupements,
  statistiques descriptives et export des CSV.
- `numpy` : opérations numériques et manipulation des tableaux numériques.
- `matplotlib` : création des figures, organisation des sous-graphiques et
  export des images.
- `seaborn` : graphiques statistiques comme les histogrammes, boîtes à
  moustaches, cartes de corrélation et droites de régression.
- `pathlib.Path` : construction portable des chemins et création des dossiers de
  sortie.
- `scikit-learn` : prétraitement, pipeline, modèles, prédictions et métriques de
  régression.

Les explications Markdown et les commentaires du notebook sont rédigés en
français. Les noms des classes et méthodes suivent l’API anglaise de
scikit-learn.

## Déroulement du notebook

### 1. Chargement des données

Le notebook lit `../data/hour.csv` relativement au dossier `src/notebooks/`,
puis affiche les dimensions et les premières lignes du tableau.

Jupyter exécute normalement le notebook dans le contexte de son propre dossier.
Les chemins de sortie utilisent donc `../../results/...`.

### 2. Tri et découpage chronologiques

Les lignes sont triées selon `instant` afin de conserver leur ordre temporel.
Elles sont ensuite séparées sans aucun mélange aléatoire :

- 80 % des observations les plus anciennes pour l’entraînement ;
- 20 % des observations les plus récentes pour le test final.

Ce découpage chronologique est essentiel. Un découpage aléatoire permettrait à
des observations futures d’influencer indirectement l’évaluation du passé.

Le notebook vérifie que le dernier index d’entraînement précède le premier index
de test. Il affiche également les tailles et les périodes pour rendre le
découpage contrôlable.

Il n’existe pas de jeu de validation, car le projet utilise une seule régression
linéaire sans sélection d’hyperparamètres.

### 3. Analyse exploratoire sur l’entraînement

L’analyse exploratoire susceptible d’influencer les choix de modélisation utilise
uniquement `train_df`. La période de test reste intacte jusqu’à l’évaluation
finale.

Les contrôles du schéma et de la qualité vérifient :

- les 17 379 lignes et 17 colonnes attendues ;
- les noms de colonnes attendus ;
- l’ordre croissant de l’identifiant chronologique ;
- l’identité exacte `cnt = casual + registered` ;
- les valeurs manquantes ;
- les lignes dupliquées ;
- le type et le nombre de valeurs distinctes de chaque colonne ;
- les statistiques descriptives.

Les instructions Python `assert` servent de garde-fous. Si une hypothèse
essentielle n’est pas respectée, l’exécution s’arrête au lieu de produire
silencieusement des résultats non fiables.

### 4. Analyse de la cible

Le notebook décrit `cnt` avec le nombre d’observations, la moyenne, la médiane,
l’écart-type, le minimum, le maximum et l’asymétrie (`skew`).

Il calcule également un seuil supérieur de valeurs atypiques avec la règle :

```text
Q3 + 1,5 × IQR
```

Les observations supérieures à ce seuil sont comptées, mais elles ne sont pas
supprimées automatiquement. Une demande très élevée peut être réelle et utile au
modèle plutôt qu’erronée.

### 5. Tendances temporelles et météorologiques

Le notebook étudie :

- la distribution de la demande ;
- la demande moyenne selon l’heure ;
- la différence entre jours travaillés et non travaillés ;
- la demande moyenne selon le mois ;
- la demande selon la saison ;
- la demande selon la catégorie météorologique.

Ces graphiques décrivent des associations observées dans l’entraînement. Ils ne
démontrent pas une relation de causalité.

La figure combinée est enregistrée dans :

```text
results/figures/eda_train_patterns.png
```

### 6. Corrélation et multicolinéarité

Une matrice de corrélation de Pearson est calculée entre `temp`, `atemp`, `hum`,
`windspeed` et `cnt`, uniquement sur la période d’entraînement.

`temp` et `atemp` sont fortement corrélées et contiennent presque la même
information sur la température. Le modèle conserve `temp` et exclut `atemp` afin
de rendre les coefficients de la régression linéaire plus interprétables et moins
sensibles à la multicolinéarité.

La figure est enregistrée dans :

```text
results/figures/eda_train_correlations.png
```

Le nuage de points utilise au maximum 2 500 lignes avec `random_state=42`. Cela
améliore la lisibilité tout en garantissant le même échantillon à chaque
exécution.

### 7. Construction de X et y

Les vecteurs cibles sont :

```python
y_train = train_df["cnt"]
y_test = test_df["cnt"]
```

Les matrices de variables explicatives excluent :

- `cnt` : la cible elle-même ;
- `casual` et `registered` : les composants directs de la cible ;
- `instant` : l’identifiant brut ;
- `dteday` : la date brute ;
- `atemp` : retirée à cause de sa multicolinéarité avec `temp`.

Les mêmes colonnes explicatives sont utilisées pour l’entraînement et le test.

### 8. Classification des variables

Variables catégorielles :

```text
season, yr, mnth, hr, holiday, weekday, workingday, weathersit
```

Même si elles sont représentées par des nombres, ces colonnes codent des
catégories et non des mesures continues.

Variables numériques :

```text
temp, hum, windspeed
```

Le notebook vérifie que chaque variable d’entrée appartient exactement à l’un de
ces deux groupes.

### 9. Prétraitement sans fuite de données

Le `ColumnTransformer` applique un traitement adapté à chaque type de variable :

- `OneHotEncoder(drop="first", handle_unknown="ignore")` transforme les
  catégories en colonnes binaires. La première modalité est retirée pour éviter
  un ensemble d’indicateurs parfaitement redondants. Une catégorie inconnue dans
  le test ne provoque pas d’erreur.
- `StandardScaler()` centre et réduit les variables numériques à partir des
  statistiques apprises sur l’entraînement.

Le transformateur est placé dans un `Pipeline` avec `LinearRegression`.
L’appel à `fit` ajuste donc le prétraitement et la régression uniquement avec
`X_train`. L’appel à `predict` sur `X_test` réutilise les transformations apprises
sans les recalculer.

### 10. Entraînement du modèle et de la baseline

Le notebook entraîne :

```python
LinearRegression()
DummyRegressor(strategy="mean")
```

Les deux estimateurs apprennent uniquement à partir de la période
d’entraînement. Le modèle factice constitue une référence minimale ; il ne
représente pas un second modèle candidat.

### 11. Évaluation sur le test final

Le notebook produit les prédictions de test et calcule :

- MAE : erreur absolue moyenne, exprimée en locations horaires ;
- MSE : erreur quadratique moyenne ;
- RMSE : racine carrée de la MSE, exprimée en locations horaires ;
- R² : proportion de variance expliquée relativement à une prédiction constante.

Les métriques sont enregistrées dans :

```text
results/metrics/test_metrics.csv
```

Seules les valeurs issues d’une exécution complète et réussie doivent être
rapportées. Il ne faut jamais recopier les métriques d’une ancienne configuration
du modèle.

### 12. Diagnostics

La figure de diagnostic contient :

1. les valeurs réelles face aux valeurs prédites, avec la référence idéale
   `y = x` ;
2. la distribution des résidus, définis par `réel - prédit` ;
3. les résidus selon les prédictions, afin de détecter des erreurs systématiques
   ou une variance non constante.

Elle est enregistrée dans :

```text
results/figures/test_diagnostics_linear_regression.png
```

Le notebook affiche également le nombre de prédictions négatives. La régression
linéaire ordinaire n’impose aucune limite, elle peut donc produire une valeur
négative même si un nombre réel de locations ne peut pas l’être. Il s’agit d’une
limite connue du modèle.

### 13. Coefficients

Les coefficients appris sont associés aux noms des variables produites par le
`ColumnTransformer`, triés selon leur valeur absolue, affichés et enregistrés
dans :

```text
results/metrics/linear_regression_coefficients.csv
```

Un coefficient doit être interprété conditionnellement aux autres variables.
Pour une catégorie encodée, il représente une différence par rapport à la
modalité de référence retirée. Pour une variable numérique standardisée, il
représente une variation d’un écart-type et non une unité brute.

Un coefficient élevé ne prouve pas une relation causale.

## Fichiers générés

Une exécution réussie doit créer ou remplacer :

```text
results/
├── figures/
│   ├── eda_train_patterns.png
│   ├── eda_train_correlations.png
│   └── test_diagnostics_linear_regression.png
└── metrics/
    ├── test_metrics.csv
    └── linear_regression_coefficients.csv
```

Les fichiers bruts situés dans `src/data/` ne doivent jamais être modifiés.

## Exécution reproductible

Le projet utilise Python et Jupyter à travers `uv`. Depuis la racine du dépôt :

```powershell
uv sync
uv run jupyter nbconvert --to notebook --execute --inplace src/notebooks/eda.ipynb
```

La deuxième commande exécute toutes les cellules dans l’ordre, dans un noyau
propre, puis enregistre les sorties dans le notebook.

Après l’exécution, vérifier que :

- la commande se termine avec le code `0` ;
- aucune cellule ne contient de sortie d’erreur ;
- les deux CSV attendus existent et ne sont pas vides ;
- les trois figures attendues existent et ne sont pas vides ;
- `casual`, `registered`, `cnt`, `instant`, `dteday` et `atemp` sont absentes de
  la matrice de variables du modèle ;
- la période d’entraînement se termine avant la période de test ;
- le README rapporte uniquement les résultats de cette exécution précise.

## Règles de maintenance

- Conserver le découpage chronologique ; ne jamais utiliser un découpage
  aléatoire mélangé.
- Ajuster tous les prétraitements à travers le pipeline, uniquement sur les
  données d’entraînement.
- Ne jamais ajouter `casual` ou `registered` aux variables d’entrée.
- Ne pas consulter les performances du test pour prendre des décisions de
  sélection de variables.
- Conserver un `random_state` fixe pour toute opération aléatoire.
- Ne pas ajouter Ridge, Lasso, une classification ou un modèle sans rapport avec
  le projet, sauf changement explicite du périmètre.
- Après toute modification des variables ou du prétraitement, réexécuter le
  notebook entier et régénérer tous les résultats avant de modifier les
  conclusions documentées.

