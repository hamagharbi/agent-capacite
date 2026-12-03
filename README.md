# Agent hybride de planification de capacité

Projet 1 du module *Réseaux haut débit et applications* (RT4, INSAT, Université de Carthage).

L'agent prévoit la charge de chaque lien d'un réseau de transport avec des quantiles (DCRNN sur le graphe des arcs), calibre la borne supérieure par prédiction conforme adaptative (ACI), choisit les extensions de capacité et les reroutages par programmation linéaire en nombres entiers (PuLP + HiGHS), puis fait vérifier chaque décision par cinq règles métier qui peuvent revenir à une règle de marge fixe. L'évaluation rejoue les matrices de trafic réelles d'Abilene et de GÉANT (SNDlib).

Équipe : Mohamed Gharbi, Mohamed Ali Ayachi, Youssef Eladab, Alaa Ilahi, Akrem Bouslama, Mohamed Louay Bourkhis, Amine Brahim.

## Contenu du dépôt

```
configs/            configuration YAML d'une expérience (abilene.yaml, geant.yaml)
data/raw/           topologies SNDlib (les archives de matrices sont téléchargées par `prepare`)
src/capagent/       code de l'agent
  data/             import SNDlib, routage ECMP, charges par arc, scénarios
  forecast/         naïf saisonnier, Holt-Winters, SARIMA, LSTM, DCRNN
  uncertainty/      calibration conforme : split, CQR, ACI
  planning/         PLNE capacité + reroutage, glouton, marge fixe
  guard/            règles G1 à G5 et repli
  simulation/       rejeu de la demande et mesure des dépassements
  agent/            orchestrateur (boucle MAPE-K), journal DuckDB
  explain/          justificatifs par modèle de langage local (optionnel) + gabarit
  evaluation/       métriques, campagnes, frontière coût/risque, figures
tests/              tests unitaires et tests de contrat (pytest)
paper/              article (LaTeX) et ses tableaux générés (paper/tables/)
slides/             présentation et pitch (LaTeX Beamer, thème INSAT)
scripts/            tableaux LaTeX, README en Word, montage des vidéos
results/            tableaux CSV et figures produits par les commandes
videos/             vidéo d'installation et vidéo pitch
```

## 1. Prérequis

| Élément | Version testée | Remarque |
|---|---|---|
| Système | Windows 11, Linux ou macOS | |
| Python | 3.13 (3.11 minimum) | |
| Espace disque | 6 Go | données 300 Mo, prévisions mises en cache environ 4 Go |
| Mémoire | 8 Go | |
| Processeur graphique | non requis | tout tourne sur processeur |
| Git | 2.40 ou plus | |
| Docker | 24 ou plus | seulement pour l'installation par conteneur |
| LaTeX (MiKTeX ou TeX Live) | | seulement pour recompiler l'article et la présentation |
| Ollama | | seulement pour les justificatifs en langue naturelle |

## 2. Installation pas à pas

### 2.1 Récupérer le code

```bash
git clone https://github.com/hamagharbi/agent-capacite.git
cd agent-capacite
```

### 2.2 Créer l'environnement Python

Linux, macOS ou Git Bash :
```bash
python -m venv .venv
source .venv/bin/activate          # Git Bash sous Windows : source .venv/Scripts/activate
```
PowerShell :
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 2.3 Installer les dépendances

PyTorch est installé en version processeur (environ 200 Mo au lieu de 2,5 Go pour la version CUDA) :
```bash
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install -e .
```
La dernière commande installe le paquet `capagent` et la commande `capagent`. Sans elle, préfixer chaque commande par `PYTHONPATH=src` et utiliser `python -m capagent`.

### 2.4 Vérifier l'installation

```bash
python -m pytest
```
Résultat attendu : `25 passed`. Les tests couvrent l'import SNDlib, le routage, la calibration conforme, le PLNE, le garde-fou, le vérificateur des justificatifs et le contrat `ForecastBundle`.

## 3. Exécution pas à pas

Toutes les commandes se lancent depuis la racine du dépôt. `--dataset` vaut `abilene`, `geant` ou `all`.

### 3.1 Télécharger et préparer les données

```bash
capagent prepare --dataset all
```
Télécharge les archives SNDlib (Abilene 49 Mo, GÉANT 40 Mo) depuis le miroir `sndlib.put.poznan.pl`, nettoie les matrices, calcule la matrice de routage ECMP et les charges horaires par arc, et écrit `data/processed/<jeu>/`. La commande affiche le découpage chronologique et le facteur d'échelle. Si le téléchargement échoue, placer les archives à la main dans `data/raw/abilene.tgz` et `data/raw/geant.tgz` (adresses dans `configs/*.yaml`).

### 3.2 Entraîner les prévisionnistes

Les modèles entraînés pour l'article sont fournis dans `results/<jeu>/models/` : pour reproduire les résultats sans réentraîner, passer directement au 3.3 (les modèles statistiques, eux, se recalculent en quelques minutes avec `--models naive ets sarima`).

Exécution complète (cinq graines par modèle neuronal, modèles utilisés par les bras de l'article) :
```bash
capagent train --dataset abilene --models naive ets sarima dcrnn lstm dcrnn_nograph
capagent train --dataset geant --models naive ets sarima dcrnn lstm
```
Sur un ordinateur portable à 12 cœurs logiques, un DCRNN prend 13 à 15 minutes par graine sur Abilene et 20 à 25 minutes sur GÉANT ; l'ensemble demande environ six heures. Sans `--models`, la commande entraîne aussi la variante `dcrnn_nocal`, qu'aucun bras n'utilise. Les modèles sont écrits dans `results/<jeu>/models/` et les prévisions dans `results/<jeu>/forecasts/`.

Exécution rapide (modèles statistiques seulement, moins d'une minute) :
```bash
capagent train --dataset abilene --models naive ets sarima
```

### 3.3 Mesurer la qualité des prévisions et la calibration

```bash
capagent evaluate --dataset abilene
capagent evaluate --dataset geant
```
Produit `results/<jeu>/tables/forecast_summary.csv` (RMSE, MAPE, pinball par horizon) et `calibration_summary.csv` : couverture des méthodes brute, split, CQR et ACI, heure par heure (`kind=interval` et `upper`) et sur la pointe du cycle (`kind=peak`). Environ 15 minutes pour Abilene et 8 pour GÉANT.

### 3.4 Lancer les campagnes réseau

```bash
capagent campaign --dataset abilene     # 12 bras x 4 scénarios x 5 graines (environ 10 min)
capagent campaign --dataset geant       # 6 bras, test de généralisation (environ 3 min)
capagent frontier --dataset abilene     # frontière coût/risque
capagent overhead --dataset abilene     # temps de calcul de chaque module
```
Les durées supposent que `evaluate` a déjà mis en cache les prévisions des scénarios.
Chaque exécution est enregistrée dans `results/<jeu>/runs/` et dans la base `results/journal.duckdb` ; le résumé avec intervalles de confiance à 95 % est dans `results/<jeu>/tables/campaign.csv`. Options utiles : `--scenarios spike failure`, `--arms classic hybrid`, `--seeds 0 1`.

### 3.5 Produire les figures

```bash
capagent figures
python scripts/make_tables.py
```
La première commande écrit les figures dans `results/figures/` (PDF et PNG) ; la seconde écrit les tableaux LaTeX de l'article dans `paper/tables/`.

### 3.6 Démonstration d'un bras, cycle par cycle

```bash
capagent demo --dataset abilene --scenario failure --arm hybrid --seed 0 --explain
```
Affiche pour chaque jour du test le verdict du garde-fou, les modules ajoutés, les reroutages, le coût et les dépassements, suivis d'un justificatif. Scénarios : `nominal`, `spike`, `failure`, `matrix`. Bras (12) : `classic`, `ai_only`, `hybrid`, `hybrid_lstm`, `hybrid_sarima`, `hybrid_nograph`, `hybrid_nocalib`, `hybrid_cqr`, `hybrid_hourly`, `hybrid_noreroute`, `hybrid_noguard`, `oracle`. Après l'exécution rapide du 3.2, utiliser `--arm hybrid_sarima`.

### 3.7 Toute la chaîne en une commande

```bash
capagent all
```

## 4. Justificatifs par modèle de langage (optionnel)

```bash
# installer Ollama : https://ollama.com
ollama pull qwen2.5:1.5b
capagent demo --scenario spike --arm hybrid --explain --llm
capagent explain-eval --dataset abilene --n 40
```
Le modèle ne participe pas à la décision. Chaque texte est vérifié (nombres et noms d'arcs) avant affichage ; en cas d'échec ou d'absence d'Ollama, un gabarit déterministe prend le relais.

## 5. Installation par Docker

```bash
docker build -t capagent .
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" capagent prepare --dataset abilene
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" capagent train --dataset abilene --models naive ets sarima
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/results:/app/results" capagent demo --arm hybrid_sarima --explain
```
Avec le modèle de langage :
```bash
docker compose up -d ollama
docker compose exec ollama ollama pull qwen2.5:1.5b
docker compose run --rm agent demo --scenario spike --arm hybrid --explain --llm
```

## 6. Recompiler l'article et la présentation

```bash
cd paper  && pdflatex main.tex && pdflatex main.tex
cd ../slides && pdflatex presentation.tex && pdflatex presentation.tex
pdflatex pitch.tex && pdflatex pitch.tex
```
Les figures sont lues dans `results/figures/` et les tableaux dans `paper/tables/` : lancer `capagent figures` et `python scripts/make_tables.py` avant.

## 7. Régénérer les vidéos

Les vidéos utilisent la voix française de Windows (SAPI) et ffmpeg fourni par `imageio-ffmpeg` (`pip install imageio-ffmpeg pymupdf pillow`).
```bash
python scripts/video/install_video.py record-a   # clone propre, installation, tests, démo rapide
python scripts/video/install_video.py record-b   # fonctionnalités sur les résultats complets
python scripts/video/install_video.py build      # videos/installation_et_tests.mp4 (environ 4 min)
python scripts/video/pitch_video.py              # videos/pitch.mp4 (environ 2 min), après pitch.tex
```

## 8. Livrables

| Fichier | Contenu |
|---|---|
| `paper/main.pdf` | article (10 pages) |
| `slides/presentation.pdf` | présentation (18 diapositives) |
| `slides/pitch.pdf` | diapositives du pitch |
| `videos/installation_et_tests.mp4` | vidéo d'installation et de tests |
| `videos/pitch.mp4` | vidéo pitch |
| `README.md`, `README.docx` | ce guide, en Markdown et en Word |

## 9. Reproductibilité

- Graines fixées : 0 à 4 pour les modèles neuronaux, 0 pour la permutation du scénario matrice.
- Toute la configuration est dans `configs/*.yaml` ; un champ inconnu est refusé au chargement.
- Les blocs apprentissage, validation, calibration et test sont chronologiques et séparés par des zones tampon de 72 heures.
- Les versions des bibliothèques sont fixées dans `requirements.txt`.

## 10. Problèmes fréquents

| Symptôme | Cause et solution |
|---|---|
| `FileNotFoundError ... lancer d'abord la commande train` | Les prévisions nominales n'existent pas : lancer `capagent train`. |
| `[campaign] ... modele absent, ignore` | Le bras demande un modèle non entraîné : entraîner ce modèle ou choisir un autre bras avec `--arms`. |
| `No space left on device` | Les prévisions mises en cache occupent environ 4 Go ; supprimer `results/*/forecasts/<scénario>` pour les scénarios inutiles. |
| PuLP ne trouve pas HiGHS | `python -m pip install highspy` ; à défaut, le solveur CBC fourni avec PuLP est utilisé. |
| Justificatifs « gabarit » au lieu du modèle de langage | Ollama n'est pas lancé ou le modèle n'est pas téléchargé (section 4). |
