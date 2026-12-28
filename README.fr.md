# AI RosterBench

Comparez des modèles d’IA et des méthodes de travail avec des agents.
Préparez une expérience sans appeler de modèle. Les participants et
les résultats de l’exemple sont fictifs. Le guide anglais fait foi.

## Prise en main

Sous Linux avec Python 3.14, exécutez ces commandes à la racine du projet.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install .
rosterbench capabilities state
rosterbench plan examples/factors.toml -q
```

Après installation, ces exemples fonctionnent hors ligne, sans identifiants.
La première commande AI RosterBench affiche les résultats de tâches qui
modifient l’état d’un système. La seconde choisit six scénarios parmi 32
pour couvrir les 40 paires de valeurs des facteurs.

![Six scénarios couvrent toutes les paires de valeurs](docs/plan.svg)

La couverture du plan ne mesure pas la précision des modèles. Pour
reproduire une évaluation, consignez la configuration, les cas retenus
et le barème. Gardez les messages et les journaux confidentiels.

[Guide complet en anglais](README.md) · [Contributions](CONTRIBUTING.md) · [Sécurité](SECURITY.md)
