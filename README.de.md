# AI RosterBench

Vergleichen Sie KI-Modelle und Arbeitsabläufe mit Agenten. Planen Sie ein
Experiment ohne Modellaufrufe. Die Teilnehmer und Ergebnisse im Beispiel
sind frei erfunden. Maßgeblich ist die englische Anleitung.

## Erste Schritte

Führen Sie die folgenden Befehle unter Linux mit Python 3.14 im
Projektverzeichnis aus.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install .
rosterbench capabilities state
rosterbench plan examples/factors.toml -q
```

Nach der Installation funktionieren die Beispiele offline ohne Zugangsdaten.
Der erste Befehl von AI RosterBench zeigt Ergebnisse für Aufgaben, die den
Zustand eines Systems verändern. Der zweite wählt sechs von 32 möglichen
Szenarien aus und deckt damit alle 40 Wertepaare der Faktoren ab.

![Sechs Szenarien decken alle Wertepaare ab](docs/plan.svg)

Diese Abdeckung sagt nichts über die Genauigkeit der Modelle aus.
Dokumentieren Sie zur Wiederholung die Konfiguration, die Fallauswahl
und die Bewertungskriterien. Behandeln Sie Eingaben, Antworten und
Protokolle vertraulich.

[Vollständige englische Anleitung](README.md) · [Mitwirken](CONTRIBUTING.md) · [Sicherheit](SECURITY.md)
