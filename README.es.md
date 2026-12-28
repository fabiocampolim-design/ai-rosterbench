# AI RosterBench

Compara modelos de IA y flujos de trabajo de agentes. Planifica un
experimento sin llamar a ningún modelo. Los participantes y resultados
del ejemplo son ficticios. La guía en inglés es la referencia oficial.

## Primeros pasos

En Linux con Python 3.14, ejecuta estos comandos desde la raíz del proyecto.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install .
rosterbench capabilities state
rosterbench plan examples/factors.toml -q
```

Tras la instalación, los ejemplos funcionan sin conexión ni credenciales.
El primer comando de AI RosterBench muestra resultados en tareas que
modifican el estado de un sistema. El segundo elige seis de los 32
escenarios posibles y cubre los 40 pares de valores de los factores.

![Seis escenarios cubren todos los pares de valores](docs/plan.svg)

La cobertura del diseño no mide la precisión de los modelos. Para repetir
la evaluación, registra la configuración, la selección de casos y el
criterio de puntuación. Mantén los mensajes y los registros en privado.

[Guía completa en inglés](README.md) · [Contribuciones](CONTRIBUTING.md) · [Seguridad](SECURITY.md)
