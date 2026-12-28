# AI RosterBench

Compare modelos de IA e fluxos de trabalho de agentes. Planeje seu
experimento com participantes fictícios e resultados simulados, sem
fazer chamadas a modelos. O guia em inglês é a referência oficial.

## Primeiros passos

No Linux, com Python 3.14, execute na raiz do projeto.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install .
rosterbench capabilities state
rosterbench plan examples/factors.toml -q
```

Após a instalação, esses exemplos funcionam sem conexão e sem credenciais.
O primeiro comando do AI RosterBench mostra como os participantes se saíram
em tarefas que alteram o estado de um sistema. O segundo seleciona seis
dos 32 cenários possíveis para cobrir os 40 pares de valores dos fatores.

![Seis cenários cobrem todos os pares de valores](docs/plan.svg)

A cobertura do plano não indica a precisão dos modelos. Para reproduzir
uma avaliação, registre a configuração, os casos selecionados e a regra
de correção. Mantenha as entradas, as respostas e os registros em sigilo.

[Guia completo em inglês](README.md) · [Contribuições](CONTRIBUTING.md) · [Segurança](SECURITY.md)
