# Maia Chess — Academia Neural de Xadrez (Windows / CPU)

Laboratório local para importar coleções PGN, aplicar filtros opcionais, preparar datasets e treinar uma rede experimental de previsão de lances.

> **Importante:** este módulo é independente do pipeline original Maia/LC0. O checkpoint PyTorch gerado aqui não é um arquivo de pesos Maia/LC0 e ainda não é, por si só, uma engine UCI competitiva.

## Instalação

1. Execute `install_windows.bat` uma única vez (ou quando precisar reparar o ambiente).
2. Execute `menu_academia.bat` para abrir o menu de operações.
3. Ou execute `run_academy.bat` para abrir diretamente o painel web em `http://127.0.0.1:8765`.

O ambiente virtual fica em `.venv`; a instalação do PyTorch é CPU-only.

## Importação de partidas

No painel web:

1. Clique em **Escolher pasta** e selecione a pasta dos PGNs.
2. Clique em **Analisar coleção** para conferir arquivos, partidas, posições e jogadores.
3. Deixe os filtros avançados vazios para importar todas as partidas válidas.
4. Opcionalmente filtre por nomes de jogadores, resultado, ano inicial/final e quantidade mínima de meio-lances.
5. Clique em **Importar partidas e preparar dataset**.

A busca inclui subpastas. Também é possível informar o caminho de um único arquivo PGN. Os PGNs originais são somente lidos e nunca são apagados ou modificados.

As posições são geradas para o lado que está para jogar, tanto brancas quanto pretas. A divisão treino/validação/teste é feita por partida (80% / 10% / 10%), evitando que posições da mesma partida vazem entre conjuntos.

## BATs de operação

Todos estes arquivos ficam nesta pasta:

| Arquivo | Função |
|---|---|
| `menu_academia.bat` | Menu central com as operações principais |
| `atualizar.bat` | Troca para a branch da Academia e executa pull seguro (`--ff-only`) |
| `compilar.bat` | Verifica a sintaxe Python de `academy.py` com `py_compile` |
| `treinar.bat` | Treina a rede usando o dataset já preparado |
| `run_academy.bat` | Inicia a interface web |
| `install_windows.bat` | Cria/repara o ambiente virtual e instala dependências |
| `analyze_pgn.bat` | Análise PGN por linha de comando |
| `prepare_dataset.bat` | Preparação do dataset por linha de comando |

### Uso rápido

- **Atualizar:** dê duplo clique em `atualizar.bat`.
- **Compilar/verificar:** dê duplo clique em `compilar.bat`.
- **Treinar:** prepare primeiro o dataset no painel e dê duplo clique em `treinar.bat`.
- **Tudo em um menu:** dê duplo clique em `menu_academia.bat`.

O BAT de treinamento aceita parâmetros opcionais:

```bat
treinar.bat 30 64 2
```

Significa 30 épocas, batch size 64 e 2 threads de CPU. Sem parâmetros, usa 20 épocas, batch size 64 e 2 threads.

## Pastas geradas

```text
kasparov_academy/
  academy.py
  .venv/
  data/pgn/                  PGNs locais opcionais
  datasets/kasparov/
    train.jsonl
    validation.jsonl
    test.jsonl
    manifest.json
  models/                    Checkpoints independentes por treinamento
  runtime/                   Status, métricas e logs
```

O reset da interface remove os datasets preparados e os dados de runtime. Os PGNs originais são preservados. Os checkpoints só são removidos se a opção específica de apagar modelos for marcada.

## Interpretação do treinamento

A rede aprende imitação de lances nas posições importadas. A acurácia de validação mede a proporção de lances previstos corretamente; **não é Elo** e não representa força de jogo. O checkpoint experimental ainda precisa de máscara de lances legais, tratamento correto de promoções, busca e integração UCI para se tornar um motor de xadrez utilizável.

## Privacidade

A interface web escuta por padrão somente em `127.0.0.1`. A análise e o treinamento são locais. Os PGNs originais não são enviados para serviços externos.

## Licença

Este módulo acompanha a licença GPL-3.0 do repositório. Consulte o arquivo LICENSE na raiz.
