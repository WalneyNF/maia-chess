# Maia Chess — Kasparov Training Academy (Windows / CPU)

Academia local e educativa para preparar partidas PGN, selecionar **somente as posições em que Garry Kasparov está para jogar**, treinar um modelo experimental de política de lances em CPU e acompanhar o processo por uma interface web.

> **Importante:** este módulo é um laboratório independente de imitação de lances. O checkpoint `kasparov_policy.pt` é um modelo PyTorch próprio; **não é um arquivo de pesos Maia/Leela Chess Zero** e não pode ser carregado diretamente pelo LC0. O pipeline TensorFlow original do Maia permanece separado e inalterado. A compatibilidade com LC0 exigiria uma etapa adicional de conversão/treinamento no formato exato Leela.

## O que esta versão faz

- Lê PGNs em uma pasta (inclusive subpastas).
- Identifica partidas de Kasparov pelos cabeçalhos PGN.
- Extrai apenas decisões em que Kasparov é o lado a jogar.
- Mantém a partida inteira no mesmo conjunto (treino/validação/teste), evitando vazamento entre posições da mesma partida.
- Gera JSONL com FEN, UCI, SAN, resultado e metadados.
- Treina uma pequena CNN de política em PyTorch, exclusivamente em CPU.
- Salva o melhor checkpoint e métricas por época.
- Oferece painel web local e comandos BAT para cada etapa.

## Requisitos

- Windows 10/11 x64.
- Python 3.11 x64 recomendado (Python 3.10 também pode funcionar).
- Conexão com internet apenas para instalar dependências; depois, análise e treinamento são locais.
- Espaço livre recomendado: 2 GB ou mais para ambiente, dataset e checkpoints.
- CPU; GPU/CUDA não é utilizada.

## Instalação rápida

1. Copie/clique em `install_windows.bat`.
2. Coloque os PGNs em `data\pgn\` **ou** informe sua pasta existente no painel.
3. Execute `run_academy.bat`.
4. Abra `http://127.0.0.1:8765`.

O instalador cria `.venv` dentro desta pasta e instala a versão CPU do PyTorch. Não altera o Python global.

## Seus PGNs atuais

Para a coleção já organizada neste computador, o caminho inicial configurado no painel é:

```
D:\engines\partidas\kasparov
```

Também é possível informar outro caminho. O programa não move, renomeia nem modifica os PGNs originais.

## Fluxo por BAT

- `install_windows.bat`: cria ambiente virtual e instala dependências CPU.
- `analyze_pgn.bat`: valida e conta partidas/decisões de Kasparov.
- `prepare_dataset.bat`: gera os conjuntos train/validation/test.
- `train_kasparov.bat`: inicia o treinamento local.
- `run_academy.bat`: inicia a Academia Web.

Os BATs aceitam um caminho de PGN como primeiro argumento. Exemplo:

```bat
analyze_pgn.bat "D:\engines\partidas\kasparov"
prepare_dataset.bat "D:\engines\partidas\kasparov"
train_kasparov.bat
```

## Fluxo por linha de comando

Abra o Prompt de Comando nesta pasta:

```bat
.venv\Scripts\activate
python academy.py analyze --source "D:\engines\partidas\kasparov"
python academy.py prepare --source "D:\engines\partidas\kasparov"
python academy.py train --epochs 20 --batch-size 64
python academy.py serve
```

## Estrutura de dados

```
kasparov_academy/
  academy.py
  requirements.txt
  install_windows.bat
  run_academy.bat
  analyze_pgn.bat
  prepare_dataset.bat
  train_kasparov.bat
  data/pgn/                 # coloque PGNs aqui, se desejar
  datasets/kasparov/        # gerado automaticamente
    train.jsonl
    validation.jsonl
    test.jsonl
    manifest.json
  models/                   # checkpoints gerados
  runtime/                  # estado e métricas
```

## Como funciona o filtro de jogador

Para cada partida, o sistema procura "Kasparov" nos campos `White` e `Black`. Depois percorre a partida em ordem:
- se é a vez de Kasparov, grava a posição anterior ao lance e o lance jogado;
- se é a vez do adversário, não grava aquela decisão;
- aplica o lance e continua.

Partidas sem cabeçalhos identificáveis não entram no conjunto. Se algum PGN usar um nome incomum, adicione o nome ao cabeçalho `White` ou `Black` ou adapte a função `is_kasparov_player` em `academy.py`.

## Separação dos dados

A divisão é feita por partida, de forma determinística (80% treino, 10% validação, 10% teste). Assim, posições da mesma partida nunca aparecem em mais de um conjunto. Com poucas partidas, um dos conjuntos pode ficar pequeno ou vazio; o manifesto mostra as quantidades reais.

## O que o modelo aprende — e o que não aprende

A rede aprende a imitar a escolha de lance de Kasparov nas posições extraídas. Não aprende automaticamente avaliação posicional, força de grande mestre ou estilo completo. O resultado depende da qualidade, variedade e quantidade dos PGNs. Cerca de 500 partidas são um excelente conjunto didático inicial, mas são pequenos em comparação com os milhões de jogos usados para treinar Maia.

A métrica de acurácia mede a proporção de posições em que a rede prevê o lance anotado. **Não é Elo.** Não compare diretamente essa acurácia com a força de um motor de xadrez.

## Privacidade e execução

O servidor escuta por padrão apenas em `127.0.0.1`; não publica seus PGNs na internet. O treinamento é local e usa CPU. Não coloque partidas com dados privados em pastas sincronizadas/publicadas sem revisar sua origem e licença.

## Relação com o Maia original

Este módulo não substitui nem modifica `move_prediction/train_maia.py`, que utiliza o formato de chunks do pipeline original. O pipeline original continua disponível para reproduzir Maia; a Academia Kasparov é um experimento separado e explicitamente identificado.

## Licença

Este módulo é adicionado ao fork sob a licença GPL-3.0 já presente no repositório. Consulte o arquivo LICENSE na raiz.


### Limitações explícitas da primeira versão

- O alvo da política representa origem/destino (64 × 64). Em promoções, o tipo da peça promovida ainda não é uma classe separada; portanto esta versão não deve ser usada como jogador completo.
- Ainda não há adaptador UCI, máscara de lances legais, análise de partidas nem integração com Arena/WMK Chess Studio.
- A interface acompanha preparação e treinamento; não transforma o checkpoint em engine pronta para jogar.
- A primeira execução real em Windows com os PGNs do usuário é a etapa de validação prática. O repositório contém os arquivos completos, mas o treinamento ainda não foi executado neste ambiente.
