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


## Advanced Neural Training Studio — primeira integração

A branch `feature/advanced-neural-training-studio` adiciona a primeira camada de instrumentação e análise experimental:

- Banco SQLite em `runtime/experiments.sqlite3`, separado dos PGNs e checkpoints.
- Identificador único por experimento.
- Registro da configuração: arquitetura, tamanho do lote, épocas, taxa de aprendizado, otimizador, weight decay, seed, CPU e quantidade de posições.
- Fingerprint SHA-256 do conteúdo completo do diretório do dataset (manifesto e divisões JSONL) para identificar exatamente os dados usados.
- Histórico por época: loss, acurácia, diferença treino/validação, learning rate, duração, velocidade, gradientes e estatísticas dos pesos.
- Estatísticas reais por parâmetro/camada: forma, quantidade, média, desvio-padrão, mínimo, máximo e gradiente.
- Diagnóstico heurístico de possível sobreajuste. O aviso é indicativo e não substitui avaliação estatística.
- Endpoints locais:
  - `GET /api/experiments`
  - `GET /api/experiment/<experiment_id>`
  - `GET /api/compare?ids=ID1,ID2`
  - `GET /api/metric-explanations/<metric>`
- Painel web com curvas de loss e acurácia, configuração registrada e estatísticas por camada.

### Onde ficam os registros

```
runtime/
  experiments.sqlite3
  training_status.json
  training_metrics.json
  training_console.log
models/
  kasparov_policy.pt
```

### Como visualizar

1. Atualize o repositório para a branch `feature/advanced-neural-training-studio`.
2. Execute `run_academy.bat`.
3. Abra `http://127.0.0.1:8765`.
4. Inicie um novo treinamento. Os experimentos novos serão registrados automaticamente.
5. Na seção **Advanced Neural Training Studio**, selecione o experimento para consultar gráficos e diagnósticos.

**Atenção:** os treinamentos iniciados antes desta atualização não possuem telemetria retroativa no SQLite. O histórico antigo em `runtime/training_metrics.json` continua preservado, mas só os novos experimentos terão estatísticas por camada e gradientes.

### Interpretação científica

- Acurácia é a proporção de previsões Top-1 exatas e não representa Elo.
- A perda de validação mede a qualidade probabilística em posições separadas, não a força de jogo.
- A diferença entre acurácia de treino e validação é um sinal de generalização, não uma prova isolada de overfitting.
- Estatísticas de pesos descrevem distribuições numéricas; não revelam sozinhas o significado semântico de cada neurônio.
- O conjunto de teste deve permanecer reservado para avaliação final e não ser usado para escolher hiperparâmetros.

### Limitações desta primeira integração

Esta entrega não implementa ainda Top-5, máscara de lances legais, avaliação de força por partidas, Grad-CAM, visualização 3D, edição de hiperparâmetros pela interface, retomada de checkpoint ou comparação visual lado a lado. Esses recursos devem ser implementados em etapas e validados com os dados reais. O pipeline atual continua sendo uma CNN de imitação de lances.

## Usar o checkpoint como jogador experimental (UCI)

O adaptador `kasparov_uci.py` reconstrói a CNN original e utiliza sua Policy Head para ordenar lances legais dentro de uma busca Negamax/Alpha-Beta. A busca e as opções UCI estão documentadas na seção **WMK Kasparov Academy Search — UCI profissional experimental**, no final deste README.

1. Preserve o checkpoint existente em `models\\kasparov_policy.pt`.
2. Execute `run_kasparov_uci.bat` ou cadastre o Python do ambiente virtual no Arena.
3. No Arena, use `.venv\\Scripts\\python.exe`, os parâmetros `-u kasparov_uci.py --weights models\\kasparov_policy.pt --threads 2` e a pasta `kasparov_academy` como diretório de trabalho.
4. Valide a instalação com `test_kasparov_uci.py` antes de iniciar partidas.

**Limitações:** a rede continua sendo uma Policy Head sem Value Head. A avaliação das folhas é heurística; portanto, o motor é experimental e sua força precisa ser medida em torneios controlados. O alvo neural atual codifica origem/destino e não distingue os tipos de promoção.

### Como melhorar cientificamente

- Aumentar a variedade e quantidade de partidas; preservar os PGNs originais.
- Manter a divisão por partida, nunca por posição individual da mesma partida.
- Preservar `test.jsonl` sem usá-lo para escolher hiperparâmetros.
- Medir Top-1, Top-3 e Top-5 considerando apenas lances legais.
- Codificar explicitamente as quatro promoções na próxima versão da política.
- Comparar checkpoints em partidas com cores alternadas e controles de tempo fixos.
- Só estimar Elo após torneio com amostra suficiente e condições controladas.

A acurácia mede imitação do lance anotado; não é Elo nem probabilidade de vitória. Este checkpoint é incompatível com os pesos `.pb.gz` do Maia/LC0.

### Avaliar o checkpoint sem contaminar o treino

Depois de preparar o dataset e treinar, execute `evaluate_policy.bat`. O script usa exclusivamente `datasets/kasparov/test.jsonl`, aplica máscara de lances legais e registra Top-1, Top-3, Top-5 e NLL em `runtime/evaluation_report.json`. O conjunto de teste deve permanecer reservado: não o use para escolher épocas ou hiperparâmetros. As métricas são de previsão de lances, não Elo.


### Máscara de lances legais no treinamento

Os novos experimentos agora aplicam uma máscara de legalidade antes da CrossEntropyLoss: logits de movimentos ilegais são excluídos da distribuição de cada posição. A acurácia registrada nos novos treinos passa a ser calculada entre os lances legais. Checkpoints anteriores continuam carregáveis, pois a arquitetura e os nomes dos parâmetros não mudaram; para obter o benefício da nova função de perda, inicie um novo experimento.


## WMK Kasparov Academy Search — UCI profissional experimental

A branch `feature/kasparov-uci-professional` preserva o checkpoint e o pipeline de treinamento existentes e evolui somente o adaptador UCI e a busca. Este motor pertence à Academia Kasparov; não é o LC0 e não carrega redes `.pb.gz`.

### Recursos implementados nesta etapa

- Iterative Deepening, Negamax e poda Alpha-Beta.
- Principal Variation Search (PVS) para reduzir a largura de busca após o primeiro lance.
- Quiescence Search para estender sequências táticas.
- Tabela de transposição com limite aproximado derivado de Hash.
- Ordenação por capturas, promoções, política neural, Killer Moves e History Heuristic.
- MultiPV na raiz, com avaliação de variantes independentes.
- Avaliação configurável: material, posicionamento, mobilidade, segurança do rei e estrutura de peões.
- Cache neural configurável e tabela Hash persistente entre buscas, limpa por `Clear Hash` ou `ucinewgame`.
- Seleção de checkpoint por `WeightsFile`, sem alterar os arquivos de treinamento.
- Suporte opcional a tablebases Syzygy de até 7 peças, quando os arquivos locais estão disponíveis.
- Estatísticas UCI por profundidade: score, nós, NPS, tempo, seldepth e PV.
- Controle de profundidade, tempo, nós, relógios e interrupção por `stop`.

### Opções UCI

| Opção | Padrão | Faixa / formato | Efeito |
|---|---:|---|---|
| Threads | 2 | 1–16 | Threads internas do PyTorch para inferência; não paraleliza Alpha-Beta |
| Hash | 64 MB | 1–2048 | Limite aproximado da tabela de transposição |
| Search Depth | 8 | 1–64 plies | Limite padrão de profundidade |
| Quiescence Depth | 6 | 0–16 | Extensão de busca tática |
| Use Neural Policy | true | true/false | Usa a CNN para ordenar movimentos |
| WeightsFile | checkpoint padrão | caminho local | Seleciona outro checkpoint compatível |
| Policy Cache Size | 1024 | 0–100000 | Máximo aproximado de posições em cache; 0 desativa |
| Clear Hash | — | botão | Limpa a tabela de transposição |
| Use Material Evaluation | true | true/false | Liga/desliga valores materiais |
| Use Positional Evaluation | true | true/false | Liga/desliga bônus posicionais e par de bispos |
| Use Mobility Evaluation | false | true/false | Inclui diferença de mobilidade legal |
| Use King Safety Evaluation | false | true/false | Penaliza ataques ao rei |
| Use Pawn Structure Evaluation | true | true/false | Considera peões dobrados, isolados e passados |
| Mobility Weight | 2 cp | 0–20 | Peso por diferença de mobilidade |
| King Safety Weight | 12 cp | 0–100 | Penalidade por atacante sobre o rei |
| Pawn Structure Weight | 10 cp | 0–50 | Peso das características da estrutura de peões |
| MultiPV | 1 | 1–20 | Número de variantes exibidas por profundidade |
| Move Overhead | 150 ms | 0–5000 | Reserva de tempo subtraída do orçamento calculado pelos relógios |
| Draw Score | 0 cp | -500 a 500 | Ajuste da avaliação de posições empatadas |
| SyzygyPath | vazio | caminho local | Diretório dos arquivos Syzygy; vazio desativa tablebases |

**Importante sobre Threads:** a busca da árvore continua single-thread. O parâmetro altera somente o número de threads internas do PyTorch. Não configure um número alto esperando paralelizar a busca.

**Importante sobre MultiPV:** cada variante da raiz é pesquisada separadamente para produzir pontuações comparáveis. Valores maiores aumentam significativamente o custo de busca. Comece com 1; use 2 ou 3 para análise.

**Importante sobre Syzygy:** o suporte depende dos arquivos de tablebase instalados localmente e do pacote `python-chess`. Posições sem cobertura disponível continuam usando a avaliação normal. Não há download automático.

### Configuração inicial recomendada no Arena 3.5

- Threads: 2
- Hash: 64
- Search Depth: 6
- Quiescence Depth: 4 ou 6
- Use Neural Policy: true
- MultiPV: 1
- Move Overhead: 150
- Draw Score: 0
- SyzygyPath: vazio, até configurar uma pasta real de tablebases

Cadastre o executável como o Python do ambiente virtual, não como `kasparov_uci.py` diretamente:

- **Programa:** `.venv\\Scripts\\python.exe`
- **Parâmetros:** `-u kasparov_uci.py --weights models\\kasparov_policy.pt --threads 2`
- **Diretório de trabalho:** pasta `kasparov_academy`
- **Protocolo:** UCI

O checkpoint `models/kasparov_policy.pt` continua no formato original `KasparovPolicyCNN-18x8x8`. Nenhum treinamento é necessário para usar a busca.

### Teste real com o checkpoint no Windows

Com o ambiente virtual instalado e o checkpoint existente, abra PowerShell na pasta `kasparov_academy` e execute:

```powershell
.\\.venv\\Scripts\\python.exe -m py_compile .\\kasparov_uci.py .\\test_kasparov_uci.py
.\\.venv\\Scripts\\python.exe .\\test_kasparov_uci.py
```

O teste inicia o processo UCI, verifica `uciok`, `readyok`, confirma as opções, carrega o checkpoint real, executa `go depth 2`, verifica duas variantes MultiPV e exige um `bestmove` legal. O teste pode levar alguns minutos na primeira carga do PyTorch.

Para depuração manual, inicie:

```powershell
.\\.venv\\Scripts\\python.exe -u .\\kasparov_uci.py --weights .\\models\\kasparov_policy.pt --threads 2
```

Depois envie, um por vez:

```text
uci
isready
setoption name MultiPV value 2
setoption name Search Depth value 4
position startpos
go depth 2
```

A busca deve terminar com `bestmove`. Se aparecer `info string Falha na busca:`, registre a mensagem completa.

### Limitações e validação pendente

- A CNN é somente uma Policy Head: ordena movimentos, mas não fornece avaliação de valor. As folhas são avaliadas por heurística.
- A codificação treinada representa origem/destino e não diferencia as quatro promoções na saída neural; a busca ainda considera os lances legais.
- A busca Alpha-Beta ainda não é paralela.
- O limite Hash é aproximado; a estrutura Python consome memória variável por entrada.
- O suporte Syzygy foi integrado, mas precisa ser testado com uma coleção real de tablebases no Windows.
- PVS, Killer Moves, History Heuristic e MultiPV precisam de partidas de regressão e torneios comparativos para avaliar impacto na força e no desempenho.
- Não há Value Head, WDL calibrado nem previsão confiável de lances restantes. Esses dados não são anunciados como opções UCI.
- Nenhum Elo é atribuído automaticamente. A força deve ser medida em torneios com cores alternadas, adversários conhecidos, controles de tempo iguais e amostra suficiente.

A busca pode melhorar a qualidade das decisões em relação à política de um único lance, mas isso não garante uma faixa de Elo. A acurácia do treinamento continua sendo uma métrica de imitação, não de força de jogo.
