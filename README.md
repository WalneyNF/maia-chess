# Maia Chess — documentação em português

> Fork de estudo e desenvolvimento do projeto Maia Chess. Esta documentação explica a estrutura encontrada neste repositório e como preparar os ambientes de inferência e treinamento.
>
> **Atenção:** este repositório contém código Python para pesquisa, preparação de dados e treinamento de modelos. Ele não é, por si só, o código-fonte do executável Leela Chess Zero (`lc0`). Os arquivos de pesos Maia são carregados pelo LC0.

## 1. O que é o Maia?

Maia é uma família de redes neurais treinadas para modelar como pessoas jogam xadrez em diferentes níveis de habilidade. O modelo fornece uma distribuição de jogadas humanas prováveis; o LC0 funciona como o motor que carrega a rede e conversa com programas de xadrez pelo protocolo UCI.

O projeto original disponibiliza modelos direcionados a diferentes faixas de rating, incluindo 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800 e 1900.

**Importante:** o rating indicado é o nível-alvo dos dados/modelo, não uma garantia de que o motor terá exatamente aquele Elo em toda plataforma, controle de tempo ou conjunto de posições.

## 2. O que existe neste fork

A estrutura identificada no repositório inclui:

| Caminho | Finalidade |
|---|---|
| `move_prediction/` | Preparação de partidas e treinamento do modelo que prevê jogadas. |
| `move_prediction/maia_config.yaml` | Configuração de dataset, treinamento e arquitetura da rede. |
| `move_prediction/train_maia.py` | Pipeline TensorFlow para treinamento dos pesos Maia. |
| `move_prediction/pgn_to_trainingdata.sh` | Divide PGNs e chama ferramentas externas para gerar dados de treinamento. |
| `move_prediction/maia_chess_backend/` | Código auxiliar usado pelo pipeline Maia. |
| `blunder_prediction/` | Código relacionado à previsão de erros/blunders. |
| `requirements.txt` | Dependências Python declaradas pelo projeto. |
| `maia_env.yml` | Ambiente Conda histórico, com versões antigas de Python, TensorFlow, CUDA e outras bibliotecas. |

O arquivo de configuração presente no repositório chama-se **`maia_config.yaml`** (extensão `.yaml`), embora algumas instruções antigas mencionem `.yml`.

## 3. Inferência: jogar contra um Maia pronto

Para jogar contra um modelo já treinado, você não precisa treinar a rede. Precisa de:

1. Um executável LC0 compatível com seu sistema.
2. Um arquivo de pesos Maia, por exemplo `maia-1100.pb.gz`.
3. Um programa de xadrez que consiga iniciar engines UCI.

Exemplo de inicialização pelo terminal:

```bash
lc0 --weights=maia-1100.pb.gz
```

O README do projeto original descreve o uso de busca limitada a **um nó** (`go nodes 1`) para reproduzir a configuração de previsão de jogada usada pelos autores. Uma busca profunda convencional pode alterar o comportamento que se deseja observar no modelo Maia.

Exemplo de comando UCI enviado pelo GUI:

```text
uci
isready
ucinewgame
position startpos
go nodes 1
```

A aplicação deve aguardar `uciok`, `readyok` e, ao final da busca, `bestmove`. O caminho do arquivo de pesos deve ser configurado conforme a instalação local.

## 4. Preparar o ambiente de desenvolvimento

O ambiente fornecido pelo projeto é antigo: o arquivo `maia_env.yml` registra Python 3.7, TensorFlow 2.1, PyTorch 1.4 e dependências CUDA/cuDNN daquela época. Não misture esse ambiente com instalações modernas sem testar compatibilidade.

### 4.1. Opção recomendada para reproduzir o ambiente histórico

Use uma instalação Conda isolada e avalie o arquivo de ambiente:

```bash
conda env create -f maia_env.yml
conda activate maia
```

Esse arquivo foi criado para um ambiente Linux antigo e contém pacotes específicos de plataforma. A criação pode falhar em Windows ou em distribuições atuais. Nesse caso, use Linux/WSL2 e trate a instalação como uma reprodução histórica, não como uma instalação moderna garantida.

### 4.2. Instalação via pip

O `requirements.txt` declara:

- numpy
- python-chess
- pytz
- humanize
- tensorboard
- tensorflow
- protobuf
- tensorboardx
- seaborn
- matplotlib

A lista não fixa versões. Portanto, executar `pip install -r requirements.txt` em um Python atual **não garante** que as dependências antigas do treinamento funcionarão. Para reproduzir os resultados, comece pelo ambiente Conda histórico e registre as versões efetivamente instaladas.

## 5. Preparar partidas PGN para treinamento

O fluxo documentado usa ferramentas externas:

- **pgn-extract**: processa e divide os arquivos PGN.
- **trainingdata-tool**: converte partidas para os blocos de dados consumidos pelo treinamento.

O script `move_prediction/pgn_to_trainingdata.sh` recebe dois argumentos: o arquivo PGN de entrada e o diretório de saída.

Exemplo, executado em um shell Bash com as ferramentas no PATH:

```bash
bash move_prediction/pgn_to_trainingdata.sh partidas.pgn dados_maia
```

O script cria diretórios de blocos, treinamento e validação. Ele usa comandos e convenções de shell típicos de Linux. Não execute diretamente no CMD do Windows. Para Windows, prefira WSL2 ou adapte e teste o script em separado.

**Atenção aos dados:** partidas, licenças, origem, rating dos jogadores e critérios de filtragem influenciam o modelo. Não misture conjuntos sem documentar sua origem e os critérios usados.

## 6. Configurar e executar o treinamento Maia

Abra `move_prediction/maia_config.yaml`. Os caminhos de treinamento e validação começam como marcadores:

```yaml
dataset:
  input_train: 'PATH_TO_TRAINING_FILES'
  input_test: 'PATH_TO_VAL_FILES'
```

Substitua esses valores pelos caminhos/globs reais dos blocos gerados. O arquivo também controla parâmetros como:

- precisão (`precision`);
- tamanho do lote (`batch_size`);
- quantidade total de etapas (`total_steps`);
- frequência de checkpoints;
- tamanho do embaralhamento;
- taxa de aprendizado e seus limites;
- filtros e blocos residuais da rede.

O código de treinamento procura arquivos compactados `.gz` nos caminhos configurados e interrompe a execução se encontrar menos de 10 blocos. Isso é uma verificação mínima do script, não uma recomendação de tamanho suficiente para treinar um bom modelo.

Com o ambiente correto e os dados prontos, a chamada prevista pelo código é:

```bash
python move_prediction/train_maia.py move_prediction/maia_config.yaml
```

O treinamento é uma tarefa intensiva em CPU, memória, armazenamento e, conforme a configuração, GPU. O arquivo de configuração original usa lote 1024 e 400.000 etapas; não comece com esses valores em uma máquina limitada. Faça primeiro um teste controlado, com um conjunto pequeno e parâmetros reduzidos, antes de qualquer treinamento longo.

O código salva checkpoints e pesos na estrutura de saída sob `models/`. Confira os logs e os arquivos gerados antes de considerar o treinamento concluído.

## 7. Blunder Prediction

O diretório `blunder_prediction/` contém um fluxo separado para previsão de blunders, baseado em PyTorch. O script `blunder_prediction/train_model.py` recebe o caminho de um arquivo de configuração:

```bash
python blunder_prediction/train_model.py CAMINHO_DA_CONFIGURACAO
```

Esse fluxo não deve ser confundido com o treinamento dos pesos Maia para previsão de jogadas. Ele tem dependências, dados e configurações próprios; consulte os arquivos desse diretório antes de executá-lo.

## 8. É possível compilar pelo GitHub Actions?

É importante separar três tarefas diferentes:

| Tarefa | GitHub Actions |
|---|---|
| Verificar sintaxe Python, estrutura e arquivos | Sim, é uma boa utilização. |
| Executar testes automatizados pequenos | Sim, desde que existam testes e dependências compatíveis. |
| Reproduzir o treinamento completo Maia | Não é uma boa tarefa para CI comum: exige grandes datasets, muito tempo, recursos de hardware e dependências antigas. |
| Gerar o executável LC0 | Não a partir deste repositório: o LC0 é outro projeto e possui seu próprio processo de compilação. |

Na inspeção realizada, não foi localizado um diretório `.github/workflows/` neste fork. Portanto, não há um workflow de Actions identificado nesta revisão. É possível adicionar CI para verificações estáticas e testes pequenos, mas isso não deve ser anunciado como compilação do motor ou treinamento completo.

Os workflows do GitHub Actions são arquivos YAML armazenados em `.github/workflows/`. Os runners hospedados pelo GitHub oferecem ambientes Linux, Windows e macOS; cada execução começa em uma máquina virtual nova. Consulte a documentação oficial antes de configurar versões e ações: [Entender o GitHub Actions](https://docs.github.com/pt/actions/get-started/understand-github-actions).

## 9. Windows: caminho de trabalho sugerido

Para trabalhar no Windows sem alterar o ambiente que já executa seus modelos:

1. Mantenha os pesos Maia e o `lc0.exe` em uma pasta de execução separada.
2. Clone este repositório em outra pasta, destinada apenas aos fontes.
3. Use WSL2 para os scripts Bash e ferramentas externas, ou crie adaptações Windows testadas.
4. Comece pela inferência com pesos existentes; não é necessário treinar para jogar contra Maia.
5. Só depois prepare um ambiente Conda isolado para estudar treinamento.
6. Registre comandos, versões, logs, datasets e hashes dos pesos gerados.

## 10. Roteiro de estudo dos fontes

Sugestão de sequência:

1. Ler `move_prediction/maia_config.yaml` para entender os parâmetros.
2. Ler `move_prediction/train_maia.py` para acompanhar a entrada dos dados e o ciclo de treinamento.
3. Estudar `move_prediction/pgn_to_trainingdata.sh` e entender o formato intermediário.
4. Examinar os módulos de `move_prediction/maia_chess_backend/` chamados pelo treinamento.
5. Estudar separadamente `blunder_prediction/`.
6. Criar testes pequenos e reproduzíveis antes de modificar a arquitetura.
7. Comparar qualquer modelo novo com os pesos originais em um conjunto de posições que não tenha sido usado no treinamento.

## 11. Cuidados antes de distribuir modificações

O arquivo `LICENSE` deste repositório contém a **GNU General Public License versão 3 (GPL-3.0)**. Antes de redistribuir uma versão modificada, leia a licença completa, preserve os avisos de autoria e indique claramente as alterações realizadas. Verifique também as licenças e condições dos datasets, ferramentas externas e pesos que forem distribuídos junto com o projeto.

## 12. Referências

- [Este fork — WalneyNF/maia-chess](https://github.com/WalneyNF/maia-chess)
- [Projeto original — CSSLab/maia-chess](https://github.com/CSSLab/maia-chess)
- [LCZero — documentação e instalação](https://lczero.org/)
- [GitHub Actions — documentação](https://docs.github.com/pt/actions)

---

**Objetivo deste fork:** estudar, reproduzir e evoluir os métodos Maia com rastreabilidade. Preserve os modelos originais, faça experiências em configurações e diretórios separados e documente cada alteração.


## 13. Academia de Treinamento Kasparov (Windows / CPU)

Foi adicionado o laboratório independente `kasparov_academy/` para aprender, passo a passo, a preparar PGNs e treinar uma pequena rede de política de lances em CPU.

- Guia e instalação: [kasparov_academy/README.md](kasparov_academy/README.md)
- Instalador Windows: [install_windows.bat](kasparov_academy/install_windows.bat)
- Painel local: [run_academy.bat](kasparov_academy/run_academy.bat)

**Separação técnica:** a Academia filtra posições em que Kasparov está para jogar e treina um modelo experimental PyTorch próprio. O checkpoint produzido não é um peso Maia/LC0 e não substitui o pipeline TensorFlow original em `move_prediction/`. A experiência foi separada deliberadamente para não alterar a reprodução do Maia.
