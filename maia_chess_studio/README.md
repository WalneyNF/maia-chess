# Maia Chess Database & Training Studio (MVP Windows)

Primeira versão funcional em desenvolvimento: biblioteca PGN central SQLite, importação, deduplicação, filtros básicos combináveis, consulta de PGN, exportação JSONL e baseline neural experimental PyTorch.

## Requisitos
- Windows 10/11 x64
- Python 3.11 ou 3.12
- Conexão com internet somente para instalar dependências; o aplicativo roda localmente.
- Treinamento CPU. Não requer CUDA nem GPU.

## Instalação e execução
1. Extraia/clonar o repositório.
2. Entre em `maia_chess_studio`.
3. Execute `install_windows.bat`.
4. Execute `run_windows.bat`.
5. Importe arquivos PGN e use os filtros.

Endereço local: http://127.0.0.1:8765

## O que já funciona
- Um banco SQLite central em `data/maia_chess_studio.sqlite3`.
- Importação PGN incremental com contagem de partidas, duplicatas e erros.
- Metadados básicos: jogadores, ELO de brancas/pretas, resultado, data, evento, ECO, abertura.
- Filtros combináveis por jogador/cor, ELO separado por lado, ECO, resultado, evento, abertura e datas.
- Consulta do PGN completo de uma partida.
- Exportação das partidas filtradas para JSONL.
- Treinamento experimental inicial em PyTorch e gravação de checkpoint/metadados.

## Limitações explícitas desta versão
- O campo "jogadores" na tela é uma contagem provisória (nesta versão ainda não há catálogo normalizado preenchido).
- A pesquisa usa conjunção AND; grupos OR, filtros salvos e classificação local de aberturas ainda serão implementados.
- A importação preserva o PGN exportado pelo python-chess; comentários e variantes são mantidos, mas a normalização pode alterar formatação textual.
- A rede experimental é um baseline didático de imitação, não uma engine, não possui máscara de lances legais, não representa promoções como classes distintas e não produz pesos Maia/LC0.
- O pipeline Maia original não está habilitado nesta primeira entrega. A conversão para o formato binário de treinamento Maia/LC0 será uma etapa independente, validada contra as ferramentas originais.
- Ainda não é um substituto completo do ChessBase nem do Arena.

## Banco e integridade
SQLite usa WAL, foreign keys, índices nos campos de pesquisa e hash SHA-256 do PGN para ignorar reimportação idêntica. Faça cópias do arquivo de banco com o aplicativo fechado ou usando a API de backup SQLite.

## Próximas entregas
1. Catálogo de jogadores normalizado, múltiplas bibliotecas lógicas e filtros AND/OR com grupos.
2. Classificação ECO local, explorer de aberturas, tabuleiro interativo e análise.
3. Dataset snapshot, divisão treino/validação por partida e encoding legal de lances.
4. Pipeline Maia/LC0 separado e conversor compatível testado.
5. Painéis redimensionáveis, jobs de treinamento, métricas e comparação de modelos.

Crédito: Walney Moreira Klein - walneyk@hotmail.com
