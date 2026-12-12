#!/usr/bin/env python3
"""Academia local de treinamento Kasparov para Windows/CPU.

Este é um experimento PyTorch independente do pipeline de pesos Maia/LC0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import training_lab

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = r"D:\engines\partidas\kasparov"
DEFAULT_PGN = ROOT / "data" / "pgn"
DATASET_DIR = ROOT / "datasets" / "kasparov"
MODEL_DIR = ROOT / "models"
RUNTIME_DIR = ROOT / "runtime"
STATUS_FILE = RUNTIME_DIR / "training_status.json"
MODEL_FILE = MODEL_DIR / "kasparov_policy.pt"
EXPERIMENT_DB = RUNTIME_DIR / "experiments.sqlite3"
TRAINING_PROCESS: subprocess.Popen | None = None
PROCESS_LOCK = threading.Lock()


def ensure_dirs() -> None:
    for path in (DEFAULT_PGN, DATASET_DIR, MODEL_DIR, RUNTIME_DIR):
        path.mkdir(parents=True, exist_ok=True)


def is_kasparov_player(name: str) -> bool:
    """Reconhece nomes PGN com Kasparov, sem depender da cor."""
    normalized = re.sub(r"[^a-z]", "", (name or "").lower())
    return "kasparov" in normalized


def pgn_files(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() == ".pgn":
        return [source]
    if not source.exists() or not source.is_dir():
        return []
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".pgn")


def game_identifier(path: Path, index: int, headers: Any) -> str:
    raw = "|".join([
        str(path.resolve()).lower(), str(index),
        headers.get("Date", ""), headers.get("Event", ""),
        headers.get("Round", ""), headers.get("White", ""),
        headers.get("Black", ""), headers.get("Result", ""),
    ])
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:20]


def inspect_collection(source: Path, collect_positions: bool = False) -> dict[str, Any]:
    files = pgn_files(source)
    total_games = kasparov_games = kasparov_positions = invalid_games = 0
    player_names: dict[str, int] = {}
    errors: list[str] = []
    for file_path in files:
        try:
            with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                index = 0
                while True:
                    try:
                        game = chess.pgn.read_game(handle)
                    except Exception as exc:
                        invalid_games += 1
                        errors.append(f"{file_path.name}: {exc}")
                        break
                    if game is None:
                        break
                    index += 1
                    total_games += 1
                    headers = game.headers
                    white, black = headers.get("White", ""), headers.get("Black", "")
                    for player in (white, black):
                        if player:
                            player_names[player] = player_names.get(player, 0) + 1
                    white_is = is_kasparov_player(white)
                    black_is = is_kasparov_player(black)
                    if white_is == black_is:
                        continue
                    kasparov_games += 1
                    if collect_positions:
                        board = game.board()
                        for move in game.mainline_moves():
                            if board.turn == (chess.WHITE if white_is else chess.BLACK):
                                kasparov_positions += 1
                            if move not in board.legal_moves:
                                invalid_games += 1
                                break
                            board.push(move)
                    else:
                        # Conta os lances do jogador sem gravar posições em memória.
                        board = game.board()
                        for move in game.mainline_moves():
                            if board.turn == (chess.WHITE if white_is else chess.BLACK):
                                kasparov_positions += 1
                            if move not in board.legal_moves:
                                invalid_games += 1
                                break
                            board.push(move)
        except OSError as exc:
            errors.append(f"{file_path}: {exc}")
    return {
        "source": str(source),
        "files": len(files),
        "games": total_games,
        "kasparov_games": kasparov_games,
        "kasparov_positions": kasparov_positions,
        "invalid_games": invalid_games,
        "players": sorted(player_names.items(), key=lambda item: (-item[1], item[0]))[:30],
        "errors": errors[:20],
    }


def split_for_game(game_id: str) -> str:
    bucket = int(hashlib.sha256(game_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def prepare_dataset(source: Path) -> dict[str, Any]:
    files = pgn_files(source)
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo .pgn encontrado em: {source}")
    ensure_dirs()
    outputs = {
        "train": DATASET_DIR / "train.jsonl",
        "validation": DATASET_DIR / "validation.jsonl",
        "test": DATASET_DIR / "test.jsonl",
    }
    counts = {key: {"positions": 0, "games": set()} for key in outputs}
    total_games = matched_games = 0
    invalid_games = 0
    handles = {key: path.open("w", encoding="utf-8", newline="\n") for key, path in outputs.items()}
    try:
        for file_path in files:
            with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                index = 0
                while True:
                    try:
                        game = chess.pgn.read_game(handle)
                    except Exception:
                        invalid_games += 1
                        break
                    if game is None:
                        break
                    index += 1
                    total_games += 1
                    headers = game.headers
                    white, black = headers.get("White", ""), headers.get("Black", "")
                    white_is, black_is = is_kasparov_player(white), is_kasparov_player(black)
                    if white_is == black_is:
                        continue
                    matched_games += 1
                    game_id = game_identifier(file_path, index, headers)
                    split = split_for_game(game_id)
                    board = game.board()
                    color = chess.WHITE if white_is else chess.BLACK
                    game_positions = 0
                    for ply, move in enumerate(game.mainline_moves(), start=1):
                        if move not in board.legal_moves:
                            invalid_games += 1
                            break
                        if board.turn == color:
                            record = {
                                "game_id": game_id,
                                "source_file": file_path.name,
                                "white": white,
                                "black": black,
                                "date": headers.get("Date", ""),
                                "event": headers.get("Event", ""),
                                "result": headers.get("Result", "*"),
                                "kasparov_color": "white" if color == chess.WHITE else "black",
                                "ply": ply,
                                "fen": board.fen(),
                                "uci": move.uci(),
                                "san": board.san(move),
                                "promotion": chess.piece_symbol(move.promotion) if move.promotion else None,
                            }
                            handles[split].write(json.dumps(record, ensure_ascii=False) + "\n")
                            counts[split]["positions"] += 1
                            counts[split]["games"].add(game_id)
                            game_positions += 1
                        board.push(move)
                    if game_positions == 0:
                        # Mantém registro de partidas identificadas, mesmo se sem lances válidos do jogador.
                        pass
    finally:
        for handle in handles.values():
            handle.close()
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(source),
        "files": len(files),
        "games_read": total_games,
        "kasparov_games": matched_games,
        "invalid_games": invalid_games,
        "split": {
            key: {"positions": value["positions"], "games": len(value["games"])}
            for key, value in counts.items()
        },
        "notes": [
            "A divisão é por partida, não por posição.",
            "Somente posições em que Kasparov está para jogar são incluídas.",
            "Este dataset JSONL é para o modelo experimental desta Academia, não para train_maia.py.",
        ],
    }
    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def board_to_tensor(position: str | chess.Board):
    import torch
    board = position if isinstance(position, chess.Board) else chess.Board(position)
    tensor = torch.zeros((18, 8, 8), dtype=torch.float32)
    for square, piece in board.piece_map().items():
        row, col = 7 - chess.square_rank(square), chess.square_file(square)
        color_offset = 0 if piece.color == chess.WHITE else 6
        tensor[color_offset + piece.piece_type - 1, row, col] = 1.0
    tensor[12, :, :] = 1.0 if board.turn == chess.WHITE else 0.0
    for idx, right in enumerate((chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8)):
        if board.castling_rights & right:
            tensor[13 + idx, :, :] = 1.0
    if board.ep_square is not None:
        row, col = 7 - chess.square_rank(board.ep_square), chess.square_file(board.ep_square)
        tensor[17, row, col] = 1.0
    return tensor


def move_index(uci: str) -> int:
    move = chess.Move.from_uci(uci)
    return move.from_square * 64 + move.to_square


def load_jsonl(path: Path):
    records = []
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def train_model(epochs: int = 20, batch_size: int = 64, threads: int = 2, learning_rate: float = 0.001) -> dict[str, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
    except ImportError as exc:
        raise RuntimeError("PyTorch não instalado. Execute install_windows.bat.") from exc

    train_records = load_jsonl(DATASET_DIR / "train.jsonl")
    val_records = load_jsonl(DATASET_DIR / "validation.jsonl")
    if not train_records:
        raise RuntimeError("Dataset de treino vazio. Execute prepare_dataset.bat primeiro.")
    if not val_records:
        print("AVISO: conjunto de validação vazio; usando uma amostra do treino apenas para monitoramento.")
        val_records = train_records[:max(1, min(len(train_records), 128))]
    torch.set_num_threads(max(1, threads))
    torch.manual_seed(42)

    class MoveDataset(Dataset):
        def __init__(self, rows):
            self.rows = rows
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, index):
            row = self.rows[index]
            board = chess.Board(row["fen"])
            legal_mask = torch.zeros(4096, dtype=torch.bool)
            for legal_move in board.legal_moves:
                legal_mask[move_index(legal_move.uci())] = True
            target = torch.tensor(move_index(row["uci"]), dtype=torch.long)
            if not bool(legal_mask[target]):
                raise ValueError(f"Lance alvo ilegal no dataset: {row['uci']} / {row['fen']}")
            return board_to_tensor(row["fen"]), target, legal_mask

    class ResidualBlock(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
            )
            self.relu = nn.ReLU(inplace=True)
        def forward(self, x):
            return self.relu(x + self.layers(x))

    class KasparovPolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(18, 32, 3, padding=1), nn.ReLU(inplace=True))
            self.body = nn.Sequential(ResidualBlock(32), ResidualBlock(32))
            self.policy = nn.Sequential(
                nn.Conv2d(32, 16, 1), nn.ReLU(inplace=True), nn.Flatten(),
                nn.Linear(16 * 64, 4096),
            )
        def forward(self, x):
            return self.policy(self.body(self.stem(x)))

    train_loader = DataLoader(MoveDataset(train_records), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(MoveDataset(val_records), batch_size=batch_size, shuffle=False, num_workers=0)
    model = KasparovPolicy().cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_loss = float("inf")
    best_epoch = None
    history = []
    ensure_dirs()
    experiment_config = {
        "architecture": "KasparovPolicyCNN-18x8x8",
        "input_channels": 18, "policy_size": 4096,
        "epochs": epochs, "batch_size": batch_size, "threads": threads,
        "learning_rate": learning_rate, "optimizer": "AdamW",
        "weight_decay": 1e-4, "loss": "CrossEntropyLoss",
        "seed": 42, "device": "CPU",
        "training_positions": len(train_records),
        "validation_positions": len(val_records),
    }
    experiment_id = training_lab.start_experiment(
        EXPERIMENT_DB, experiment_config, DATASET_DIR
    )
    status = {"state": "running", "epoch": 0, "epochs": epochs,
              "experiment_id": experiment_id,
              "message": "Iniciando treinamento CPU"}
    STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        loss_sum = correct = seen = 0
        for features, targets, legal_masks in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            # Normalize the policy only over legal moves in each position.
            logits = logits.masked_fill(~legal_masks, torch.finfo(logits.dtype).min)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(targets)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            seen += len(targets)
        train_loss = loss_sum / max(1, seen)
        train_accuracy = correct / max(1, seen)

        model.eval()
        val_loss_sum = val_correct = val_seen = 0
        with torch.no_grad():
            for features, targets, legal_masks in val_loader:
                logits = model(features)
                logits = logits.masked_fill(~legal_masks, torch.finfo(logits.dtype).min)
                loss = criterion(logits, targets)
                val_loss_sum += float(loss.item()) * len(targets)
                val_correct += int((logits.argmax(dim=1) == targets).sum().item())
                val_seen += len(targets)
        val_loss = val_loss_sum / max(1, val_seen)
        val_accuracy = val_correct / max(1, val_seen)
        row = {
            "epoch": epoch, "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_accuracy, 6),
            "validation_loss": round(val_loss, 6),
            "validation_accuracy": round(val_accuracy, 6),
        }
        history.append(row)
        elapsed = time.perf_counter() - epoch_started
        model_stats = training_lab.collect_model_stats(model)
        training_lab.record_epoch(
            EXPERIMENT_DB, experiment_id, row, elapsed,
            len(train_records) + len(val_records), learning_rate, model_stats
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_loss = val_loss
            best_epoch = epoch
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": "KasparovPolicyCNN-18x8x8",
                "input_channels": 18,
                "policy_size": 4096,
                "trained_on": "Kasparov-to-move positions",
                "best_validation_accuracy": best_accuracy,
                "best_validation_loss": best_loss,
                "experiment_id": experiment_id,
                "epoch": epoch,
                "training_rows": len(train_records),
                "validation_rows": len(val_records),
                "training_config": experiment_config,
            }, MODEL_FILE)
        status = {
            "state": "running", "epoch": epoch, "epochs": epochs,
            "latest": row, "best_validation_accuracy": best_accuracy,
            "best_validation_loss": best_loss, "best_epoch": best_epoch,
            "experiment_id": experiment_id,
            "diagnostics": training_lab.experiment_detail(EXPERIMENT_DB, experiment_id)["diagnostics"],
            "message": f"Época {epoch}/{epochs}",
        }
        STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    training_lab.finish_experiment(
        EXPERIMENT_DB, experiment_id, "completed", best_epoch,
        best_accuracy, best_loss, str(MODEL_FILE)
    )
    result = {
        "state": "completed", "experiment_id": experiment_id,
        "epochs": epochs, "history": history,
        "best_validation_accuracy": best_accuracy,
        "best_validation_loss": best_loss, "best_epoch": best_epoch,
        "experiment_config": experiment_config,
        "model": str(MODEL_FILE), "device": "CPU",
        "training_positions": len(train_records), "validation_positions": len(val_records),
    }
    (RUNTIME_DIR / "training_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    STATUS_FILE.write_text(json.dumps({
        "state": "completed", "epoch": epochs, "epochs": epochs,
        "best_validation_accuracy": best_accuracy,
        "best_validation_loss": best_loss, "best_epoch": best_epoch,
        "experiment_id": experiment_id,
        "model": str(MODEL_FILE), "message": "Treinamento concluído",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


HTML = r"""
<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Maia Chess · Academia Kasparov</title>
<style>
:root{--bg:#101019;--panel:#1a1a28;--panel2:#222236;--line:#38384e;--text:#eeeefa;--muted:#aaaac0;--purple:#9c83ff;--cyan:#66d9e8;--good:#70d6a1}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 15% 0,#272044 0,transparent 35%),var(--bg);color:var(--text);font:15px Segoe UI,Arial,sans-serif}
header{padding:26px max(24px,calc((100% - 1180px)/2));border-bottom:1px solid var(--line);background:#11111ddd}
h1{margin:0;font-size:25px;letter-spacing:.3px}header p{margin:7px 0 0;color:var(--muted)}
main{max-width:1180px;margin:24px auto;padding:0 20px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}
.card{background:linear-gradient(145deg,var(--panel),#171725);border:1px solid var(--line);border-radius:14px;padding:18px;box-shadow:0 12px 28px #0003}
.metric{font-size:30px;font-weight:700;color:var(--cyan);margin-top:7px}.label{color:var(--muted);font-size:13px}
h2{font-size:18px;margin:0 0 14px}.section{margin-top:16px}.field{display:flex;gap:10px;flex-wrap:wrap}
input{flex:1;min-width:280px;background:#10101a;border:1px solid var(--line);color:var(--text);padding:12px;border-radius:8px}
button{background:var(--purple);color:#171322;border:0;border-radius:8px;padding:11px 16px;font-weight:700;cursor:pointer}
button.secondary{background:var(--panel2);color:var(--text);border:1px solid var(--line)}button:disabled{opacity:.5;cursor:wait}
.actions{display:flex;gap:10px;flex-wrap:wrap}.status{padding:12px;background:#11111b;border:1px solid var(--line);border-radius:8px;color:var(--muted);white-space:pre-wrap}
.small{font-size:12px;color:var(--muted);line-height:1.6}.warning{border-left:3px solid #e7b65b;padding:10px 12px;background:#292316;color:#f1d9a4;border-radius:5px;margin-top:12px}
@media(max-width:800px){.grid{grid-template-columns:1fr 1fr}}@media(max-width:520px){.grid{grid-template-columns:1fr}}
</style></head>
<body>
<header><h1>♟ Maia Chess · Academia Kasparov</h1><p>Laboratório local de preparação de PGNs e treinamento neural em CPU</p></header>
<main>
<section class="card">
<h2>1. Coleção de partidas PGN</h2>
<div class="field"><input id="source" value="D:\engines\partidas\kasparov" aria-label="Pasta de PGN"><button onclick="analyze()">Analisar PGNs</button></div>
<p class="small">A pasta original é somente lida. O sistema procura arquivos .pgn também nas subpastas.</p>
</section>
<section class="grid section">
<div class="card"><div class="label">Arquivos PGN</div><div class="metric" id="files">—</div></div>
<div class="card"><div class="label">Partidas identificadas de Kasparov</div><div class="metric" id="games">—</div></div>
<div class="card"><div class="label">Posições de Kasparov extraíveis</div><div class="metric" id="positions">—</div></div>
</section>
<section class="card section">
<h2>2. Preparar conjunto de treinamento</h2>
<p>O filtro grava somente posições em que Kasparov está para jogar. A divisão é feita por partida: 80% treino, 10% validação e 10% teste.</p>
<div class="actions"><button onclick="prepare()">Preparar dataset Kasparov</button><button class="secondary" onclick="showManifest()">Ver manifesto</button></div>
</section>
<section class="card section">
<h2>3. Treinamento local (CPU)</h2>
<div class="actions"><button onclick="train()">Iniciar treinamento · 20 épocas</button><button class="secondary" onclick="status()">Atualizar status</button></div>
<div class="status section" id="status">Aguardando. Prepare o dataset antes de treinar.</div>
</section>

<section class="card section">
<h2>4. Advanced Neural Training Studio</h2>
<p class="small">Acompanhe os experimentos registrados no SQLite. Os gráficos usam métricas reais produzidas pelo treinamento.</p>
<div class="actions"><button class="secondary" onclick="refreshLab()">Atualizar laboratório</button><select id="experimentSelect" onchange="loadExperiment()" style="background:#10101a;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:10px;min-width:240px"><option value="">Selecione um experimento</option></select></div>
<div class="grid section">
<div class="card"><div class="label">Experimento</div><div class="metric" id="labId" style="font-size:18px">—</div></div>
<div class="card"><div class="label">Melhor época</div><div class="metric" id="labBest">—</div></div>
<div class="card"><div class="label">Parâmetros</div><div class="metric" id="labParams">—</div></div>
</div>
<div class="grid section">
<div class="card"><h2>Loss por época</h2><canvas id="lossChart" width="520" height="220" style="width:100%;height:220px"></canvas><div class="small">Treino menor é esperado. Validação crescente pode indicar sobreajuste.</div></div>
<div class="card"><h2>Acurácia por época</h2><canvas id="accuracyChart" width="520" height="220" style="width:100%;height:220px"></canvas><div class="small">Acurácia mede correspondência exata do lance previsto; não é Elo.</div></div>
</div>
<div class="grid section">
<div class="card"><h2>Diagnóstico automático</h2><div id="labDiagnosis" class="small">Selecione um experimento.</div></div>
<div class="card"><h2>Configuração reproduzível</h2><pre id="labConfig" class="small" style="white-space:pre-wrap;overflow-wrap:anywhere">—</pre></div>
</div>
<div class="card section"><h2>Anatomia da rede · estatísticas reais por camada</h2><div id="layerStats" class="small">Selecione um experimento para examinar os pesos e gradientes registrados.</div></div>
</section>
<section class="card section">
<h2>5. Aprenda o pipeline</h2>
<div class="small">
<b>PGN → filtro de jogador → FEN + lance UCI → tensores 18×8×8 → CNN → checkpoint PyTorch.</b><br>
O modelo aprende imitação de lances, não avaliação de posições nem Elo. O checkpoint gerado é experimental e não é compatível diretamente com LC0. O pipeline Maia original continua separado.
</div>
<div class="warning">O treinamento pode levar tempo dependendo da CPU e do número de posições. Feche esta janela somente depois de verificar o status no terminal.</div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);
async function analyze(){const source=$('source').value; $('status').textContent='Lendo e validando PGNs...';try{const r=await fetch('/api/analyze?source='+encodeURIComponent(source));const d=await r.json();if(!r.ok)throw Error(d.error);$('files').textContent=d.files;$('games').textContent=d.kasparov_games;$('positions').textContent=d.kasparov_positions;$('status').textContent='Análise concluída. Total de partidas: '+d.games+'\nPartidas Kasparov: '+d.kasparov_games+'\nPosições: '+d.kasparov_positions+'\nPGNs inválidos: '+d.invalid_games;}catch(e){$('status').textContent='Erro: '+e.message}}
async function prepare(){ $('status').textContent='Preparando os arquivos JSONL...';try{const r=await fetch('/api/prepare',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source:$('source').value})});const d=await r.json();if(!r.ok)throw Error(d.error);$('status').textContent=JSON.stringify(d,null,2); }catch(e){$('status').textContent='Erro: '+e.message}}
async function train(){try{const r=await fetch('/api/train',{method:'POST'});const d=await r.json();if(!r.ok)throw Error(d.error);$('status').textContent=d.message;setTimeout(status,1500)}catch(e){$('status').textContent='Erro: '+e.message}}
async function status(){try{const r=await fetch('/api/status');const d=await r.json();$('status').textContent=JSON.stringify(d,null,2)}catch(e){$('status').textContent=e.message}}
async function showManifest(){try{const r=await fetch('/api/manifest');const d=await r.json();$('status').textContent=JSON.stringify(d,null,2)}catch(e){$('status').textContent=e.message}}
function drawLines(canvasId, history, keys, labels, maxOverride){
 const canvas=$(canvasId),ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;
 ctx.clearRect(0,0,w,h);ctx.font='12px Segoe UI';ctx.fillStyle='#aaaac0';
 const vals=history.flatMap(p=>keys.map(k=>Number(p[k]||0))).filter(Number.isFinite);
 const max=maxOverride||Math.max(1,...vals)*1.12,min=Math.min(0,...vals);
 for(let i=0;i<=4;i++){const y=18+(h-48)*i/4;ctx.strokeStyle='#38384e';ctx.beginPath();ctx.moveTo(42,y);ctx.lineTo(w-12,y);ctx.stroke();ctx.fillText((max-(max-min)*i/4).toFixed(2),3,y+4)}
 history.forEach((p,i)=>{const x=42+(w-58)*(history.length<2?0:i/(history.length-1));ctx.fillText(String(p.epoch),x-4,h-10)});
 const strokes=['#9c83ff','#66d9e8','#70d6a1','#e7b65b'];
 keys.forEach((key,k)=>{ctx.strokeStyle=strokes[k%strokes.length];ctx.lineWidth=2;ctx.beginPath();history.forEach((p,i)=>{const x=42+(w-58)*(history.length<2?0:i/(history.length-1));const v=Number(p[key]||0);const y=18+(h-48)*(max-v)/(max-min||1);if(i===0)ctx.moveTo(x,y);else ctx.lineTo(x,y)});ctx.stroke();ctx.fillStyle=strokes[k%strokes.length];ctx.fillText(labels[k],48+k*150,12)});
}
async function refreshLab(){
 try{const r=await fetch('/api/experiments');const rows=await r.json();const sel=$('experimentSelect'),current=sel.value;sel.innerHTML='<option value="">Selecione um experimento</option>'+rows.map(x=>'<option value="'+x.id+'">'+x.id+' · '+x.state+'</option>').join('');if(current&&rows.some(x=>x.id===current))sel.value=current;else if(rows.length)sel.value=rows[0].id;if(sel.value)await loadExperiment();}catch(e){$('labDiagnosis').textContent='Não foi possível carregar: '+e.message}
}
async function loadExperiment(){
 const id=$('experimentSelect').value;if(!id)return;
 try{const r=await fetch('/api/experiment/'+encodeURIComponent(id));const d=await r.json();if(!r.ok)throw Error(d.error);
 const e=d.experiment,h=d.history;$('labId').textContent=e.id;$('labBest').textContent=e.best_epoch||'—';$('labParams').textContent=h.length?h[h.length-1].parameter_count.toLocaleString('pt-BR'):'—';
 drawLines('lossChart',h,['train_loss','validation_loss'],['Treino','Validação']);
 drawLines('accuracyChart',h,['train_accuracy','validation_accuracy'],['Treino','Validação'],1);
 $('labDiagnosis').innerHTML=d.diagnostics.map(x=>'<p><b>'+x.level.toUpperCase()+' · '+x.code+'</b><br>'+x.message+'</p>').join('');
 $('labConfig').textContent=JSON.stringify(e.config,null,2);
 const last=h[h.length-1];$('layerStats').innerHTML=last?last.layer_stats.map(x=>'<div style="border-bottom:1px solid var(--line);padding:9px 0"><b>'+x.name+'</b> · '+x.parameters.toLocaleString('pt-BR')+' parâmetros<br>Forma: '+x.shape.join(' × ')+'<br>Peso — média: '+x.weight.mean.toFixed(5)+' · desvio: '+x.weight.std.toFixed(5)+' · mínimo: '+x.weight.min.toFixed(5)+' · máximo: '+x.weight.max.toFixed(5)+'<br>Gradiente — '+(x.gradient?'média absoluta: '+x.gradient.abs_mean.toFixed(7)+' · máximo: '+Math.max(Math.abs(x.gradient.min),Math.abs(x.gradient.max)).toFixed(7):'não disponível')+'</div>').join(''):'Ainda não há estatísticas por camada.';
 }catch(e){$('labDiagnosis').textContent='Erro: '+e.message}
}
status();refreshLab();setInterval(()=>{status();refreshLab()},5000);
</script></body></html>
"""


def create_app():
    try:
        from flask import Flask, jsonify, request
    except ImportError as exc:
        raise RuntimeError("Flask não instalado. Execute install_windows.bat.") from exc
    app = Flask(__name__)

    @app.get("/")
    def index():
        from flask import Response
        return Response(HTML, mimetype="text/html; charset=utf-8")

    @app.get("/api/analyze")
    def api_analyze():
        source = Path(request.args.get("source") or DEFAULT_SOURCE).expanduser()
        result = inspect_collection(source)
        if result["files"] == 0:
            return jsonify({"error": f"Nenhum PGN encontrado em {source}"}), 404
        return jsonify(result)

    @app.post("/api/prepare")
    def api_prepare():
        source = Path((request.get_json(silent=True) or {}).get("source") or DEFAULT_SOURCE).expanduser()
        try:
            return jsonify(prepare_dataset(source))
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/train")
    def api_train():
        global TRAINING_PROCESS
        with PROCESS_LOCK:
            if TRAINING_PROCESS is not None and TRAINING_PROCESS.poll() is None:
                return jsonify({"error": "Já existe um treinamento em execução."}), 409
            if not (DATASET_DIR / "train.jsonl").exists():
                return jsonify({"error": "Prepare o dataset antes de treinar."}), 400
            log_path = RUNTIME_DIR / "training_console.log"
            ensure_dirs()
            log_handle = log_path.open("w", encoding="utf-8")
            TRAINING_PROCESS = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "train", "--epochs", "20", "--batch-size", "64", "--threads", "2"],
                cwd=str(ROOT), stdout=log_handle, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return jsonify({"message": f"Treinamento iniciado em CPU. PID: {TRAINING_PROCESS.pid}. Consulte Atualizar status."})

    @app.get("/api/status")
    def api_status():
        if STATUS_FILE.exists():
            try:
                return jsonify(json.loads(STATUS_FILE.read_text(encoding="utf-8")))
            except Exception:
                pass
        with PROCESS_LOCK:
            running = TRAINING_PROCESS is not None and TRAINING_PROCESS.poll() is None
        return jsonify({"state": "running" if running else "idle", "message": "Nenhum status de treinamento registrado."})

    @app.get("/api/experiments")
    def api_experiments():
        return jsonify(training_lab.list_experiments(EXPERIMENT_DB))

    @app.get("/api/compare")
    def api_compare():
        ids = [value for value in request.args.get("ids", "").split(",") if value]
        if not ids or len(ids) > 10:
            return jsonify({"error": "Informe de 1 a 10 IDs de experimento."}), 400
        return jsonify(training_lab.compare_experiments(EXPERIMENT_DB, ids))

    @app.get("/api/experiment/<experiment_id>")
    def api_experiment(experiment_id: str):
        detail = training_lab.experiment_detail(EXPERIMENT_DB, experiment_id)
        if detail is None:
            return jsonify({"error": "Experimento não encontrado."}), 404
        return jsonify(detail)

    @app.get("/api/metric-explanations/<metric>")
    def api_metric_explanation(metric: str):
        return jsonify(training_lab.explain_metric(metric))

    @app.get("/api/manifest")
    def api_manifest():
        path = DATASET_DIR / "manifest.json"
        if not path.exists():
            return jsonify({"error": "Manifesto ainda não existe. Prepare o dataset."}), 404
        return jsonify(json.loads(path.read_text(encoding="utf-8")))

    return app


def main() -> int:
    ensure_dirs()
    parser = argparse.ArgumentParser(description="Maia Chess Kasparov Training Academy")
    sub = parser.add_subparsers(dest="command", required=True)
    p_analyze = sub.add_parser("analyze", help="Analisa a coleção PGN")
    p_analyze.add_argument("--source", default=DEFAULT_SOURCE)
    p_prepare = sub.add_parser("prepare", help="Prepara dataset filtrado por jogador")
    p_prepare.add_argument("--source", default=DEFAULT_SOURCE)
    p_train = sub.add_parser("train", help="Treina modelo de política em CPU")
    p_train.add_argument("--epochs", type=int, default=20)
    p_train.add_argument("--batch-size", type=int, default=64)
    p_train.add_argument("--threads", type=int, default=2)
    p_train.add_argument("--learning-rate", type=float, default=0.001)
    p_serve = sub.add_parser("serve", help="Inicia a interface web local")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.command == "analyze":
        result = inspect_collection(Path(args.source).expanduser())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["files"] else 2
    if args.command == "prepare":
        result = prepare_dataset(Path(args.source).expanduser())
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "train":
        if args.epochs < 1 or args.batch_size < 1:
            parser.error("epochs e batch-size precisam ser positivos")
        result = train_model(args.epochs, args.batch_size, args.threads, args.learning_rate)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.command == "serve":
        app = create_app()
        print(f"Academia Kasparov disponível em http://{args.host}:{args.port}", flush=True)
        app.run(host=args.host, port=args.port, debug=False, threaded=True)
        return 0
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nOperação interrompida pelo usuário.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        raise SystemExit(1)
