#!/usr/bin/env python3
"""Academia local de treinamento Kasparov para Windows/CPU.

Este é um experimento PyTorch independente do pipeline de pesos Maia/LC0.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = r"D:\engines\partidas\kasparov"
DEFAULT_PGN = ROOT / "data" / "pgn"
DATASET_DIR = ROOT / "datasets" / "kasparov"
MODEL_DIR = ROOT / "models"
RUNTIME_DIR = ROOT / "runtime"
STATUS_FILE = RUNTIME_DIR / "training_status.json"
OPERATION_STATUS_FILE = RUNTIME_DIR / "operation_status.json"
ANALYSIS_STATUS_FILE = RUNTIME_DIR / "analysis_status.json"
OPERATION_LOCK = threading.Lock()
PREPARE_THREAD: threading.Thread | None = None
ANALYSIS_LOCK = threading.Lock()
ANALYSIS_THREAD: threading.Thread | None = None


def write_operation_status(data: dict[str, Any] | None = None, **kwargs: Any) -> None:
    data = {**(data or {}), **kwargs}
    ensure_dirs()
    current = {}
    if OPERATION_STATUS_FILE.exists():
        try:
            current = json.loads(OPERATION_STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            current = {}
    current.update(data)
    current["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    temporary = OPERATION_STATUS_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OPERATION_STATUS_FILE)
MODEL_FILE = MODEL_DIR / "kasparov_policy.pt"  # legado; novos experimentos usam arquivos próprios
TRAINING_PROCESS: subprocess.Popen | None = None
PROCESS_LOCK = threading.Lock()


def ensure_dirs() -> None:
    for path in (DEFAULT_PGN, DATASET_DIR, MODEL_DIR, RUNTIME_DIR):
        path.mkdir(parents=True, exist_ok=True)


def pgn_files(source: Path) -> list[Path]:
    if source.is_file() and source.suffix.lower() == ".pgn":
        return [source]
    if not source.exists() or not source.is_dir():
        return []
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() == ".pgn")


# ÚNICO leitor de partidas PGN: usado pelo Leitor bruto, pela análise e pela
# preparação do dataset. A contagem não depende de filtros nem do parser SAN.
def iter_raw_pgn_records(handle):
    """Leitor textual único: separa partidas por cabeçalho [Event] sem usar SAN."""
    event_re = re.compile(r'^\\s*\\[Event\\b', re.IGNORECASE)
    tag_re = re.compile(r'^\\s*\\[(\\w+)\\s+"(.*)"\\]\\s*$')
    current_lines: list[str] = []
    headers: dict[str, str] = {}

    def emit():
        if not current_lines:
            return None
        return "".join(current_lines), dict(headers)

    for line in handle:
        if event_re.match(line):
            previous = emit()
            if previous is not None:
                yield previous
            current_lines = [line]
            headers = {}
            match = tag_re.match(line.rstrip("\\r\\n"))
            if match:
                headers[match.group(1).casefold()] = match.group(2)
            continue

        if not current_lines:
            # Ignora comentários/texto anterior ao primeiro cabeçalho [Event].
            continue

        current_lines.append(line)
        match = tag_re.match(line.rstrip("\\r\\n"))
        if match:
            headers[match.group(1).casefold()] = match.group(2)

    previous = emit()
    if previous is not None:
        yield previous

def recover_next_pgn_game(handle, read_start: int | None = None) -> bool:
    """Localiza a próxima partida sem descartar um cabeçalho válido.

    python-chess pode consumir linhas em branco e retornar None antes de
    encontrar o próximo cabeçalho. Nesse caso, o primeiro [Event] encontrado
    é a próxima partida e NÃO deve ser pulado.
    """
    read_end = handle.tell()
    consumed_nothing = read_start is not None and read_end == read_start

    first_event = True
    while True:
        position = handle.tell()
        line = handle.readline()
        if not line:
            return False
        if re.match(r'^\s*\[Event\s+"', line, re.IGNORECASE):
            # Só pula o mesmo cabeçalho quando o parser não avançou nenhum
            # byte; se avançou (mesmo apenas espaços), este é o próximo jogo.
            if first_event and consumed_nothing:
                first_event = False
                continue
            handle.seek(position)
            return True
        first_event = False


def game_identifier(path: Path, index: int, headers: Any) -> str:
    raw = "|".join([
        str(path.resolve()).lower(), str(index),
        headers.get("Date", ""), headers.get("Event", ""),
        headers.get("Round", ""), headers.get("White", ""),
        headers.get("Black", ""), headers.get("Result", ""),
    ])
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:20]


def normalize_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    filters = filters or {}
    players = filters.get("players", [])
    if isinstance(players, str):
        players = [p.strip() for p in players.split(",") if p.strip()]
    return {
        "players": [str(p).strip().casefold() for p in players if str(p).strip()],
        "player_side": str(filters.get("player_side", "either")).lower(),
        "player_logic": str(filters.get("player_logic", "any")).lower(),
        "result": str(filters.get("result", "any")),
        "date_from": str(filters.get("date_from", "")).strip(),
        "date_to": str(filters.get("date_to", "")).strip(),
        "min_plies": max(0, int(filters.get("min_plies", 0) or 0)),
    }


def game_matches(headers: Any, filters: dict[str, Any] | None, ply_count: int | None = None) -> bool:
    f = normalize_filters(filters)
    white, black = headers.get("White", ""), headers.get("Black", "")
    if f["players"]:
        white_name, black_name = white.strip().casefold(), black.strip().casefold()
        side = f["player_side"]
        if side == "white":
            matches = [name == white_name for name in f["players"]]
        elif side == "black":
            matches = [name == black_name for name in f["players"]]
        else:
            opponents = {white_name, black_name}
            matches = [name in opponents for name in f["players"]]
        if f["player_logic"] == "all":
            if not all(matches):
                return False
        elif not any(matches):
            return False
    result = headers.get("Result", "*")
    if f["result"] != "any" and result != f["result"]:
        return False
    date = headers.get("Date", "")
    year = date[:4] if date[:4].isdigit() else ""
    year_from = f["date_from"][:4] if f["date_from"] else ""
    year_to = f["date_to"][:4] if f["date_to"] else ""
    if year and year_from.isdigit() and year < year_from:
        return False
    if year and year_to.isdigit() and year > year_to:
        return False
    if ply_count is not None and ply_count < f["min_plies"]:
        return False
    return True


def inspect_collection(source: Path, filters: dict[str, Any] | None = None, progress=None) -> dict[str, Any]:
    """Analisa todas as partidas delimitadas por [Event], sem filtros."""
    files = pgn_files(source)
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo .pgn encontrado em: {source}")
    total_bytes = max(1, sum(max(0, p.stat().st_size) for p in files))
    bytes_before = 0
    total_games = matched_games = positions = invalid_games = 0
    player_stats: dict[str, dict[str, int]] = {}
    results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0, "*": 0, "other": 0}
    years: dict[str, int] = {}
    openings: dict[str, dict[str, Any]] = {}
    terminations: dict[str, int] = {}
    lengths: list[int] = []
    errors: list[str] = []
    longest_games: list[dict[str, Any]] = []
    started = time.time()

    def emit(file_number: int, file_path: Path, offset: int = 0):
        if progress:
            progress({"state": "running", "phase": "games",
                      "percent": round(min(99.0, (bytes_before + max(0, offset)) / total_bytes * 100), 1),
                      "file_number": file_number, "files_total": len(files),
                      "current_file": file_path.name, "games_read": total_games,
                      "games_matched": matched_games, "positions": positions,
                      "invalid_games": invalid_games,
                      "message": f"Analisando {file_path.name}: {total_games:,} partidas lidas",
                      "elapsed_seconds": round(time.time() - started, 1)})

    for file_number, file_path in enumerate(files, start=1):
        try:
            file_size = max(0, file_path.stat().st_size)
            with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                for raw_game in iter_pgn_game_texts(handle):
                    total_games += 1
                    matched_games += 1  # A análise não aplica filtros.
                    try:
                        game = chess.pgn.read_game(io.StringIO(raw_game))
                    except Exception as exc:
                        invalid_games += 1
                        if len(errors) < 20:
                            errors.append(f"{file_path.name}: partida {total_games}: {exc}")
                        continue
                    if game is None:
                        invalid_games += 1
                        if len(errors) < 20:
                            errors.append(f"{file_path.name}: partida {total_games}: cabeçalho/PGN não reconhecido")
                        continue
                    headers = game.headers
                    if getattr(game, "errors", None):
                        invalid_games += 1
                        if len(errors) < 20:
                            errors.append(f"{file_path.name}: partida {total_games}: {game.errors[0]}")
                    result = headers.get("Result", "*")
                    results[result if result in ("1-0", "0-1", "1/2-1/2", "*") else "other"] += 1
                    date = headers.get("Date", "")
                    year = date[:4] if len(date) >= 4 and date[:4].isdigit() else "Desconhecido"
                    years[year] = years.get(year, 0) + 1
                    termination = headers.get("Termination", "Não informado")
                    terminations[termination] = terminations.get(termination, 0) + 1
                    white = headers.get("White", "").strip() or "Desconhecido"
                    black = headers.get("Black", "").strip() or "Desconhecido"
                    for player in (white, black):
                        player_stats.setdefault(player, {"played": 0, "wins": 0, "draws": 0, "losses": 0})["played"] += 1
                    if result == "1-0":
                        player_stats[white]["wins"] += 1
                        player_stats[black]["losses"] += 1
                    elif result == "0-1":
                        player_stats[black]["wins"] += 1
                        player_stats[white]["losses"] += 1
                    elif result == "1/2-1/2":
                        player_stats[white]["draws"] += 1
                        player_stats[black]["draws"] += 1
                    eco = headers.get("ECO", "").strip() or "Sem ECO"
                    opening_name = headers.get("Opening", "").strip() or "Abertura não identificada"
                    key = f"{eco} — {opening_name}"
                    opening = openings.setdefault(key, {"eco": eco, "name": opening_name, "games": 0, "white_wins": 0, "black_wins": 0, "draws": 0})
                    opening["games"] += 1
                    if result == "1-0": opening["white_wins"] += 1
                    elif result == "0-1": opening["black_wins"] += 1
                    elif result == "1/2-1/2": opening["draws"] += 1
                    board = game.board()
                    ply_count = 0
                    illegal_line = False
                    for move in game.mainline_moves():
                        if move not in board.legal_moves:
                            illegal_line = True
                            break
                        board.push(move)
                        ply_count += 1
                    if illegal_line:
                        invalid_games += 1
                        if len(errors) < 20:
                            errors.append(f"{file_path.name}: partida {total_games} contém sequência de lances ilegal")
                        continue
                    lengths.append(ply_count)
                    positions += ply_count
                    if ply_count:
                        longest_games.append({"white": white, "black": black, "result": result, "date": date, "plies": ply_count, "event": headers.get("Event", "")})
                        longest_games.sort(key=lambda row: row["plies"], reverse=True)
                        del longest_games[10:]
                    if total_games % 25 == 0:
                        try: offset = handle.tell()
                        except (OSError, ValueError): offset = 0
                        emit(file_number, file_path, offset)
            bytes_before += file_size
        except OSError as exc:
            errors.append(f"{file_path}: {exc}")

    result_data = {
        "source": str(source), "files": len(files), "games": total_games,
        "matched_games": matched_games, "positions": positions, "invalid_games": invalid_games,
        "players": [{"name": name, **stats} for name, stats in sorted(player_stats.items(), key=lambda item: (-item[1]["played"], item[0]))],
        "results": results,
        "years": [{"year": year, "games": count} for year, count in sorted(years.items())],
        "openings": sorted(openings.values(), key=lambda row: (-row["games"], row["eco"], row["name"]))[:30],
        "terminations": [{"name": name, "games": count} for name, count in sorted(terminations.items(), key=lambda item: -item[1])[:15]],
        "average_plies": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "min_plies": min(lengths) if lengths else 0, "max_plies": max(lengths) if lengths else 0,
        "longest_games": longest_games, "errors": errors[:20],
        "elapsed_seconds": round(time.time() - started, 1),
    }
    if progress:
        progress({"state": "completed", "phase": "completed", "percent": 100,
                  "file_number": len(files), "files_total": len(files), "games_read": total_games,
                  "games_matched": matched_games, "positions": positions, "invalid_games": invalid_games,
                  "elapsed_seconds": result_data["elapsed_seconds"], "message": "Análise estatística concluída.",
                  "result": result_data})
    return result_data


def split_for_game(game_id: str) -> str:
    bucket = int(hashlib.sha256(game_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def prepare_dataset(source: Path, filters: dict[str, Any] | None = None, progress=None) -> dict[str, Any]:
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
    total_games = matched_games = invalid_games = 0
    handles = {key: path.open("w", encoding="utf-8", newline="\n") for key, path in outputs.items()}
    started = time.time()
    total_bytes = max(1, sum(p.stat().st_size for p in files))
    bytes_before = 0
    try:
        for file_number, file_path in enumerate(files, start=1):
            if progress:
                progress({"state":"running","phase":"file","percent":round((file_number-1)/len(files)*100,1),"current_file":file_path.name,"file_number":file_number,"files_total":len(files),"games_read":total_games,"games_imported":matched_games,"positions":sum(v["positions"] for v in counts.values()),"message":f"Lendo arquivo {file_number}/{len(files)}: {file_path.name}"})
            file_size = max(1, file_path.stat().st_size)
            with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                for raw_game in iter_pgn_game_texts(handle):
                    index += 1
                    total_games += 1
                    try:
                        game = chess.pgn.read_game(io.StringIO(raw_game))
                    except Exception as exc:
                        invalid_games += 1
                        write_operation_status({"phase":"recovering","current_file":file_path.name,"message":f"Partida {index} não pôde ser interpretada: {exc}"})
                        continue
                    if game is None:
                        invalid_games += 1
                        continue
                    if getattr(game, "errors", None):
                        invalid_games += 1
                        write_operation_status({"phase":"recovering","current_file":file_path.name,"message":f"Partida {index} contém erro de notação; ignorada no dataset."})
                        continue
                    headers = game.headers
                    moves = list(game.mainline_moves())
                    validation_board = game.board()
                    illegal_line = False
                    for candidate in moves:
                        if candidate not in validation_board.legal_moves:
                            illegal_line = True
                            break
                        validation_board.push(candidate)
                    if illegal_line:
                        invalid_games += 1
                        continue
                    matched_games += 1
                    if progress and (total_games % 10 == 0):
                        percent = round(min(99.0, (bytes_before + min(file_size, handle.tell())) / total_bytes * 100), 1)
                        progress({"state":"running","phase":"games","percent":percent,"current_file":file_path.name,"file_number":file_number,"files_total":len(files),"games_read":total_games,"games_imported":matched_games,"positions":sum(v["positions"] for v in counts.values()),"message":f"Lendo {file_path.name}: {total_games} partidas analisadas, {matched_games} aceitas"})
                    game_id = game_identifier(file_path, index, headers)
                    split = split_for_game(game_id)
                    board = game.board()
                    for ply, move in enumerate(moves, start=1):
                        if move not in board.legal_moves:
                            raise RuntimeError("Validação interna inconsistente: lance ilegal após pré-validação")
                        record = {
                            "game_id": game_id, "source_file": str(file_path),
                            "white": headers.get("White", ""), "black": headers.get("Black", ""),
                            "date": headers.get("Date", ""), "event": headers.get("Event", ""),
                            "result": headers.get("Result", "*"),
                            "side_to_move": "white" if board.turn == chess.WHITE else "black",
                            "ply": ply, "fen": board.fen(), "uci": move.uci(),
                            "san": board.san(move),
                            "promotion": chess.piece_symbol(move.promotion) if move.promotion else None,
                        }
                        handles[split].write(json.dumps(record, ensure_ascii=False) + "\\n")
                        counts[split]["positions"] += 1
                        counts[split]["games"].add(game_id)
                        board.push(move)
                        if progress and sum(v["positions"] for v in counts.values()) % 5000 == 0:
                            percent = round(min(99.0, (bytes_before + min(file_size, handle.tell())) / total_bytes * 100), 1)
                            progress({"state":"running","phase":"positions","percent":percent,"current_file":file_path.name,"file_number":file_number,"files_total":len(files),"games_read":total_games,"games_imported":matched_games,"positions":sum(v["positions"] for v in counts.values()),"message":"Gerando posições e gravando dataset"})
            bytes_before += file_size
    finally:
        for handle in handles.values():
            handle.close()
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(source), "files": len(files),
        "games_read": total_games, "games_imported": matched_games,
        "filters": {"applied": False, "description": "Nenhum filtro aplicado; todas as partidas PGN válidas foram incluídas."},
        "invalid_games": invalid_games,
        "split": {
            key: {"positions": value["positions"], "games": len(value["games"])}
            for key, value in counts.items()
        },
        "notes": [
            "Todos os arquivos PGN encontrados e todas as partidas válidas são importados, sem filtros.",
            "Cada posição é associada ao lado que deve jogar; ambos os lados são incluídos.",
            "A divisão treino/validação/teste é feita por partida para evitar vazamento entre conjuntos.",
        ],
    }
    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["elapsed_seconds"] = round(time.time() - started, 1)
    if progress:
        progress({"state":"completed","phase":"completed","percent":100,"files_total":len(files),"file_number":len(files),"games_read":total_games,"games_imported":matched_games,"positions":sum(v["positions"] for v in counts.values()),"message":"Dataset gerado e manifesto salvo."})
    return manifest

def board_to_tensor(fen: str):
    import torch
    board = chess.Board(fen)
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
            return board_to_tensor(row["fen"]), torch.tensor(move_index(row["uci"]), dtype=torch.long)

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
    history = []
    ensure_dirs()
    experiment_stamp = time.strftime("%Y%m%d_%H%M%S")
    model_file = MODEL_DIR / f"kasparov_policy_exp_{experiment_stamp}.pt"
    status = {"state": "running", "epoch": 0, "epochs": epochs, "message": "Iniciando treinamento CPU"}
    STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    total_train_batches = len(train_loader)
    total_val_batches = len(val_loader)
    training_started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = correct = seen = 0
        for batch_number, (features, targets) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(targets)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            seen += len(targets)
            if batch_number == 1 or batch_number % 10 == 0 or batch_number == total_train_batches:
                elapsed = time.time() - training_started
                completed_batches = (epoch - 1) * total_train_batches + batch_number
                total_batches = epochs * total_train_batches
                STATUS_FILE.write_text(json.dumps({"state":"running","phase":"train","epoch":epoch,"epochs":epochs,"batch":batch_number,"batches":total_train_batches,"overall_percent":round(completed_batches/max(1,total_batches)*100,1),"train_loss":round(loss_sum/max(1,seen),6),"train_accuracy":round(correct/max(1,seen),6),"training_positions":len(train_records),"validation_positions":len(val_records),"elapsed_seconds":round(elapsed,1),"message":f"Época {epoch}/{epochs} · lote {batch_number}/{total_train_batches}"},ensure_ascii=False,indent=2),encoding="utf-8")
        train_loss = loss_sum / max(1, seen)
        train_accuracy = correct / max(1, seen)

        model.eval()
        val_loss_sum = val_correct = val_seen = 0
        with torch.no_grad():
            for val_batch_number, (features, targets) in enumerate(val_loader, start=1):
                logits = model(features)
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
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": "KasparovPolicyCNN-18x8x8",
                "input_channels": 18,
                "policy_size": 4096,
                "trained_on": "PGN selected collection; both sides to move",
                "best_validation_accuracy": best_accuracy,
                "epoch": epoch,
                "training_rows": len(train_records),
                "validation_rows": len(val_records),
            }, model_file)
        status = {
            "state": "running", "phase":"validation", "epoch": epoch, "epochs": epochs,
            "latest": row, "best_validation_accuracy": best_accuracy,
            "overall_percent":round(epoch/max(1,epochs)*100,1),
            "elapsed_seconds":round(time.time()-training_started,1),
            "message": f"Validação da época {epoch}/{epochs} concluída",
        }
        STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    result = {
        "state": "completed", "epochs": epochs, "history": history,
        "best_validation_accuracy": best_accuracy,
        "model": str(model_file), "device": "CPU",
        "training_positions": len(train_records), "validation_positions": len(val_records),
    }
    (RUNTIME_DIR / "training_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    STATUS_FILE.write_text(json.dumps({
        "state": "completed", "epoch": epochs, "epochs": epochs,
        "best_validation_accuracy": best_accuracy,
        "model": str(model_file), "message": "Treinamento concluído",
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
<h2>1. Importar coleção de partidas PGN</h2>
<div class="field"><input id="source" value="D:\engines\partidas" aria-label="Pasta ou arquivo PGN"><button class="secondary" onclick="browse()">Escolher pasta</button><button onclick="analyze()">Analisar coleção</button></div>
<p class="small">Escolha uma pasta. A Academia procura todos os arquivos .pgn nela e em todas as subpastas. Também aceita o caminho de um único arquivo .pgn. Os arquivos originais não são modificados.</p>
</section>
<section class="grid section">
<div class="card"><div class="label">Arquivos PGN encontrados</div><div class="metric" id="files">—</div></div>
<div class="card"><div class="label">Partidas encontradas</div><div class="metric" id="games">—</div></div>
<div class="card"><div class="label">Posições / lances importáveis</div><div class="metric" id="positions">—</div></div>
</section>
<section class="card section" id="analise">
<h2>Análise estatística da coleção</h2>
<div class="status" id="analysisStatus">Aguardando análise. Esta etapa apenas lê os PGNs e não interfere no treinamento.</div>
<div style="height:10px;background:#10101a;border:1px solid var(--line);border-radius:20px;overflow:hidden;margin:10px 0"><div id="analysisBar" style="height:100%;width:0;background:linear-gradient(90deg,var(--purple),var(--cyan));transition:width .25s"></div></div>
<div class="small" id="analysisProgress">Nenhuma análise em andamento.</div>
<div class="grid section">
<div class="card"><div class="label">Média de meio-lances por partida</div><div class="metric" id="avgPlies">—</div></div>
<div class="card"><div class="label">Partida mais longa (meio-lances)</div><div class="metric" id="maxPlies">—</div></div>
<div class="card"><div class="label">Partidas inválidas</div><div class="metric" id="invalidGames">—</div></div>
</div>
<div class="section"><h3>Resultados</h3><div class="status" id="analysisResults">Ainda não analisado.</div></div>
<div class="section"><h3>Aberturas mais frequentes</h3><div class="status" id="analysisOpenings">Ainda não analisado.</div></div>
<div class="section"><h3>Jogadores mais presentes</h3><div class="status" id="analysisPlayers">Ainda não analisado.</div></div>
<div class="section"><h3>Distribuição por ano</h3><div class="status" id="analysisYears">Ainda não analisado.</div></div>
<div class="section"><h3>Partidas mais longas</h3><div class="status" id="analysisLongest">Ainda não analisado.</div></div>
</section>
<section class="card section">
<h2>Progresso da operação</h2>
<div class="status" id="operationStatus">Aguardando uma operação.</div>
<div style="height:12px;background:#10101a;border:1px solid var(--line);border-radius:20px;overflow:hidden;margin-top:10px"><div id="operationBar" style="height:100%;width:0;background:linear-gradient(90deg,var(--purple),var(--cyan));transition:width .25s"></div></div>
<div class="small" id="operationDetails">Nenhuma operação em andamento.</div>
</section>
<section class="card section">
<h2>3. Gerenciador de redes</h2>
<p>As redes treinadas aparecem aqui. Cada novo treinamento gera um checkpoint separado; a rede anterior não é sobrescrita.</p>
<div class="actions"><button class="secondary" onclick="loadModels()">Atualizar lista de redes</button></div>
<div class="status section" id="models">Carregando redes...</div>
</section>
<section class="card section">
<h2>4. Treinamento de uma rede nova</h2>
<div class="actions"><button onclick="train()">Criar rede do zero e treinar · 20 épocas</button><button class="secondary" onclick="status()">Atualizar status</button></div>
<div class="status section" id="status">Aguardando. Prepare o dataset antes de treinar.</div>
<div style="height:12px;background:#10101a;border:1px solid var(--line);border-radius:20px;overflow:hidden;margin-top:10px"><div id="trainingBar" style="height:100%;width:0;background:linear-gradient(90deg,var(--purple),var(--cyan));transition:width .25s"></div></div>
</section>
<section class="card section">
<h2>5. Parar treinamento e apagar experimento</h2>
<p>Interrompe imediatamente o treinamento em execução e remove datasets, métricas, logs, estados e todos os checkpoints da pasta de modelos, inclusive arquivos incompletos. Os PGNs originais e os arquivos do programa são preservados.</p>
<div class="warning">Esta ação é definitiva. Todos os modelos existentes serão excluídos, inclusive os treinados anteriormente.</div>
<div class="actions section"><button style="background:#b94a62;color:white" onclick="purgeEverything()">CANCELAR TREINAMENTO E APAGAR TUDO</button></div>
<div class="status section" id="purgeStatus">Nenhuma limpeza executada.</div>
</section>
<section class="card section">
<h2>6. Limpeza seletiva de experimento</h2>
<p>Limpa os datasets preparados, manifesto, métricas e estado do treinamento. Os PGNs originais nunca são apagados.</p>
<label class="small"><input type="checkbox" id="deleteModels" style="min-width:0;flex:0"> Também apagar todos os checkpoints de redes (incluindo a rede antiga)</label>
<div class="actions section"><button class="secondary" onclick="resetExperiment()">Limpar experimento para começar novamente</button></div>
<div class="small">A exclusão dos modelos exige marcar a opção e confirmar. Sem marcar, os pesos existentes são preservados.</div>
</section>
<section class="card section">
<h2>7. Aprenda o pipeline</h2>
<div class="small">
<b>PGN completo → validação de lances → FEN + lance UCI → tensores 18×8×8 → CNN → checkpoint PyTorch.</b><br>
O modelo aprende imitação de lances, não avaliação de posições nem Elo. O checkpoint gerado é experimental e não é compatível diretamente com LC0. O pipeline Maia original continua separado.
</div>
<div class="warning">O treinamento pode levar tempo dependendo da CPU e do número de posições. Feche esta janela somente depois de verificar o status no terminal.</div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);
const SOURCE_KEY='kasparov_pgn_source';
const savedSource=localStorage.getItem(SOURCE_KEY);if(savedSource)$('source').value=savedSource;
function filters(){return {players:Array.from($('players').selectedOptions).map(o=>o.value),player_side:$('playerSide').value,player_logic:$('playerLogic').value,result:$('result').value,date_from:$('dateFrom').value,date_to:$('dateTo').value,min_plies:Number($('minPlies').value||0)}}
function clearFilters(){Array.from($('players').options).forEach(o=>o.selected=false);$('playerSearch').value='';filterPlayerOptions();$('playerSide').value='either';$('playerLogic').value='any';$('result').value='any';$('dateFrom').value='';$('dateTo').value='';$('minPlies').value='0'}
function filterPlayerOptions(){const q=$('playerSearch').value.trim().toLocaleLowerCase();Array.from($('players').options).forEach(o=>{o.hidden=!!q&&!o.text.toLocaleLowerCase().includes(q)})}
async function loadPlayers(){const box=$('players');$('playerCount').textContent='Lendo nomes dos jogadores nos PGNs...';try{const r=await fetch('/api/players',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source:$('source').value})});const d=await r.json();if(!r.ok)throw Error(d.error);const selected=new Set(Array.from(box.selectedOptions).map(o=>o.value));box.innerHTML='';d.players.forEach(p=>{const o=document.createElement('option');o.value=p.name;o.textContent=p.name+' ('+p.games+')';o.selected=selected.has(p.name);box.appendChild(o)});filterPlayerOptions();$('playerCount').textContent=d.players.length+' jogadores encontrados. Selecione um ou vários.'}catch(e){$('playerCount').textContent='Erro ao carregar jogadores: '+e.message}}
async function browse(){try{const r=await fetch('/api/browse',{method:'POST'});const d=await r.json();if(!r.ok)throw Error(d.error);if(d.path){$('source').value=d.path;localStorage.setItem(SOURCE_KEY,d.path)}}catch(e){$('status').textContent='Não foi possível abrir o seletor: '+e.message}}
async function analyze(){const source=$('source').value.trim();localStorage.setItem(SOURCE_KEY,source);$('analysisStatus').textContent='Solicitando análise estatística em: '+source+'...';$('analysisBar').style.width='0%';try{const r=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source})});const d=await r.json();if(!r.ok)throw Error(d.error);$('analysisStatus').textContent=d.message||'Análise iniciada.';pollAnalysis()}catch(e){$('analysisStatus').textContent='Erro: '+e.message}}
async function pollAnalysis(){try{const r=await fetch('/api/analyze-status');const d=await r.json();$('analysisStatus').textContent=d.message||d.state;$('analysisBar').style.width=(d.percent||0)+'%';$('analysisProgress').textContent='Arquivo '+(d.file_number||0)+'/'+(d.files_total||0)+' · Partidas lidas: '+(d.games_read||0)+' · Inválidas: '+(d.invalid_games||0)+' · '+(d.percent||0)+'% · '+(d.elapsed_seconds||0)+'s';if(d.state==='running')setTimeout(pollAnalysis,700);else if(d.state==='completed'&&d.result)renderAnalysis(d.result);else if(d.state==='error')$('analysisStatus').textContent='Falha: '+d.error}catch(e){$('analysisStatus').textContent='Erro ao consultar progresso: '+e.message}}
function renderAnalysis(d){$('files').textContent=d.files;$('games').textContent=d.games;$('positions').textContent=d.positions;$('avgPlies').textContent=d.average_plies;$('maxPlies').textContent=d.max_plies;$('invalidGames').textContent=d.invalid_games;const rr=d.results||{};$('analysisResults').textContent='Brancas venceram: '+(rr['1-0']||0)+'\\nPretas venceram: '+(rr['0-1']||0)+'\\nEmpates: '+(rr['1/2-1/2']||0)+'\\nNão finalizadas: '+(rr['*']||0)+'\\nOutros: '+(rr.other||0);$('analysisOpenings').textContent=(d.openings||[]).map(o=>o.eco+' · '+o.name+' — '+o.games+' partidas (B '+o.white_wins+' / P '+o.black_wins+' / E '+o.draws+')').join('\\n')||'Sem dados de abertura.';$('analysisPlayers').textContent=(d.players||[]).slice(0,30).map(p=>p.name+' — '+p.played+' partidas | V '+p.wins+' E '+p.draws+' D '+p.losses).join('\\n')||'Sem dados de jogadores.';$('analysisYears').textContent=(d.years||[]).map(y=>y.year+': '+y.games).join('\\n')||'Sem datas disponíveis.';$('analysisLongest').textContent=(d.longest_games||[]).map(g=>g.white+' × '+g.black+' | '+g.result+' | '+g.date+' | '+g.plies+' meio-lances').join('\\n')||'Sem partidas.';$('status').textContent='Análise concluída sem filtros. Origem analisada: '+(d.source||'não informada')+'\nPartidas identificadas: '+d.games+' · Arquivos: '+d.files+' · Posições válidas: '+d.positions+' · Partidas inválidas: '+d.invalid_games+'\n';}
async function prepare(){const source=$('source').value.trim();localStorage.setItem(SOURCE_KEY,source);$('status').textContent='Solicitando preparação do dataset em: '+source+'...';$('operationStatus').textContent='Preparação iniciando...';$('operationBar').style.width='0%';try{const r=await fetch('/api/prepare',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source})});const d=await r.json();if(!r.ok)throw Error(d.error);$('status').textContent=d.message;pollProgress()}catch(e){$('status').textContent='Erro: '+e.message}}
async function pollProgress(){try{const r=await fetch('/api/progress');const d=await r.json();$('operationStatus').textContent=d.message||d.state||'Aguardando';$('operationBar').style.width=(d.percent||0)+'%';$('operationDetails').textContent='Arquivos: '+(d.file_number||0)+'/'+(d.files_total||0)+' · Partidas lidas: '+(d.games_read||0)+' · Importadas: '+(d.games_imported||0)+' · Posições: '+(d.positions||0)+' · '+(d.percent||0)+'%';if(d.state==='running')setTimeout(pollProgress,700);else if(d.state==='completed'){$('status').textContent='Dataset concluído.\n'+JSON.stringify(d.manifest||d,null,2);analyzeRefresh()}else if(d.state==='error')$('status').textContent='Falha na preparação: '+d.error}catch(e){$('operationStatus').textContent='Não foi possível consultar progresso: '+e.message}}
async function analyzeRefresh(){try{const r=await fetch('/api/manifest');const d=await r.json();$('status').textContent='Dataset pronto!\n'+JSON.stringify(d,null,2)}catch(e){}}
async function train(){try{const r=await fetch('/api/train',{method:'POST'});const d=await r.json();if(!r.ok)throw Error(d.error);$('status').textContent=d.message;setTimeout(status,1500)}catch(e){$('status').textContent='Erro: '+e.message}}
async function status(){try{const r=await fetch('/api/status');const d=await r.json();$('status').textContent=JSON.stringify(d,null,2);$('trainingBar').style.width=(d.overall_percent||0)+'%';if(d.state==='running')$('status').textContent=(d.message||'Treinando')+'\nÉpoca: '+(d.epoch||0)+'/'+(d.epochs||0)+' · Lote: '+(d.batch||0)+'/'+(d.batches||0)+'\nProgresso geral: '+(d.overall_percent||0)+'%\nLoss: '+(d.train_loss??'—')+' · Accuracy: '+(d.train_accuracy??'—')+'\nTempo: '+(d.elapsed_seconds||0)+'s\n'+JSON.stringify(d.latest||{},null,2)}catch(e){$('status').textContent=e.message}}
async function showManifest(){try{const r=await fetch('/api/manifest');const d=await r.json();$('status').textContent=JSON.stringify(d,null,2)}catch(e){$('status').textContent=e.message}}
async function loadModels(){try{const r=await fetch('/api/models');const d=await r.json();if(!r.ok)throw Error(d.error);$('models').textContent=d.models.length?d.models.map(m=>m.name+'  |  '+m.size_mb+' MB  |  '+m.modified).join('\\n'):'Nenhum checkpoint encontrado.'}catch(e){$('models').textContent='Erro: '+e.message}}
async function resetExperiment(){const deleteModels=$('deleteModels').checked;const message=deleteModels?'Isso apagará datasets, métricas E TODOS os checkpoints de redes. Os PGNs originais serão preservados. Continuar?':'Isso apagará datasets preparados e métricas, mas preservará todos os checkpoints e PGNs. Continuar?';if(!confirm(message))return;try{const r=await fetch('/api/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({delete_models:deleteModels})});const d=await r.json();if(!r.ok)throw Error(d.error);$('status').textContent=d.message;await loadModels()}catch(e){$('status').textContent='Erro: '+e.message}}
async function purgeEverything(){const confirmation=prompt('ATENÇÃO: isso vai encerrar o treinamento e apagar TODOS os modelos, inclusive incompletos, além dos datasets, métricas e logs.\n\nDigite APAGAR para confirmar:');if(confirmation!=='APAGAR')return;$('purgeStatus').textContent='Encerrando treinamento e removendo arquivos...';try{const r=await fetch('/api/purge',{method:'POST'});const d=await r.json();if(!r.ok)throw Error(d.error);$('purgeStatus').textContent=d.message+'\\nProcesso encerrado: '+(d.training_stopped?'sim':'não')+'\\nArquivos de modelos removidos: '+d.models_deleted+'\\nArquivos de dataset/runtime removidos: '+d.experiment_files_deleted;$('status').textContent='Experimento completamente limpo. Nenhum modelo ou dataset permanece.';$('trainingBar').style.width='0%';$('operationBar').style.width='0%';$('operationStatus').textContent='Experimento limpo.';$('operationDetails').textContent='Pronto para iniciar uma nova preparação.';await loadModels()}catch(e){$('purgeStatus').textContent='Falha na limpeza: '+e.message}}
status();
loadModels();
setInterval(()=>{fetch('/api/status').then(r=>r.json()).then(d=>{if(d.state==='running')status()}).catch(()=>{});fetch('/api/progress').then(r=>r.json()).then(d=>{if(d.state==='running'||d.state==='completed'||d.state==='error'){ $('operationStatus').textContent=d.message||d.state;$('operationBar').style.width=(d.percent||0)+'%';$('operationDetails').textContent='Arquivos: '+(d.file_number||0)+'/'+(d.files_total||0)+' · Partidas lidas: '+(d.games_read||0)+' · Importadas: '+(d.games_imported||0)+' · Posições: '+(d.positions||0)}}).catch(()=>{})},1500);
</script></body></html>
"""


RAW_READER_HTML = r"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WMK · Leitor bruto de PGN</title>
<style>
:root{color-scheme:dark;--bg:#101019;--panel:#1a1a28;--line:#38384e;--text:#eeeefa;--muted:#aaaac0;--purple:#9c83ff;--cyan:#66d9e8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px Segoe UI,Arial}header,main{max-width:1250px;margin:auto;padding:22px}header{border-bottom:1px solid var(--line)}h1{margin:0;font-size:24px}p,.muted{color:var(--muted)}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px;margin:16px 0}.controls{display:flex;gap:9px;flex-wrap:wrap}input{flex:1;min-width:300px;background:#10101a;border:1px solid var(--line);border-radius:7px;color:var(--text);padding:12px}button{background:var(--purple);border:0;border-radius:7px;padding:11px 16px;font-weight:700;cursor:pointer}button:disabled{opacity:.5}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.stat{background:#11111b;padding:15px;border-radius:9px}.num{font-size:30px;color:var(--cyan);font-weight:700}.status{white-space:pre-wrap;color:var(--muted);padding:12px;background:#11111b;border-radius:8px}.tablewrap{overflow:auto;max-height:65vh}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#222236}.pager{display:flex;align-items:center;gap:10px;margin-top:12px}.link{color:var(--cyan)}@media(max-width:650px){.stats{grid-template-columns:1fr}}
</style></head><body>
<header><h1>♟ Leitor bruto de partidas PGN</h1><p>Leitura independente do parser de xadrez, sem filtros e sem preparar dataset.</p><a class="link" href="/">Voltar à Academia</a></header>
<main>
<section class="panel"><h2>Origem dos PGNs</h2><div class="controls"><input id="source" value="D:\\engines\\partidas" aria-label="Pasta ou arquivo PGN"><button onclick="browse()">Escolher pasta</button><button id="scan" onclick="scan()">LER TODOS OS PGNs</button></div><p class="muted">Percorre todos os arquivos .pgn da pasta e subpastas. Conta cada cabeçalho [Event] diretamente no texto original. Não usa python-chess, não valida lances, não filtra partidas e não altera arquivos.</p></section>
<section class="stats"><div class="stat">Arquivos PGN<div class="num" id="files">—</div></div><div class="stat">Partidas identificadas<div class="num" id="games">—</div></div><div class="stat">Cabeçalhos sem Event<div class="num" id="unmatched">—</div></div></section>
<section class="panel"><h2>Resultado da leitura</h2><div class="status" id="status">Aguardando leitura.</div><div id="perfile"></div></section>
<section class="panel"><h2>Partidas encontradas (sem filtros)</h2><div class="tablewrap"><table><thead><tr><th>#</th><th>Arquivo</th><th>Evento</th><th>Data</th><th>Brancas</th><th>Pretas</th><th>Resultado</th></tr></thead><tbody id="rows"></tbody></table></div><div class="pager"><button class="secondary" onclick="page(-1)">Anterior</button><span id="pageinfo">Página 0</span><button class="secondary" onclick="page(1)">Próxima</button></div></section>
</main>
<script>
const $=id=>document.getElementById(id);let records=[],currentPage=0;const pageSize=100;
const SOURCE_KEY='kasparov_pgn_source';const savedSource=localStorage.getItem(SOURCE_KEY);if(savedSource)$('source').value=savedSource;
async function browse(){try{const r=await fetch('/api/browse',{method:'POST'}),d=await r.json();if(!r.ok)throw Error(d.error);if(d.path){$('source').value=d.path;localStorage.setItem(SOURCE_KEY,d.path)}}catch(e){$('status').textContent='Erro: '+e.message}}
async function scan(){localStorage.setItem(SOURCE_KEY,$('source').value.trim());records=[];currentPage=0;$('rows').innerHTML='';$('scan').disabled=true;$('status').textContent='Lendo os arquivos PGN diretamente, sem filtros...';try{const r=await fetch('/api/raw-pgn-scan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source:$('source').value})});const d=await r.json();if(!r.ok)throw Error(d.error);records=d.games||[];$('files').textContent=d.files;$('games').textContent=d.games_count;$('unmatched').textContent=d.headers_without_event;$('status').textContent='Leitura concluída.\\nArquivos examinados: '+d.files+'\\nPartidas identificadas: '+d.games_count+'\\nCabeçalhos sem [Event]: '+d.headers_without_event+'\\nMétodo: leitura textual sequencial, sem parser de lances.';$('perfile').innerHTML='<h3>Contagem por arquivo</h3>'+d.files_detail.map(x=>'<div class="status">'+esc(x.file)+' — '+x.games+' partidas</div>').join('');render()}catch(e){$('status').textContent='Falha na leitura: '+e.message}finally{$('scan').disabled=false}}
function esc(v){return String(v||'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function render(){const pages=Math.max(1,Math.ceil(records.length/pageSize));currentPage=Math.min(currentPage,pages-1);const start=currentPage*pageSize;$('rows').innerHTML=records.slice(start,start+pageSize).map(g=>'<tr><td>'+g.index+'</td><td>'+esc(g.file)+'</td><td>'+esc(g.event)+'</td><td>'+esc(g.date)+'</td><td>'+esc(g.white)+'</td><td>'+esc(g.black)+'</td><td>'+esc(g.result)+'</td></tr>').join('');$('pageinfo').textContent='Página '+(currentPage+1)+' de '+pages+' · '+records.length+' partidas no total'}
function page(delta){currentPage=Math.max(0,currentPage+delta);render()}
</script></body></html>"""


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

    @app.get("/leitor-pgn")
    def raw_pgn_reader():
        from flask import Response
        return Response(RAW_READER_HTML, mimetype="text/html; charset=utf-8")

    @app.get("/analise")
    def analysis_page():
        from flask import Response
        return Response(
            '<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
            '<meta http-equiv="refresh" content="0;url=/#analise">'
            '<title>WMK · Análise da coleção</title></head>'
            '<body><script>location.replace("/#analise");</script>'
            '<a href="/#analise">Abrir análise estatística</a></body></html>',
            mimetype="text/html; charset=utf-8",
        )

    @app.post("/api/raw-pgn-scan")
    def api_raw_pgn_scan():
        """Conta partidas pelos cabeçalhos PGN, sem parser chess e sem filtros."""
        payload = request.get_json(silent=True) or {}
        source = Path(payload.get("source") or DEFAULT_SOURCE).expanduser()
        files = pgn_files(source)
        if not files:
            return jsonify({"error": f"Nenhum arquivo .pgn encontrado em: {source}"}), 404
        games = []
        files_detail = []
        headers_without_event = 0
        for file_path in files:
            file_count = 0
            try:
                with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                    for _raw_game, headers in iter_raw_pgn_records(handle):
                        games.append({
                            "index": len(games) + 1,
                            "file": str(file_path.relative_to(source)) if source.is_dir() else file_path.name,
                            "event": headers.get("event", ""),
                            "date": headers.get("date", ""),
                            "white": headers.get("white", ""),
                            "black": headers.get("black", ""),
                            "result": headers.get("result", ""),
                        })
                        file_count += 1
            except OSError as exc:
                return jsonify({"error": f"Falha ao ler {file_path}: {exc}"}), 500
            files_detail.append({"file": str(file_path.relative_to(source)) if source.is_dir() else file_path.name, "games": file_count})
        for index, game in enumerate(games, start=1):
            game["index"] = index
        return jsonify({
            "files": len(files), "games_count": len(games),
            "headers_without_event": headers_without_event,
            "files_detail": files_detail, "games": games
        })

    @app.post("/api/browse")
    def api_browse():
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askdirectory(title="Escolha a pasta que contém os arquivos PGN")
            root.destroy()
            return jsonify({"path": selected or ""})
        except Exception as exc:
            return jsonify({"error": f"Seletor de pasta indisponível: {exc}"}), 500

    @app.post("/api/players")
    def api_players():
        payload = request.get_json(silent=True) or {}
        source = Path(payload.get("source") or DEFAULT_SOURCE).expanduser()
        files = pgn_files(source)
        if not files:
            return jsonify({"error": f"Nenhum PGN encontrado em {source}"}), 404
        counts: dict[str, int] = {}
        try:
            for file_path in files:
                with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                    while True:
                        headers = chess.pgn.read_headers(handle)
                        if headers is None:
                            break
                        for name in (headers.get("White", "").strip(), headers.get("Black", "").strip()):
                            if name and name not in ("?", "Unknown"):
                                counts[name] = counts.get(name, 0) + 1
            players = [{"name": name, "games": count} for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold()))]
            return jsonify({"players": players, "count": len(players), "files": len(files)})
        except Exception as exc:
            return jsonify({"error": f"Falha ao ler jogadores dos PGNs: {exc}"}), 500

    @app.post("/api/analyze")
    def api_analyze():
        global ANALYSIS_THREAD
        payload = request.get_json(silent=True) or {}
        source = Path(payload.get("source") or DEFAULT_SOURCE).expanduser()
        with ANALYSIS_LOCK:
            if ANALYSIS_THREAD is not None and ANALYSIS_THREAD.is_alive():
                return jsonify({"error": "Já existe uma análise em andamento."}), 409
            files = pgn_files(source)
            if not files:
                return jsonify({"error": f"Nenhum PGN encontrado em {source}"}), 404
            ensure_dirs()
            def update(data):
                temp = ANALYSIS_STATUS_FILE.with_suffix(".tmp")
                temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                temp.replace(ANALYSIS_STATUS_FILE)
            # Limpa o resultado anterior ANTES de iniciar a thread.
            # Sem isso, o navegador pode consultar /api/analyze-status imediatamente,
            # receber o JSON completed da análise antiga e encerrar o polling
            # exibindo os números antigos (ex.: 175 partidas).
            update({"state": "running", "phase": "starting", "percent": 0,
                    "file_number": 0, "files_total": len(files), "games_read": 0,
                    "invalid_games": 0, "source": str(source),
                    "message": f"Iniciando nova análise de: {source}"})
            def worker():
                try:
                    result = inspect_collection(source, progress=update)
                    update({"state": "completed", "phase": "completed", "percent": 100,
                            "message": "Análise estatística concluída.", "result": result,
                            "source": str(source), "games_read": result["games"],
                            "invalid_games": result["invalid_games"],
                            "file_number": result["files"], "files_total": result["files"],
                            "elapsed_seconds": result["elapsed_seconds"]})
                except Exception as exc:
                    update({"state": "error", "phase": "error", "message": "Erro durante a análise",
                            "source": str(source), "error": str(exc)})
            ANALYSIS_THREAD = threading.Thread(target=worker, daemon=True)
            ANALYSIS_THREAD.start()
        return jsonify({"state": "running", "message": "Análise iniciada em segundo plano."}), 202

    @app.get("/api/analyze-status")
    def api_analyze_status():
        if ANALYSIS_STATUS_FILE.exists():
            try:
                return jsonify(json.loads(ANALYSIS_STATUS_FILE.read_text(encoding="utf-8")))
            except Exception:
                pass
        return jsonify({"state": "idle", "percent": 0, "message": "Nenhuma análise executada."})

    @app.post("/api/prepare")
    def api_prepare():
        global PREPARE_THREAD
        payload = request.get_json(silent=True) or {}
        source = Path(payload.get("source") or DEFAULT_SOURCE).expanduser()
        with OPERATION_LOCK:
            if PREPARE_THREAD is not None and PREPARE_THREAD.is_alive():
                return jsonify({"error":"Já existe uma preparação em andamento."}),409
            def worker():
                try:
                    write_operation_status(state="running",phase="starting",percent=0,message="Iniciando leitura dos PGNs",file_number=0,files_total=0,games_read=0,games_imported=0,positions=0)
                    manifest=prepare_dataset(source,{},progress=write_operation_status)
                    write_operation_status(state="completed",phase="completed",percent=100,message="Dataset preparado com sucesso",manifest=manifest,positions=sum(v["positions"] for v in manifest["split"].values()),games_read=manifest["games_read"],games_imported=manifest["games_imported"],files_total=manifest["files"])
                except Exception as exc:
                    write_operation_status(state="error",phase="error",message="Erro durante a preparação",error=str(exc))
            PREPARE_THREAD=threading.Thread(target=worker,daemon=True)
            PREPARE_THREAD.start()
        return jsonify({"state":"running","message":"Preparação iniciada. O progresso será atualizado automaticamente."}),202

    @app.get("/api/progress")
    def api_progress():
        if OPERATION_STATUS_FILE.exists():
            try:return jsonify(json.loads(OPERATION_STATUS_FILE.read_text(encoding="utf-8")))
            except Exception:pass
        return jsonify({"state":"idle","percent":0,"message":"Nenhuma preparação em andamento."})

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

    @app.get("/api/models")
    def api_models():
        ensure_dirs()
        models = []
        for path in sorted(MODEL_DIR.glob("*"), key=lambda item: item.stat().st_mtime, reverse=True):
            if path.is_file() and path.suffix.lower() in (".pt", ".pth", ".ckpt"):
                stat = path.stat()
                models.append({
                    "name": path.name,
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
                })
        return jsonify({"models": models})

    @app.post("/api/purge")
    def api_purge():
        """Para o processo de treino e apaga todos os artefatos do experimento."""
        global TRAINING_PROCESS
        stopped = False
        with PROCESS_LOCK:
            process = TRAINING_PROCESS
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=8)
                    stopped = True
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=8)
                    stopped = True
                except Exception as exc:
                    return jsonify({"error": f"Não foi possível encerrar o treinamento: {exc}"}), 500
            TRAINING_PROCESS = None

        # Só remove artefatos depois de confirmar que o processo terminou,
        # evitando que um checkpoint incompleto seja recriado durante a limpeza.
        deleted_models = 0
        if MODEL_DIR.exists():
            for item in list(MODEL_DIR.iterdir()):
                if item.is_file():
                    item.unlink()
                    deleted_models += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    deleted_models += 1

        deleted_experiment_files = 0
        for folder in (DATASET_DIR, RUNTIME_DIR):
            if folder.exists():
                deleted_experiment_files += sum(1 for p in folder.rglob("*") if p.is_file())
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)

        ensure_dirs()
        STATUS_FILE.write_text(json.dumps({
            "state": "idle", "overall_percent": 0,
            "message": "Treinamento cancelado. Todos os modelos e dados do experimento foram apagados."
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        write_operation_status(state="idle", phase="idle", percent=0,
                               message="Experimento limpo. Nenhuma preparação em andamento.",
                               games_read=0, games_imported=0, positions=0)
        ANALYSIS_STATUS_FILE.write_text(json.dumps({
            "state": "idle", "percent": 0, "message": "Análise reiniciada após limpeza."
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return jsonify({
            "state": "purged", "training_stopped": stopped,
            "models_deleted": deleted_models,
            "experiment_files_deleted": deleted_experiment_files,
            "message": "Limpeza concluída. Todos os checkpoints (inclusive incompletos), datasets, métricas e logs foram removidos. PGNs originais preservados."
        })

    @app.post("/api/reset")
    def api_reset():
        global TRAINING_PROCESS
        payload = request.get_json(silent=True) or {}
        delete_models = bool(payload.get("delete_models", False))
        with PROCESS_LOCK:
            if TRAINING_PROCESS is not None and TRAINING_PROCESS.poll() is None:
                return jsonify({"error": "Não é possível limpar enquanto há treinamento em execução."}), 409
        for folder in (DATASET_DIR, RUNTIME_DIR):
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)
        if delete_models:
            for path in MODEL_DIR.iterdir():
                if path.is_file() and path.suffix.lower() in (".pt", ".pth", ".ckpt"):
                    path.unlink()
        return jsonify({
            "state": "reset",
            "models_deleted": delete_models,
            "message": "Experimento limpo. PGNs originais preservados. " +
                       ("Todos os checkpoints foram apagados." if delete_models else "Modelos existentes preservados.")
        })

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
    p_prepare = sub.add_parser("prepare", help="Importa todas as partidas PGN válidas, sem filtros")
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
        result = prepare_dataset(Path(args.source).expanduser(), {})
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
)
    current = []

    def emit(lines):
        headers = {}
        for raw_line in lines:
            match = tag_re.match(raw_line.rstrip("\r\n"))
            if match:
                headers[match.group(1).casefold()] = match.group(2)
        return "".join(lines), headers

    for line in handle:
        if event_re.match(line):
            if current:
                yield emit(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        yield emit(current)


def iter_pgn_game_texts(handle):
    """Compatibilidade: fornece o texto de cada partida pelo leitor único."""
    for raw_game, _headers in iter_raw_pgn_records(handle):
        yield raw_game


def recover_next_pgn_game(handle, read_start: int | None = None) -> bool:
    """Localiza a próxima partida sem descartar um cabeçalho válido.

    python-chess pode consumir linhas em branco e retornar None antes de
    encontrar o próximo cabeçalho. Nesse caso, o primeiro [Event] encontrado
    é a próxima partida e NÃO deve ser pulado.
    """
    read_end = handle.tell()
    consumed_nothing = read_start is not None and read_end == read_start

    first_event = True
    while True:
        position = handle.tell()
        line = handle.readline()
        if not line:
            return False
        if re.match(r'^\s*\[Event\s+"', line, re.IGNORECASE):
            # Só pula o mesmo cabeçalho quando o parser não avançou nenhum
            # byte; se avançou (mesmo apenas espaços), este é o próximo jogo.
            if first_event and consumed_nothing:
                first_event = False
                continue
            handle.seek(position)
            return True
        first_event = False


def game_identifier(path: Path, index: int, headers: Any) -> str:
    raw = "|".join([
        str(path.resolve()).lower(), str(index),
        headers.get("Date", ""), headers.get("Event", ""),
        headers.get("Round", ""), headers.get("White", ""),
        headers.get("Black", ""), headers.get("Result", ""),
    ])
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:20]


def normalize_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    filters = filters or {}
    players = filters.get("players", [])
    if isinstance(players, str):
        players = [p.strip() for p in players.split(",") if p.strip()]
    return {
        "players": [str(p).strip().casefold() for p in players if str(p).strip()],
        "player_side": str(filters.get("player_side", "either")).lower(),
        "player_logic": str(filters.get("player_logic", "any")).lower(),
        "result": str(filters.get("result", "any")),
        "date_from": str(filters.get("date_from", "")).strip(),
        "date_to": str(filters.get("date_to", "")).strip(),
        "min_plies": max(0, int(filters.get("min_plies", 0) or 0)),
    }


def game_matches(headers: Any, filters: dict[str, Any] | None, ply_count: int | None = None) -> bool:
    f = normalize_filters(filters)
    white, black = headers.get("White", ""), headers.get("Black", "")
    if f["players"]:
        white_name, black_name = white.strip().casefold(), black.strip().casefold()
        side = f["player_side"]
        if side == "white":
            matches = [name == white_name for name in f["players"]]
        elif side == "black":
            matches = [name == black_name for name in f["players"]]
        else:
            opponents = {white_name, black_name}
            matches = [name in opponents for name in f["players"]]
        if f["player_logic"] == "all":
            if not all(matches):
                return False
        elif not any(matches):
            return False
    result = headers.get("Result", "*")
    if f["result"] != "any" and result != f["result"]:
        return False
    date = headers.get("Date", "")
    year = date[:4] if date[:4].isdigit() else ""
    year_from = f["date_from"][:4] if f["date_from"] else ""
    year_to = f["date_to"][:4] if f["date_to"] else ""
    if year and year_from.isdigit() and year < year_from:
        return False
    if year and year_to.isdigit() and year > year_to:
        return False
    if ply_count is not None and ply_count < f["min_plies"]:
        return False
    return True


def inspect_collection(source: Path, filters: dict[str, Any] | None = None, progress=None) -> dict[str, Any]:
    """Analisa todas as partidas delimitadas por [Event], sem filtros."""
    files = pgn_files(source)
    if not files:
        raise FileNotFoundError(f"Nenhum arquivo .pgn encontrado em: {source}")
    total_bytes = max(1, sum(max(0, p.stat().st_size) for p in files))
    bytes_before = 0
    total_games = matched_games = positions = invalid_games = 0
    player_stats: dict[str, dict[str, int]] = {}
    results = {"1-0": 0, "0-1": 0, "1/2-1/2": 0, "*": 0, "other": 0}
    years: dict[str, int] = {}
    openings: dict[str, dict[str, Any]] = {}
    terminations: dict[str, int] = {}
    lengths: list[int] = []
    errors: list[str] = []
    longest_games: list[dict[str, Any]] = []
    started = time.time()

    def emit(file_number: int, file_path: Path, offset: int = 0):
        if progress:
            progress({"state": "running", "phase": "games",
                      "percent": round(min(99.0, (bytes_before + max(0, offset)) / total_bytes * 100), 1),
                      "file_number": file_number, "files_total": len(files),
                      "current_file": file_path.name, "games_read": total_games,
                      "games_matched": matched_games, "positions": positions,
                      "invalid_games": invalid_games,
                      "message": f"Analisando {file_path.name}: {total_games:,} partidas lidas",
                      "elapsed_seconds": round(time.time() - started, 1)})

    for file_number, file_path in enumerate(files, start=1):
        try:
            file_size = max(0, file_path.stat().st_size)
            with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                for raw_game in iter_pgn_game_texts(handle):
                    total_games += 1
                    matched_games += 1  # A análise não aplica filtros.
                    try:
                        game = chess.pgn.read_game(io.StringIO(raw_game))
                    except Exception as exc:
                        invalid_games += 1
                        if len(errors) < 20:
                            errors.append(f"{file_path.name}: partida {total_games}: {exc}")
                        continue
                    if game is None:
                        invalid_games += 1
                        if len(errors) < 20:
                            errors.append(f"{file_path.name}: partida {total_games}: cabeçalho/PGN não reconhecido")
                        continue
                    headers = game.headers
                    if getattr(game, "errors", None):
                        invalid_games += 1
                        if len(errors) < 20:
                            errors.append(f"{file_path.name}: partida {total_games}: {game.errors[0]}")
                    result = headers.get("Result", "*")
                    results[result if result in ("1-0", "0-1", "1/2-1/2", "*") else "other"] += 1
                    date = headers.get("Date", "")
                    year = date[:4] if len(date) >= 4 and date[:4].isdigit() else "Desconhecido"
                    years[year] = years.get(year, 0) + 1
                    termination = headers.get("Termination", "Não informado")
                    terminations[termination] = terminations.get(termination, 0) + 1
                    white = headers.get("White", "").strip() or "Desconhecido"
                    black = headers.get("Black", "").strip() or "Desconhecido"
                    for player in (white, black):
                        player_stats.setdefault(player, {"played": 0, "wins": 0, "draws": 0, "losses": 0})["played"] += 1
                    if result == "1-0":
                        player_stats[white]["wins"] += 1
                        player_stats[black]["losses"] += 1
                    elif result == "0-1":
                        player_stats[black]["wins"] += 1
                        player_stats[white]["losses"] += 1
                    elif result == "1/2-1/2":
                        player_stats[white]["draws"] += 1
                        player_stats[black]["draws"] += 1
                    eco = headers.get("ECO", "").strip() or "Sem ECO"
                    opening_name = headers.get("Opening", "").strip() or "Abertura não identificada"
                    key = f"{eco} — {opening_name}"
                    opening = openings.setdefault(key, {"eco": eco, "name": opening_name, "games": 0, "white_wins": 0, "black_wins": 0, "draws": 0})
                    opening["games"] += 1
                    if result == "1-0": opening["white_wins"] += 1
                    elif result == "0-1": opening["black_wins"] += 1
                    elif result == "1/2-1/2": opening["draws"] += 1
                    board = game.board()
                    ply_count = 0
                    illegal_line = False
                    for move in game.mainline_moves():
                        if move not in board.legal_moves:
                            illegal_line = True
                            break
                        board.push(move)
                        ply_count += 1
                    if illegal_line:
                        invalid_games += 1
                        if len(errors) < 20:
                            errors.append(f"{file_path.name}: partida {total_games} contém sequência de lances ilegal")
                        continue
                    lengths.append(ply_count)
                    positions += ply_count
                    if ply_count:
                        longest_games.append({"white": white, "black": black, "result": result, "date": date, "plies": ply_count, "event": headers.get("Event", "")})
                        longest_games.sort(key=lambda row: row["plies"], reverse=True)
                        del longest_games[10:]
                    if total_games % 25 == 0:
                        try: offset = handle.tell()
                        except (OSError, ValueError): offset = 0
                        emit(file_number, file_path, offset)
            bytes_before += file_size
        except OSError as exc:
            errors.append(f"{file_path}: {exc}")

    result_data = {
        "source": str(source), "files": len(files), "games": total_games,
        "matched_games": matched_games, "positions": positions, "invalid_games": invalid_games,
        "players": [{"name": name, **stats} for name, stats in sorted(player_stats.items(), key=lambda item: (-item[1]["played"], item[0]))],
        "results": results,
        "years": [{"year": year, "games": count} for year, count in sorted(years.items())],
        "openings": sorted(openings.values(), key=lambda row: (-row["games"], row["eco"], row["name"]))[:30],
        "terminations": [{"name": name, "games": count} for name, count in sorted(terminations.items(), key=lambda item: -item[1])[:15]],
        "average_plies": round(sum(lengths) / len(lengths), 1) if lengths else 0,
        "min_plies": min(lengths) if lengths else 0, "max_plies": max(lengths) if lengths else 0,
        "longest_games": longest_games, "errors": errors[:20],
        "elapsed_seconds": round(time.time() - started, 1),
    }
    if progress:
        progress({"state": "completed", "phase": "completed", "percent": 100,
                  "file_number": len(files), "files_total": len(files), "games_read": total_games,
                  "games_matched": matched_games, "positions": positions, "invalid_games": invalid_games,
                  "elapsed_seconds": result_data["elapsed_seconds"], "message": "Análise estatística concluída.",
                  "result": result_data})
    return result_data


def split_for_game(game_id: str) -> str:
    bucket = int(hashlib.sha256(game_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "validation"
    return "test"


def prepare_dataset(source: Path, filters: dict[str, Any] | None = None, progress=None) -> dict[str, Any]:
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
    total_games = matched_games = invalid_games = 0
    handles = {key: path.open("w", encoding="utf-8", newline="\n") for key, path in outputs.items()}
    started = time.time()
    total_bytes = max(1, sum(p.stat().st_size for p in files))
    bytes_before = 0
    try:
        for file_number, file_path in enumerate(files, start=1):
            if progress:
                progress({"state":"running","phase":"file","percent":round((file_number-1)/len(files)*100,1),"current_file":file_path.name,"file_number":file_number,"files_total":len(files),"games_read":total_games,"games_imported":matched_games,"positions":sum(v["positions"] for v in counts.values()),"message":f"Lendo arquivo {file_number}/{len(files)}: {file_path.name}"})
            file_size = max(1, file_path.stat().st_size)
            with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                for raw_game in iter_pgn_game_texts(handle):
                    index += 1
                    total_games += 1
                    try:
                        game = chess.pgn.read_game(io.StringIO(raw_game))
                    except Exception as exc:
                        invalid_games += 1
                        write_operation_status({"phase":"recovering","current_file":file_path.name,"message":f"Partida {index} não pôde ser interpretada: {exc}"})
                        continue
                    if game is None:
                        invalid_games += 1
                        continue
                    if getattr(game, "errors", None):
                        invalid_games += 1
                        write_operation_status({"phase":"recovering","current_file":file_path.name,"message":f"Partida {index} contém erro de notação; ignorada no dataset."})
                        continue
                    headers = game.headers
                    moves = list(game.mainline_moves())
                    validation_board = game.board()
                    illegal_line = False
                    for candidate in moves:
                        if candidate not in validation_board.legal_moves:
                            illegal_line = True
                            break
                        validation_board.push(candidate)
                    if illegal_line:
                        invalid_games += 1
                        continue
                    matched_games += 1
                    if progress and (total_games % 10 == 0):
                        percent = round(min(99.0, (bytes_before + min(file_size, handle.tell())) / total_bytes * 100), 1)
                        progress({"state":"running","phase":"games","percent":percent,"current_file":file_path.name,"file_number":file_number,"files_total":len(files),"games_read":total_games,"games_imported":matched_games,"positions":sum(v["positions"] for v in counts.values()),"message":f"Lendo {file_path.name}: {total_games} partidas analisadas, {matched_games} aceitas"})
                    game_id = game_identifier(file_path, index, headers)
                    split = split_for_game(game_id)
                    board = game.board()
                    for ply, move in enumerate(moves, start=1):
                        if move not in board.legal_moves:
                            raise RuntimeError("Validação interna inconsistente: lance ilegal após pré-validação")
                        record = {
                            "game_id": game_id, "source_file": str(file_path),
                            "white": headers.get("White", ""), "black": headers.get("Black", ""),
                            "date": headers.get("Date", ""), "event": headers.get("Event", ""),
                            "result": headers.get("Result", "*"),
                            "side_to_move": "white" if board.turn == chess.WHITE else "black",
                            "ply": ply, "fen": board.fen(), "uci": move.uci(),
                            "san": board.san(move),
                            "promotion": chess.piece_symbol(move.promotion) if move.promotion else None,
                        }
                        handles[split].write(json.dumps(record, ensure_ascii=False) + "\\n")
                        counts[split]["positions"] += 1
                        counts[split]["games"].add(game_id)
                        board.push(move)
                        if progress and sum(v["positions"] for v in counts.values()) % 5000 == 0:
                            percent = round(min(99.0, (bytes_before + min(file_size, handle.tell())) / total_bytes * 100), 1)
                            progress({"state":"running","phase":"positions","percent":percent,"current_file":file_path.name,"file_number":file_number,"files_total":len(files),"games_read":total_games,"games_imported":matched_games,"positions":sum(v["positions"] for v in counts.values()),"message":"Gerando posições e gravando dataset"})
            bytes_before += file_size
    finally:
        for handle in handles.values():
            handle.close()
    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": str(source), "files": len(files),
        "games_read": total_games, "games_imported": matched_games,
        "filters": {"applied": False, "description": "Nenhum filtro aplicado; todas as partidas PGN válidas foram incluídas."},
        "invalid_games": invalid_games,
        "split": {
            key: {"positions": value["positions"], "games": len(value["games"])}
            for key, value in counts.items()
        },
        "notes": [
            "Todos os arquivos PGN encontrados e todas as partidas válidas são importados, sem filtros.",
            "Cada posição é associada ao lado que deve jogar; ambos os lados são incluídos.",
            "A divisão treino/validação/teste é feita por partida para evitar vazamento entre conjuntos.",
        ],
    }
    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["elapsed_seconds"] = round(time.time() - started, 1)
    if progress:
        progress({"state":"completed","phase":"completed","percent":100,"files_total":len(files),"file_number":len(files),"games_read":total_games,"games_imported":matched_games,"positions":sum(v["positions"] for v in counts.values()),"message":"Dataset gerado e manifesto salvo."})
    return manifest

def board_to_tensor(fen: str):
    import torch
    board = chess.Board(fen)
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
            return board_to_tensor(row["fen"]), torch.tensor(move_index(row["uci"]), dtype=torch.long)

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
    history = []
    ensure_dirs()
    experiment_stamp = time.strftime("%Y%m%d_%H%M%S")
    model_file = MODEL_DIR / f"kasparov_policy_exp_{experiment_stamp}.pt"
    status = {"state": "running", "epoch": 0, "epochs": epochs, "message": "Iniciando treinamento CPU"}
    STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")

    total_train_batches = len(train_loader)
    total_val_batches = len(val_loader)
    training_started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = correct = seen = 0
        for batch_number, (features, targets) in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(targets)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            seen += len(targets)
            if batch_number == 1 or batch_number % 10 == 0 or batch_number == total_train_batches:
                elapsed = time.time() - training_started
                completed_batches = (epoch - 1) * total_train_batches + batch_number
                total_batches = epochs * total_train_batches
                STATUS_FILE.write_text(json.dumps({"state":"running","phase":"train","epoch":epoch,"epochs":epochs,"batch":batch_number,"batches":total_train_batches,"overall_percent":round(completed_batches/max(1,total_batches)*100,1),"train_loss":round(loss_sum/max(1,seen),6),"train_accuracy":round(correct/max(1,seen),6),"training_positions":len(train_records),"validation_positions":len(val_records),"elapsed_seconds":round(elapsed,1),"message":f"Época {epoch}/{epochs} · lote {batch_number}/{total_train_batches}"},ensure_ascii=False,indent=2),encoding="utf-8")
        train_loss = loss_sum / max(1, seen)
        train_accuracy = correct / max(1, seen)

        model.eval()
        val_loss_sum = val_correct = val_seen = 0
        with torch.no_grad():
            for val_batch_number, (features, targets) in enumerate(val_loader, start=1):
                logits = model(features)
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
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({
                "model_state_dict": model.state_dict(),
                "architecture": "KasparovPolicyCNN-18x8x8",
                "input_channels": 18,
                "policy_size": 4096,
                "trained_on": "PGN selected collection; both sides to move",
                "best_validation_accuracy": best_accuracy,
                "epoch": epoch,
                "training_rows": len(train_records),
                "validation_rows": len(val_records),
            }, model_file)
        status = {
            "state": "running", "phase":"validation", "epoch": epoch, "epochs": epochs,
            "latest": row, "best_validation_accuracy": best_accuracy,
            "overall_percent":round(epoch/max(1,epochs)*100,1),
            "elapsed_seconds":round(time.time()-training_started,1),
            "message": f"Validação da época {epoch}/{epochs} concluída",
        }
        STATUS_FILE.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    result = {
        "state": "completed", "epochs": epochs, "history": history,
        "best_validation_accuracy": best_accuracy,
        "model": str(model_file), "device": "CPU",
        "training_positions": len(train_records), "validation_positions": len(val_records),
    }
    (RUNTIME_DIR / "training_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    STATUS_FILE.write_text(json.dumps({
        "state": "completed", "epoch": epochs, "epochs": epochs,
        "best_validation_accuracy": best_accuracy,
        "model": str(model_file), "message": "Treinamento concluído",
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
<h2>1. Importar coleção de partidas PGN</h2>
<div class="field"><input id="source" value="D:\engines\partidas" aria-label="Pasta ou arquivo PGN"><button class="secondary" onclick="browse()">Escolher pasta</button><button onclick="analyze()">Analisar coleção</button></div>
<p class="small">Escolha uma pasta. A Academia procura todos os arquivos .pgn nela e em todas as subpastas. Também aceita o caminho de um único arquivo .pgn. Os arquivos originais não são modificados.</p>
</section>
<section class="grid section">
<div class="card"><div class="label">Arquivos PGN encontrados</div><div class="metric" id="files">—</div></div>
<div class="card"><div class="label">Partidas encontradas</div><div class="metric" id="games">—</div></div>
<div class="card"><div class="label">Posições / lances importáveis</div><div class="metric" id="positions">—</div></div>
</section>
<section class="card section" id="analise">
<h2>Análise estatística da coleção</h2>
<div class="status" id="analysisStatus">Aguardando análise. Esta etapa apenas lê os PGNs e não interfere no treinamento.</div>
<div style="height:10px;background:#10101a;border:1px solid var(--line);border-radius:20px;overflow:hidden;margin:10px 0"><div id="analysisBar" style="height:100%;width:0;background:linear-gradient(90deg,var(--purple),var(--cyan));transition:width .25s"></div></div>
<div class="small" id="analysisProgress">Nenhuma análise em andamento.</div>
<div class="grid section">
<div class="card"><div class="label">Média de meio-lances por partida</div><div class="metric" id="avgPlies">—</div></div>
<div class="card"><div class="label">Partida mais longa (meio-lances)</div><div class="metric" id="maxPlies">—</div></div>
<div class="card"><div class="label">Partidas inválidas</div><div class="metric" id="invalidGames">—</div></div>
</div>
<div class="section"><h3>Resultados</h3><div class="status" id="analysisResults">Ainda não analisado.</div></div>
<div class="section"><h3>Aberturas mais frequentes</h3><div class="status" id="analysisOpenings">Ainda não analisado.</div></div>
<div class="section"><h3>Jogadores mais presentes</h3><div class="status" id="analysisPlayers">Ainda não analisado.</div></div>
<div class="section"><h3>Distribuição por ano</h3><div class="status" id="analysisYears">Ainda não analisado.</div></div>
<div class="section"><h3>Partidas mais longas</h3><div class="status" id="analysisLongest">Ainda não analisado.</div></div>
</section>
<section class="card section">
<h2>Progresso da operação</h2>
<div class="status" id="operationStatus">Aguardando uma operação.</div>
<div style="height:12px;background:#10101a;border:1px solid var(--line);border-radius:20px;overflow:hidden;margin-top:10px"><div id="operationBar" style="height:100%;width:0;background:linear-gradient(90deg,var(--purple),var(--cyan));transition:width .25s"></div></div>
<div class="small" id="operationDetails">Nenhuma operação em andamento.</div>
</section>
<section class="card section">
<h2>3. Gerenciador de redes</h2>
<p>As redes treinadas aparecem aqui. Cada novo treinamento gera um checkpoint separado; a rede anterior não é sobrescrita.</p>
<div class="actions"><button class="secondary" onclick="loadModels()">Atualizar lista de redes</button></div>
<div class="status section" id="models">Carregando redes...</div>
</section>
<section class="card section">
<h2>4. Treinamento de uma rede nova</h2>
<div class="actions"><button onclick="train()">Criar rede do zero e treinar · 20 épocas</button><button class="secondary" onclick="status()">Atualizar status</button></div>
<div class="status section" id="status">Aguardando. Prepare o dataset antes de treinar.</div>
<div style="height:12px;background:#10101a;border:1px solid var(--line);border-radius:20px;overflow:hidden;margin-top:10px"><div id="trainingBar" style="height:100%;width:0;background:linear-gradient(90deg,var(--purple),var(--cyan));transition:width .25s"></div></div>
</section>
<section class="card section">
<h2>5. Parar treinamento e apagar experimento</h2>
<p>Interrompe imediatamente o treinamento em execução e remove datasets, métricas, logs, estados e todos os checkpoints da pasta de modelos, inclusive arquivos incompletos. Os PGNs originais e os arquivos do programa são preservados.</p>
<div class="warning">Esta ação é definitiva. Todos os modelos existentes serão excluídos, inclusive os treinados anteriormente.</div>
<div class="actions section"><button style="background:#b94a62;color:white" onclick="purgeEverything()">CANCELAR TREINAMENTO E APAGAR TUDO</button></div>
<div class="status section" id="purgeStatus">Nenhuma limpeza executada.</div>
</section>
<section class="card section">
<h2>6. Limpeza seletiva de experimento</h2>
<p>Limpa os datasets preparados, manifesto, métricas e estado do treinamento. Os PGNs originais nunca são apagados.</p>
<label class="small"><input type="checkbox" id="deleteModels" style="min-width:0;flex:0"> Também apagar todos os checkpoints de redes (incluindo a rede antiga)</label>
<div class="actions section"><button class="secondary" onclick="resetExperiment()">Limpar experimento para começar novamente</button></div>
<div class="small">A exclusão dos modelos exige marcar a opção e confirmar. Sem marcar, os pesos existentes são preservados.</div>
</section>
<section class="card section">
<h2>7. Aprenda o pipeline</h2>
<div class="small">
<b>PGN completo → validação de lances → FEN + lance UCI → tensores 18×8×8 → CNN → checkpoint PyTorch.</b><br>
O modelo aprende imitação de lances, não avaliação de posições nem Elo. O checkpoint gerado é experimental e não é compatível diretamente com LC0. O pipeline Maia original continua separado.
</div>
<div class="warning">O treinamento pode levar tempo dependendo da CPU e do número de posições. Feche esta janela somente depois de verificar o status no terminal.</div>
</section>
</main>
<script>
const $=id=>document.getElementById(id);
const SOURCE_KEY='kasparov_pgn_source';
const savedSource=localStorage.getItem(SOURCE_KEY);if(savedSource)$('source').value=savedSource;
function filters(){return {players:Array.from($('players').selectedOptions).map(o=>o.value),player_side:$('playerSide').value,player_logic:$('playerLogic').value,result:$('result').value,date_from:$('dateFrom').value,date_to:$('dateTo').value,min_plies:Number($('minPlies').value||0)}}
function clearFilters(){Array.from($('players').options).forEach(o=>o.selected=false);$('playerSearch').value='';filterPlayerOptions();$('playerSide').value='either';$('playerLogic').value='any';$('result').value='any';$('dateFrom').value='';$('dateTo').value='';$('minPlies').value='0'}
function filterPlayerOptions(){const q=$('playerSearch').value.trim().toLocaleLowerCase();Array.from($('players').options).forEach(o=>{o.hidden=!!q&&!o.text.toLocaleLowerCase().includes(q)})}
async function loadPlayers(){const box=$('players');$('playerCount').textContent='Lendo nomes dos jogadores nos PGNs...';try{const r=await fetch('/api/players',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source:$('source').value})});const d=await r.json();if(!r.ok)throw Error(d.error);const selected=new Set(Array.from(box.selectedOptions).map(o=>o.value));box.innerHTML='';d.players.forEach(p=>{const o=document.createElement('option');o.value=p.name;o.textContent=p.name+' ('+p.games+')';o.selected=selected.has(p.name);box.appendChild(o)});filterPlayerOptions();$('playerCount').textContent=d.players.length+' jogadores encontrados. Selecione um ou vários.'}catch(e){$('playerCount').textContent='Erro ao carregar jogadores: '+e.message}}
async function browse(){try{const r=await fetch('/api/browse',{method:'POST'});const d=await r.json();if(!r.ok)throw Error(d.error);if(d.path){$('source').value=d.path;localStorage.setItem(SOURCE_KEY,d.path)}}catch(e){$('status').textContent='Não foi possível abrir o seletor: '+e.message}}
async function analyze(){const source=$('source').value.trim();localStorage.setItem(SOURCE_KEY,source);$('analysisStatus').textContent='Solicitando análise estatística em: '+source+'...';$('analysisBar').style.width='0%';try{const r=await fetch('/api/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source})});const d=await r.json();if(!r.ok)throw Error(d.error);$('analysisStatus').textContent=d.message||'Análise iniciada.';pollAnalysis()}catch(e){$('analysisStatus').textContent='Erro: '+e.message}}
async function pollAnalysis(){try{const r=await fetch('/api/analyze-status');const d=await r.json();$('analysisStatus').textContent=d.message||d.state;$('analysisBar').style.width=(d.percent||0)+'%';$('analysisProgress').textContent='Arquivo '+(d.file_number||0)+'/'+(d.files_total||0)+' · Partidas lidas: '+(d.games_read||0)+' · Inválidas: '+(d.invalid_games||0)+' · '+(d.percent||0)+'% · '+(d.elapsed_seconds||0)+'s';if(d.state==='running')setTimeout(pollAnalysis,700);else if(d.state==='completed'&&d.result)renderAnalysis(d.result);else if(d.state==='error')$('analysisStatus').textContent='Falha: '+d.error}catch(e){$('analysisStatus').textContent='Erro ao consultar progresso: '+e.message}}
function renderAnalysis(d){$('files').textContent=d.files;$('games').textContent=d.games;$('positions').textContent=d.positions;$('avgPlies').textContent=d.average_plies;$('maxPlies').textContent=d.max_plies;$('invalidGames').textContent=d.invalid_games;const rr=d.results||{};$('analysisResults').textContent='Brancas venceram: '+(rr['1-0']||0)+'\\nPretas venceram: '+(rr['0-1']||0)+'\\nEmpates: '+(rr['1/2-1/2']||0)+'\\nNão finalizadas: '+(rr['*']||0)+'\\nOutros: '+(rr.other||0);$('analysisOpenings').textContent=(d.openings||[]).map(o=>o.eco+' · '+o.name+' — '+o.games+' partidas (B '+o.white_wins+' / P '+o.black_wins+' / E '+o.draws+')').join('\\n')||'Sem dados de abertura.';$('analysisPlayers').textContent=(d.players||[]).slice(0,30).map(p=>p.name+' — '+p.played+' partidas | V '+p.wins+' E '+p.draws+' D '+p.losses).join('\\n')||'Sem dados de jogadores.';$('analysisYears').textContent=(d.years||[]).map(y=>y.year+': '+y.games).join('\\n')||'Sem datas disponíveis.';$('analysisLongest').textContent=(d.longest_games||[]).map(g=>g.white+' × '+g.black+' | '+g.result+' | '+g.date+' | '+g.plies+' meio-lances').join('\\n')||'Sem partidas.';$('status').textContent='Análise concluída sem filtros. Origem analisada: '+(d.source||'não informada')+'\nPartidas identificadas: '+d.games+' · Arquivos: '+d.files+' · Posições válidas: '+d.positions+' · Partidas inválidas: '+d.invalid_games+'\n';}
async function prepare(){const source=$('source').value.trim();localStorage.setItem(SOURCE_KEY,source);$('status').textContent='Solicitando preparação do dataset em: '+source+'...';$('operationStatus').textContent='Preparação iniciando...';$('operationBar').style.width='0%';try{const r=await fetch('/api/prepare',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source})});const d=await r.json();if(!r.ok)throw Error(d.error);$('status').textContent=d.message;pollProgress()}catch(e){$('status').textContent='Erro: '+e.message}}
async function pollProgress(){try{const r=await fetch('/api/progress');const d=await r.json();$('operationStatus').textContent=d.message||d.state||'Aguardando';$('operationBar').style.width=(d.percent||0)+'%';$('operationDetails').textContent='Arquivos: '+(d.file_number||0)+'/'+(d.files_total||0)+' · Partidas lidas: '+(d.games_read||0)+' · Importadas: '+(d.games_imported||0)+' · Posições: '+(d.positions||0)+' · '+(d.percent||0)+'%';if(d.state==='running')setTimeout(pollProgress,700);else if(d.state==='completed'){$('status').textContent='Dataset concluído.\n'+JSON.stringify(d.manifest||d,null,2);analyzeRefresh()}else if(d.state==='error')$('status').textContent='Falha na preparação: '+d.error}catch(e){$('operationStatus').textContent='Não foi possível consultar progresso: '+e.message}}
async function analyzeRefresh(){try{const r=await fetch('/api/manifest');const d=await r.json();$('status').textContent='Dataset pronto!\n'+JSON.stringify(d,null,2)}catch(e){}}
async function train(){try{const r=await fetch('/api/train',{method:'POST'});const d=await r.json();if(!r.ok)throw Error(d.error);$('status').textContent=d.message;setTimeout(status,1500)}catch(e){$('status').textContent='Erro: '+e.message}}
async function status(){try{const r=await fetch('/api/status');const d=await r.json();$('status').textContent=JSON.stringify(d,null,2);$('trainingBar').style.width=(d.overall_percent||0)+'%';if(d.state==='running')$('status').textContent=(d.message||'Treinando')+'\nÉpoca: '+(d.epoch||0)+'/'+(d.epochs||0)+' · Lote: '+(d.batch||0)+'/'+(d.batches||0)+'\nProgresso geral: '+(d.overall_percent||0)+'%\nLoss: '+(d.train_loss??'—')+' · Accuracy: '+(d.train_accuracy??'—')+'\nTempo: '+(d.elapsed_seconds||0)+'s\n'+JSON.stringify(d.latest||{},null,2)}catch(e){$('status').textContent=e.message}}
async function showManifest(){try{const r=await fetch('/api/manifest');const d=await r.json();$('status').textContent=JSON.stringify(d,null,2)}catch(e){$('status').textContent=e.message}}
async function loadModels(){try{const r=await fetch('/api/models');const d=await r.json();if(!r.ok)throw Error(d.error);$('models').textContent=d.models.length?d.models.map(m=>m.name+'  |  '+m.size_mb+' MB  |  '+m.modified).join('\\n'):'Nenhum checkpoint encontrado.'}catch(e){$('models').textContent='Erro: '+e.message}}
async function resetExperiment(){const deleteModels=$('deleteModels').checked;const message=deleteModels?'Isso apagará datasets, métricas E TODOS os checkpoints de redes. Os PGNs originais serão preservados. Continuar?':'Isso apagará datasets preparados e métricas, mas preservará todos os checkpoints e PGNs. Continuar?';if(!confirm(message))return;try{const r=await fetch('/api/reset',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({delete_models:deleteModels})});const d=await r.json();if(!r.ok)throw Error(d.error);$('status').textContent=d.message;await loadModels()}catch(e){$('status').textContent='Erro: '+e.message}}
async function purgeEverything(){const confirmation=prompt('ATENÇÃO: isso vai encerrar o treinamento e apagar TODOS os modelos, inclusive incompletos, além dos datasets, métricas e logs.\n\nDigite APAGAR para confirmar:');if(confirmation!=='APAGAR')return;$('purgeStatus').textContent='Encerrando treinamento e removendo arquivos...';try{const r=await fetch('/api/purge',{method:'POST'});const d=await r.json();if(!r.ok)throw Error(d.error);$('purgeStatus').textContent=d.message+'\\nProcesso encerrado: '+(d.training_stopped?'sim':'não')+'\\nArquivos de modelos removidos: '+d.models_deleted+'\\nArquivos de dataset/runtime removidos: '+d.experiment_files_deleted;$('status').textContent='Experimento completamente limpo. Nenhum modelo ou dataset permanece.';$('trainingBar').style.width='0%';$('operationBar').style.width='0%';$('operationStatus').textContent='Experimento limpo.';$('operationDetails').textContent='Pronto para iniciar uma nova preparação.';await loadModels()}catch(e){$('purgeStatus').textContent='Falha na limpeza: '+e.message}}
status();
loadModels();
setInterval(()=>{fetch('/api/status').then(r=>r.json()).then(d=>{if(d.state==='running')status()}).catch(()=>{});fetch('/api/progress').then(r=>r.json()).then(d=>{if(d.state==='running'||d.state==='completed'||d.state==='error'){ $('operationStatus').textContent=d.message||d.state;$('operationBar').style.width=(d.percent||0)+'%';$('operationDetails').textContent='Arquivos: '+(d.file_number||0)+'/'+(d.files_total||0)+' · Partidas lidas: '+(d.games_read||0)+' · Importadas: '+(d.games_imported||0)+' · Posições: '+(d.positions||0)}}).catch(()=>{})},1500);
</script></body></html>
"""


RAW_READER_HTML = r"""<!doctype html>
<html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WMK · Leitor bruto de PGN</title>
<style>
:root{color-scheme:dark;--bg:#101019;--panel:#1a1a28;--line:#38384e;--text:#eeeefa;--muted:#aaaac0;--purple:#9c83ff;--cyan:#66d9e8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px Segoe UI,Arial}header,main{max-width:1250px;margin:auto;padding:22px}header{border-bottom:1px solid var(--line)}h1{margin:0;font-size:24px}p,.muted{color:var(--muted)}.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px;margin:16px 0}.controls{display:flex;gap:9px;flex-wrap:wrap}input{flex:1;min-width:300px;background:#10101a;border:1px solid var(--line);border-radius:7px;color:var(--text);padding:12px}button{background:var(--purple);border:0;border-radius:7px;padding:11px 16px;font-weight:700;cursor:pointer}button:disabled{opacity:.5}.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.stat{background:#11111b;padding:15px;border-radius:9px}.num{font-size:30px;color:var(--cyan);font-weight:700}.status{white-space:pre-wrap;color:var(--muted);padding:12px;background:#11111b;border-radius:8px}.tablewrap{overflow:auto;max-height:65vh}table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{position:sticky;top:0;background:#222236}.pager{display:flex;align-items:center;gap:10px;margin-top:12px}.link{color:var(--cyan)}@media(max-width:650px){.stats{grid-template-columns:1fr}}
</style></head><body>
<header><h1>♟ Leitor bruto de partidas PGN</h1><p>Leitura independente do parser de xadrez, sem filtros e sem preparar dataset.</p><a class="link" href="/">Voltar à Academia</a></header>
<main>
<section class="panel"><h2>Origem dos PGNs</h2><div class="controls"><input id="source" value="D:\\engines\\partidas" aria-label="Pasta ou arquivo PGN"><button onclick="browse()">Escolher pasta</button><button id="scan" onclick="scan()">LER TODOS OS PGNs</button></div><p class="muted">Percorre todos os arquivos .pgn da pasta e subpastas. Conta cada cabeçalho [Event] diretamente no texto original. Não usa python-chess, não valida lances, não filtra partidas e não altera arquivos.</p></section>
<section class="stats"><div class="stat">Arquivos PGN<div class="num" id="files">—</div></div><div class="stat">Partidas identificadas<div class="num" id="games">—</div></div><div class="stat">Cabeçalhos sem Event<div class="num" id="unmatched">—</div></div></section>
<section class="panel"><h2>Resultado da leitura</h2><div class="status" id="status">Aguardando leitura.</div><div id="perfile"></div></section>
<section class="panel"><h2>Partidas encontradas (sem filtros)</h2><div class="tablewrap"><table><thead><tr><th>#</th><th>Arquivo</th><th>Evento</th><th>Data</th><th>Brancas</th><th>Pretas</th><th>Resultado</th></tr></thead><tbody id="rows"></tbody></table></div><div class="pager"><button class="secondary" onclick="page(-1)">Anterior</button><span id="pageinfo">Página 0</span><button class="secondary" onclick="page(1)">Próxima</button></div></section>
</main>
<script>
const $=id=>document.getElementById(id);let records=[],currentPage=0;const pageSize=100;
const SOURCE_KEY='kasparov_pgn_source';const savedSource=localStorage.getItem(SOURCE_KEY);if(savedSource)$('source').value=savedSource;
async function browse(){try{const r=await fetch('/api/browse',{method:'POST'}),d=await r.json();if(!r.ok)throw Error(d.error);if(d.path){$('source').value=d.path;localStorage.setItem(SOURCE_KEY,d.path)}}catch(e){$('status').textContent='Erro: '+e.message}}
async function scan(){localStorage.setItem(SOURCE_KEY,$('source').value.trim());records=[];currentPage=0;$('rows').innerHTML='';$('scan').disabled=true;$('status').textContent='Lendo os arquivos PGN diretamente, sem filtros...';try{const r=await fetch('/api/raw-pgn-scan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source:$('source').value})});const d=await r.json();if(!r.ok)throw Error(d.error);records=d.games||[];$('files').textContent=d.files;$('games').textContent=d.games_count;$('unmatched').textContent=d.headers_without_event;$('status').textContent='Leitura concluída.\\nArquivos examinados: '+d.files+'\\nPartidas identificadas: '+d.games_count+'\\nCabeçalhos sem [Event]: '+d.headers_without_event+'\\nMétodo: leitura textual sequencial, sem parser de lances.';$('perfile').innerHTML='<h3>Contagem por arquivo</h3>'+d.files_detail.map(x=>'<div class="status">'+esc(x.file)+' — '+x.games+' partidas</div>').join('');render()}catch(e){$('status').textContent='Falha na leitura: '+e.message}finally{$('scan').disabled=false}}
function esc(v){return String(v||'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
function render(){const pages=Math.max(1,Math.ceil(records.length/pageSize));currentPage=Math.min(currentPage,pages-1);const start=currentPage*pageSize;$('rows').innerHTML=records.slice(start,start+pageSize).map(g=>'<tr><td>'+g.index+'</td><td>'+esc(g.file)+'</td><td>'+esc(g.event)+'</td><td>'+esc(g.date)+'</td><td>'+esc(g.white)+'</td><td>'+esc(g.black)+'</td><td>'+esc(g.result)+'</td></tr>').join('');$('pageinfo').textContent='Página '+(currentPage+1)+' de '+pages+' · '+records.length+' partidas no total'}
function page(delta){currentPage=Math.max(0,currentPage+delta);render()}
</script></body></html>"""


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

    @app.get("/leitor-pgn")
    def raw_pgn_reader():
        from flask import Response
        return Response(RAW_READER_HTML, mimetype="text/html; charset=utf-8")

    @app.get("/analise")
    def analysis_page():
        from flask import Response
        return Response(
            '<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
            '<meta http-equiv="refresh" content="0;url=/#analise">'
            '<title>WMK · Análise da coleção</title></head>'
            '<body><script>location.replace("/#analise");</script>'
            '<a href="/#analise">Abrir análise estatística</a></body></html>',
            mimetype="text/html; charset=utf-8",
        )

    @app.post("/api/raw-pgn-scan")
    def api_raw_pgn_scan():
        """Conta partidas pelos cabeçalhos PGN, sem parser chess e sem filtros."""
        payload = request.get_json(silent=True) or {}
        source = Path(payload.get("source") or DEFAULT_SOURCE).expanduser()
        files = pgn_files(source)
        if not files:
            return jsonify({"error": f"Nenhum arquivo .pgn encontrado em: {source}"}), 404
        games = []
        files_detail = []
        headers_without_event = 0
        tag_re = re.compile(r'^\s*\[(\w+)\s+"(.*)"\]\s*$')
        for file_path in files:
            file_count = 0
            current = None
            try:
                with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                    for line in handle:
                        match = tag_re.match(line.rstrip("\r\n"))
                        if not match:
                            continue
                        key, value = match.group(1), match.group(2)
                        key = key.casefold()
                        if key == "event":
                            if current is not None:
                                games.append(current)
                                file_count += 1
                            current = {
                                "index": len(games) + 1,
                                "file": str(file_path.relative_to(source)) if source.is_dir() else file_path.name,
                                "event": value, "date": "", "white": "", "black": "", "result": ""
                            }
                        elif current is not None and key in ("date", "white", "black", "result"):
                            current[key] = value
                        elif key == "white" and current is None:
                            headers_without_event += 1
                if current is not None:
                    games.append(current)
                    file_count += 1
            except OSError as exc:
                return jsonify({"error": f"Falha ao ler {file_path}: {exc}"}), 500
            files_detail.append({"file": str(file_path.relative_to(source)) if source.is_dir() else file_path.name, "games": file_count})
        for index, game in enumerate(games, start=1):
            game["index"] = index
        return jsonify({
            "files": len(files), "games_count": len(games),
            "headers_without_event": headers_without_event,
            "files_detail": files_detail, "games": games
        })

    @app.post("/api/browse")
    def api_browse():
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askdirectory(title="Escolha a pasta que contém os arquivos PGN")
            root.destroy()
            return jsonify({"path": selected or ""})
        except Exception as exc:
            return jsonify({"error": f"Seletor de pasta indisponível: {exc}"}), 500

    @app.post("/api/players")
    def api_players():
        payload = request.get_json(silent=True) or {}
        source = Path(payload.get("source") or DEFAULT_SOURCE).expanduser()
        files = pgn_files(source)
        if not files:
            return jsonify({"error": f"Nenhum PGN encontrado em {source}"}), 404
        counts: dict[str, int] = {}
        try:
            for file_path in files:
                with file_path.open("r", encoding="utf-8-sig", errors="replace") as handle:
                    while True:
                        headers = chess.pgn.read_headers(handle)
                        if headers is None:
                            break
                        for name in (headers.get("White", "").strip(), headers.get("Black", "").strip()):
                            if name and name not in ("?", "Unknown"):
                                counts[name] = counts.get(name, 0) + 1
            players = [{"name": name, "games": count} for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0].casefold()))]
            return jsonify({"players": players, "count": len(players), "files": len(files)})
        except Exception as exc:
            return jsonify({"error": f"Falha ao ler jogadores dos PGNs: {exc}"}), 500

    @app.post("/api/analyze")
    def api_analyze():
        global ANALYSIS_THREAD
        payload = request.get_json(silent=True) or {}
        source = Path(payload.get("source") or DEFAULT_SOURCE).expanduser()
        with ANALYSIS_LOCK:
            if ANALYSIS_THREAD is not None and ANALYSIS_THREAD.is_alive():
                return jsonify({"error": "Já existe uma análise em andamento."}), 409
            files = pgn_files(source)
            if not files:
                return jsonify({"error": f"Nenhum PGN encontrado em {source}"}), 404
            ensure_dirs()
            def update(data):
                temp = ANALYSIS_STATUS_FILE.with_suffix(".tmp")
                temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                temp.replace(ANALYSIS_STATUS_FILE)
            # Limpa o resultado anterior ANTES de iniciar a thread.
            # Sem isso, o navegador pode consultar /api/analyze-status imediatamente,
            # receber o JSON completed da análise antiga e encerrar o polling
            # exibindo os números antigos (ex.: 175 partidas).
            update({"state": "running", "phase": "starting", "percent": 0,
                    "file_number": 0, "files_total": len(files), "games_read": 0,
                    "invalid_games": 0, "source": str(source),
                    "message": f"Iniciando nova análise de: {source}"})
            def worker():
                try:
                    result = inspect_collection(source, progress=update)
                    update({"state": "completed", "phase": "completed", "percent": 100,
                            "message": "Análise estatística concluída.", "result": result,
                            "source": str(source), "games_read": result["games"],
                            "invalid_games": result["invalid_games"],
                            "file_number": result["files"], "files_total": result["files"],
                            "elapsed_seconds": result["elapsed_seconds"]})
                except Exception as exc:
                    update({"state": "error", "phase": "error", "message": "Erro durante a análise",
                            "source": str(source), "error": str(exc)})
            ANALYSIS_THREAD = threading.Thread(target=worker, daemon=True)
            ANALYSIS_THREAD.start()
        return jsonify({"state": "running", "message": "Análise iniciada em segundo plano."}), 202

    @app.get("/api/analyze-status")
    def api_analyze_status():
        if ANALYSIS_STATUS_FILE.exists():
            try:
                return jsonify(json.loads(ANALYSIS_STATUS_FILE.read_text(encoding="utf-8")))
            except Exception:
                pass
        return jsonify({"state": "idle", "percent": 0, "message": "Nenhuma análise executada."})

    @app.post("/api/prepare")
    def api_prepare():
        global PREPARE_THREAD
        payload = request.get_json(silent=True) or {}
        source = Path(payload.get("source") or DEFAULT_SOURCE).expanduser()
        with OPERATION_LOCK:
            if PREPARE_THREAD is not None and PREPARE_THREAD.is_alive():
                return jsonify({"error":"Já existe uma preparação em andamento."}),409
            def worker():
                try:
                    write_operation_status(state="running",phase="starting",percent=0,message="Iniciando leitura dos PGNs",file_number=0,files_total=0,games_read=0,games_imported=0,positions=0)
                    manifest=prepare_dataset(source,{},progress=write_operation_status)
                    write_operation_status(state="completed",phase="completed",percent=100,message="Dataset preparado com sucesso",manifest=manifest,positions=sum(v["positions"] for v in manifest["split"].values()),games_read=manifest["games_read"],games_imported=manifest["games_imported"],files_total=manifest["files"])
                except Exception as exc:
                    write_operation_status(state="error",phase="error",message="Erro durante a preparação",error=str(exc))
            PREPARE_THREAD=threading.Thread(target=worker,daemon=True)
            PREPARE_THREAD.start()
        return jsonify({"state":"running","message":"Preparação iniciada. O progresso será atualizado automaticamente."}),202

    @app.get("/api/progress")
    def api_progress():
        if OPERATION_STATUS_FILE.exists():
            try:return jsonify(json.loads(OPERATION_STATUS_FILE.read_text(encoding="utf-8")))
            except Exception:pass
        return jsonify({"state":"idle","percent":0,"message":"Nenhuma preparação em andamento."})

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

    @app.get("/api/models")
    def api_models():
        ensure_dirs()
        models = []
        for path in sorted(MODEL_DIR.glob("*"), key=lambda item: item.stat().st_mtime, reverse=True):
            if path.is_file() and path.suffix.lower() in (".pt", ".pth", ".ckpt"):
                stat = path.stat()
                models.append({
                    "name": path.name,
                    "size_mb": round(stat.st_size / (1024 * 1024), 2),
                    "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
                })
        return jsonify({"models": models})

    @app.post("/api/purge")
    def api_purge():
        """Para o processo de treino e apaga todos os artefatos do experimento."""
        global TRAINING_PROCESS
        stopped = False
        with PROCESS_LOCK:
            process = TRAINING_PROCESS
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                    process.wait(timeout=8)
                    stopped = True
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=8)
                    stopped = True
                except Exception as exc:
                    return jsonify({"error": f"Não foi possível encerrar o treinamento: {exc}"}), 500
            TRAINING_PROCESS = None

        # Só remove artefatos depois de confirmar que o processo terminou,
        # evitando que um checkpoint incompleto seja recriado durante a limpeza.
        deleted_models = 0
        if MODEL_DIR.exists():
            for item in list(MODEL_DIR.iterdir()):
                if item.is_file():
                    item.unlink()
                    deleted_models += 1
                elif item.is_dir():
                    shutil.rmtree(item)
                    deleted_models += 1

        deleted_experiment_files = 0
        for folder in (DATASET_DIR, RUNTIME_DIR):
            if folder.exists():
                deleted_experiment_files += sum(1 for p in folder.rglob("*") if p.is_file())
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)

        ensure_dirs()
        STATUS_FILE.write_text(json.dumps({
            "state": "idle", "overall_percent": 0,
            "message": "Treinamento cancelado. Todos os modelos e dados do experimento foram apagados."
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        write_operation_status(state="idle", phase="idle", percent=0,
                               message="Experimento limpo. Nenhuma preparação em andamento.",
                               games_read=0, games_imported=0, positions=0)
        ANALYSIS_STATUS_FILE.write_text(json.dumps({
            "state": "idle", "percent": 0, "message": "Análise reiniciada após limpeza."
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return jsonify({
            "state": "purged", "training_stopped": stopped,
            "models_deleted": deleted_models,
            "experiment_files_deleted": deleted_experiment_files,
            "message": "Limpeza concluída. Todos os checkpoints (inclusive incompletos), datasets, métricas e logs foram removidos. PGNs originais preservados."
        })

    @app.post("/api/reset")
    def api_reset():
        global TRAINING_PROCESS
        payload = request.get_json(silent=True) or {}
        delete_models = bool(payload.get("delete_models", False))
        with PROCESS_LOCK:
            if TRAINING_PROCESS is not None and TRAINING_PROCESS.poll() is None:
                return jsonify({"error": "Não é possível limpar enquanto há treinamento em execução."}), 409
        for folder in (DATASET_DIR, RUNTIME_DIR):
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)
        if delete_models:
            for path in MODEL_DIR.iterdir():
                if path.is_file() and path.suffix.lower() in (".pt", ".pth", ".ckpt"):
                    path.unlink()
        return jsonify({
            "state": "reset",
            "models_deleted": delete_models,
            "message": "Experimento limpo. PGNs originais preservados. " +
                       ("Todos os checkpoints foram apagados." if delete_models else "Modelos existentes preservados.")
        })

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
    p_prepare = sub.add_parser("prepare", help="Importa todas as partidas PGN válidas, sem filtros")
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
        result = prepare_dataset(Path(args.source).expanduser(), {})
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
