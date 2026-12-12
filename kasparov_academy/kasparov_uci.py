#!/usr/bin/env python3
"""Motor UCI da Academia Kasparov (PyTorch, CPU).

Protocolo UCI persistente para Arena e outros clientes. A rede atual é uma
policy CNN de um passo: seleciona o maior logit entre os lances legais.
Não implementa busca minimax/Alpha-Beta nem value head.
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

import chess
import torch
from torch import nn

from academy import MODEL_FILE, board_to_tensor


class ResidualBlock(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.layers(x))


class KasparovPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(18, 32, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(ResidualBlock(32), ResidualBlock(32))
        self.policy = nn.Sequential(
            nn.Conv2d(32, 16, 1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(16 * 64, 4096),
        )

    def forward(self, x):
        return self.policy(self.body(self.stem(x)))


def move_index(move: chess.Move) -> int:
    # Mantém exatamente a codificação usada no treinamento.
    return move.from_square * 64 + move.to_square


def parse_position(tokens: list[str]) -> chess.Board:
    if not tokens:
        raise ValueError("Comando position incompleto.")
    if tokens[0] == "startpos":
        board = chess.Board()
        if len(tokens) == 1:
            rest = []
        elif tokens[1] == "moves":
            rest = tokens[2:]
        else:
            raise ValueError("Após startpos, esperado 'moves' seguido dos lances.")
    elif tokens[0] == "fen":
        try:
            marker = tokens.index("moves")
            fen_tokens, rest = tokens[1:marker], tokens[marker + 1:]
        except ValueError:
            fen_tokens, rest = tokens[1:], []
        if len(fen_tokens) != 6:
            raise ValueError("FEN deve conter os seis campos.")
        board = chess.Board(" ".join(fen_tokens))
    else:
        raise ValueError("Use position startpos ou position fen.")
    for uci_move in rest:
        move = chess.Move.from_uci(uci_move)
        if move not in board.legal_moves:
            raise ValueError(f"Lance ilegal na sequência position: {uci_move}")
        board.push(move)
    return board


class UCIEngine:
    def __init__(self, weights: Path, threads: int):
        self.weights = weights.resolve()
        self.threads = max(1, threads)
        self.model: KasparovPolicy | None = None
        self.model_lock = threading.Lock()
        self.epoch: object = "?"
        self.accuracy: object = "?"
        self.board = chess.Board()
        self.lock = threading.RLock()
        self.output_lock = threading.Lock()
        self.active_id = 0
        self.active_stop: threading.Event | None = None
        self.active_fallback = "0000"
        self.closed = False

    def out(self, line: str) -> None:
        # stdout é reservado exclusivamente às mensagens UCI.
        with self.output_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    def info(self, message: str) -> None:
        clean = str(message).replace("\r", " ").replace("\n", " ")
        self.out("info string " + clean)

    def load_model(self) -> None:
        if self.model is not None:
            return
        with self.model_lock:
            if self.model is not None:
                return
            if not self.weights.is_file():
                raise FileNotFoundError(f"Checkpoint não encontrado: {self.weights}")
            torch.set_num_threads(self.threads)
            try:
                payload = torch.load(
                    str(self.weights), map_location="cpu", weights_only=False
                )
            except TypeError:
                payload = torch.load(str(self.weights), map_location="cpu")
            if payload.get("architecture") != "KasparovPolicyCNN-18x8x8":
                raise RuntimeError("Checkpoint não é KasparovPolicyCNN-18x8x8.")
            model = KasparovPolicy().cpu()
            model.load_state_dict(payload["model_state_dict"], strict=True)
            model.eval()
            self.epoch = payload.get("epoch", "?")
            self.accuracy = payload.get("best_validation_accuracy", "?")
            self.model = model

    def cancel_search(self, send_fallback: bool = False) -> None:
        with self.lock:
            if self.active_stop is None:
                return
            fallback = self.active_fallback
            self.active_stop.set()
            self.active_stop = None
            self.active_id += 1
        if send_fallback:
            self.out("bestmove " + fallback)

    def choose_move(self, board: chess.Board) -> tuple[chess.Move, float]:
        self.load_model()
        legal = list(board.legal_moves)
        if not legal:
            raise RuntimeError("A posição não possui movimentos legais.")
        assert self.model is not None
        with torch.inference_mode():
            logits = self.model(board_to_tensor(board.fen()).unsqueeze(0))[0]
            ranked = []
            for move in legal:
                score = float(logits[move_index(move)].item())
                # A codificação de treinamento ainda não distingue promoções.
                queen = 1 if move.promotion == chess.QUEEN else 0
                ranked.append((score, queen, move))
        score, _, move = max(ranked, key=lambda item: (item[0], item[1]))
        return move, score

    def start_search(self, tokens: list[str]) -> None:
        self.cancel_search()
        with self.lock:
            board = self.board.copy()
            legal = list(board.legal_moves)
            searchmoves: list[str] | None = None
            if "searchmoves" in tokens:
                at = tokens.index("searchmoves")
                searchmoves = []
                for token in tokens[at + 1:]:
                    try:
                        chess.Move.from_uci(token)
                    except ValueError:
                        break
                    searchmoves.append(token)
                legal = [m for m in legal if m.uci() in searchmoves]

            if not legal:
                self.out("bestmove 0000")
                return

            fallback = legal[0].uci()
            self.active_id += 1
            job_id = self.active_id
            stop_event = threading.Event()
            self.active_stop = stop_event
            self.active_fallback = fallback

        def calculate() -> None:
            try:
                move, score = self.choose_move(board)
                selected = move.uci() if move in legal else fallback
                self.out(
                    f"info depth 1 string policy_logit {score:.5f} "
                    f"epoch {self.epoch} val_accuracy {self.accuracy}"
                )
            except Exception as exc:
                self.info(f"Falha na inferência: {exc}")
                selected = fallback

            with self.lock:
                if self.closed or stop_event.is_set() or self.active_id != job_id:
                    return
                self.active_stop = None
            self.out("bestmove " + selected)

        threading.Thread(
            target=calculate,
            name=f"kasparov-uci-search-{job_id}",
            daemon=True,
        ).start()

    def set_option(self, tokens: list[str]) -> None:
        if not tokens or tokens[0].lower() != "name":
            self.info("setoption inválido.")
            return
        lower = [token.lower() for token in tokens]
        try:
            value_at = lower.index("value")
            name = " ".join(tokens[1:value_at]).strip().lower()
            value = " ".join(tokens[value_at + 1:]).strip()
        except ValueError:
            name = " ".join(tokens[1:]).strip().lower()
            value = ""
        if name == "threads":
            try:
                new_threads = int(value)
                if not 1 <= new_threads <= 16:
                    raise ValueError
            except ValueError:
                self.info("Threads deve ser um inteiro entre 1 e 16.")
                return
            self.threads = new_threads
            if self.model is not None:
                torch.set_num_threads(self.threads)
            self.info(f"Threads ajustado para {self.threads}.")
        else:
            self.info(f"Opção não reconhecida: {name}")

    def handle(self, raw: str) -> bool:
        parts = raw.strip().split()
        if not parts:
            return True
        command, tokens = parts[0].lower(), parts[1:]

        if command == "uci":
            self.out("id name WMK Kasparov Policy CNN")
            self.out("id author Walney Moreira Klein")
            self.out("option name Threads type spin default 2 min 1 max 16")
            self.out("uciok")
        elif command == "isready":
            self.out("readyok")
        elif command == "setoption":
            self.set_option(tokens)
        elif command == "ucinewgame":
            self.cancel_search()
            with self.lock:
                self.board = chess.Board()
        elif command == "position":
            try:
                new_board = parse_position(tokens)
                self.cancel_search()
                with self.lock:
                    self.board = new_board
            except Exception as exc:
                self.info(f"position inválido: {exc}")
        elif command == "go":
            self.start_search(tokens)
        elif command == "stop":
            self.cancel_search(send_fallback=True)
        elif command == "ponderhit":
            # Ponder não é implementado; o comando é aceito sem encerrar o motor.
            pass
        elif command == "debug":
            pass
        elif command == "register":
            self.info("Registro UCI não necessário.")
        elif command == "quit":
            self.cancel_search()
            with self.lock:
                self.closed = True
            return False
        else:
            self.info(f"Comando desconhecido: {command}")
        return True

    def run(self) -> int:
        try:
            for line in sys.stdin:
                if not self.handle(line):
                    break
        finally:
            self.cancel_search()
            with self.lock:
                self.closed = True
        return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="WMK Kasparov Policy UCI")
    parser.add_argument("--weights", type=Path, default=MODEL_FILE)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1 or args.threads > 16:
        parser.error("--threads deve estar entre 1 e 16.")
    engine = UCIEngine(args.weights, args.threads)
    return engine.run()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
