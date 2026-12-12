#!/usr/bin/env python3
"""UCI adapter for the experimental KasparovPolicy checkpoint."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import chess
import torch
from torch import nn
from academy import board_to_tensor, MODEL_FILE

class ResidualBlock(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels))
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(x + self.layers(x))

class KasparovPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(18, 32, 3, padding=1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(ResidualBlock(32), ResidualBlock(32))
        self.policy = nn.Sequential(nn.Conv2d(32, 16, 1), nn.ReLU(inplace=True),
                                    nn.Flatten(), nn.Linear(16 * 64, 4096))
    def forward(self, x):
        return self.policy(self.body(self.stem(x)))

def move_index(move):
    return move.from_square * 64 + move.to_square

class Player:
    def __init__(self, checkpoint, threads):
        torch.set_num_threads(max(1, threads))
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
        if payload.get("architecture") != "KasparovPolicyCNN-18x8x8":
            raise RuntimeError("Checkpoint não é KasparovPolicyCNN-18x8x8.")
        self.model = KasparovPolicy().cpu()
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.eval()
        self.epoch = payload.get("epoch", "?")
        self.accuracy = payload.get("best_validation_accuracy", "?")

    @torch.inference_mode()
    def choose(self, board):
        legal = list(board.legal_moves)
        if not legal:
            raise RuntimeError("A posição não possui movimentos legais.")
        logits = self.model(board_to_tensor(board.fen()).unsqueeze(0))[0]
        ranked = []
        for move in legal:
            score = float(logits[move_index(move)].item())
            # Promoções não são diferenciadas no alvo atual; preferir dama.
            queen = 1 if move.promotion == chess.QUEEN else 0
            ranked.append((score, queen, move))
        score, _, move = max(ranked, key=lambda item: (item[0], item[1]))
        return move, score

def parse_position(tokens):
    if not tokens:
        raise ValueError("Comando position incompleto.")
    if tokens[0] == "startpos":
        board, rest = chess.Board(), tokens[1:]
    elif tokens[0] == "fen":
        if "moves" in tokens:
            at = tokens.index("moves")
            fen, rest = " ".join(tokens[1:at]), tokens[at + 1:]
        else:
            fen, rest = " ".join(tokens[1:]), []
        board = chess.Board(fen)
    else:
        raise ValueError("Use position startpos ou position fen.")
    for move in rest:
        board.push_uci(move)
    return board

def main():
    parser = argparse.ArgumentParser(description="Kasparov Policy UCI")
    parser.add_argument("--weights", type=Path, default=MODEL_FILE)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not args.weights.is_file():
        print(f"info string Checkpoint não encontrado: {args.weights}", flush=True)
        return 2
    try:
        player = Player(args.weights, args.threads)
    except Exception as exc:
        print(f"info string Falha ao carregar checkpoint: {exc}", flush=True)
        return 2
    board = chess.Board()
    for raw in sys.stdin:
        parts = raw.strip().split()
        if not parts:
            continue
        cmd = parts[0].lower()
        try:
            if cmd == "uci":
                print("id name Kasparov Policy CNN Experimental")
                print("id author Walney Moreira Klein")
                print("uciok", flush=True)
            elif cmd == "isready":
                print("readyok", flush=True)
            elif cmd == "ucinewgame":
                board = chess.Board()
            elif cmd == "position":
                board = parse_position(parts[1:])
            elif cmd == "go":
                move, score = player.choose(board)
                print(f"info depth 1 string policy_logit {score:.5f} epoch {player.epoch} val_accuracy {player.accuracy}", flush=True)
                print(f"bestmove {move.uci()}", flush=True)
            elif cmd == "quit":
                break
        except Exception as exc:
            print(f"info string Erro UCI: {exc}", flush=True)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
