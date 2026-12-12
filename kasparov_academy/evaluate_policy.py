#!/usr/bin/env python3
"""Evaluate the Kasparov policy on the held-out test split using legal moves."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import chess
import torch
from torch import nn
from academy import board_to_tensor, move_index, DATASET_DIR, MODEL_FILE, RUNTIME_DIR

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=MODEL_FILE)
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR / "test.jsonl")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not args.weights.is_file() or not args.dataset.is_file():
        raise SystemExit("Checkpoint ou test.jsonl não encontrado.")
    torch.set_num_threads(max(1, args.threads))
    payload = torch.load(str(args.weights), map_location="cpu", weights_only=False)
    if payload.get("architecture") != "KasparovPolicyCNN-18x8x8":
        raise SystemExit("Arquitetura do checkpoint incompatível.")
    model = KasparovPolicy().cpu()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    count = top1 = top3 = top5 = skipped = 0
    nll_sum = 0.0
    with args.dataset.open("r", encoding="utf-8") as handle, torch.inference_mode():
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            board = chess.Board(row["fen"])
            target = move_index(row["uci"])
            legal_classes = sorted({move_index(move) for move in board.legal_moves})
            if target not in legal_classes or not legal_classes:
                skipped += 1
                continue
            logits = model(board_to_tensor(row["fen"]).unsqueeze(0))[0]
            legal_idx = torch.tensor(legal_classes, dtype=torch.long)
            legal_logits = logits[legal_idx]
            target_pos = legal_classes.index(target)
            log_probs = torch.log_softmax(legal_logits, dim=0)
            order = torch.argsort(legal_logits, descending=True)
            count += 1
            top1 += int(int(order[0]) == target_pos)
            top3 += int(target_pos in order[:min(3, len(order))].tolist())
            top5 += int(target_pos in order[:min(5, len(order))].tolist())
            nll_sum += float(-log_probs[target_pos].item())
    if not count:
        raise SystemExit("Nenhuma posição válida no conjunto de teste.")
    report = {
        "checkpoint": str(args.weights),
        "architecture": payload["architecture"],
        "epoch": payload.get("epoch"),
        "test_positions": count,
        "skipped_positions": skipped,
        "legal_policy_top1": top1 / count,
        "legal_policy_top3": top3 / count,
        "legal_policy_top5": top5 / count,
        "legal_policy_nll": nll_sum / count,
        "interpretation": "Métricas de imitação em lances legais; não representam Elo.",
    }
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    output = RUNTIME_DIR / "evaluation_report.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Relatório salvo em: {output}")

if __name__ == "__main__":
    main()
