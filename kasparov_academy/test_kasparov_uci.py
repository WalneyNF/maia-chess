#!/usr/bin/env python3
"""Smoke test UCI real usando o checkpoint local da Kasparov Academy.

Execute dentro de kasparov_academy com:
  .venv\\Scripts\\python.exe test_kasparov_uci.py
"""
from __future__ import annotations

import queue
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "kasparov_uci.py"
WEIGHTS = ROOT / "models" / "kasparov_policy.pt"
TIMEOUT = 180


def main() -> int:
    if not WEIGHTS.is_file():
        print(f"ERRO: checkpoint não encontrado: {WEIGHTS}", file=sys.stderr)
        return 2

    command = [
        sys.executable, "-u", str(ENGINE),
        "--weights", str(WEIGHTS),
        "--threads", "2",
    ]
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    lines: queue.Queue[str | None] = queue.Queue()

    def reader() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            lines.put(line.rstrip("\r\n"))
        lines.put(None)

    threading.Thread(target=reader, daemon=True).start()

    def send(command_text: str) -> None:
        assert process.stdin is not None
        process.stdin.write(command_text + "\n")
        process.stdin.flush()

    def wait_for(predicate, description: str) -> list[str]:
        collected: list[str] = []
        while True:
            try:
                line = lines.get(timeout=TIMEOUT)
            except queue.Empty as exc:
                raise TimeoutError(f"Tempo esgotado aguardando {description}.") from exc
            if line is None:
                raise RuntimeError(f"Motor encerrou antes de {description}. Saída: {collected[-20:]}")
            print(line)
            collected.append(line)
            if "info string Falha na busca:" in line:
                raise RuntimeError(line)
            if predicate(line):
                return collected

    try:
        send("uci")
        uci_lines = wait_for(lambda line: line == "uciok", "uciok")
        required = (
            "option name MultiPV", "option name Move Overhead",
            "option name SyzygyPath", "option name Use Neural Policy",
            "option name WeightsFile", "option name Policy Cache Size",
            "option name Clear Hash", "option name Use Mobility Evaluation",
            "option name Use King Safety Evaluation",
            "option name Use Pawn Structure Evaluation",
        )
        for option in required:
            if not any(option in line for line in uci_lines):
                raise RuntimeError(f"Opção UCI ausente: {option}")

        send("isready")
        wait_for(lambda line: line == "readyok", "readyok")

        send("setoption name Threads value 2")
        send("setoption name Hash value 64")
        send("setoption name Search Depth value 4")
        send("setoption name Quiescence Depth value 4")
        send("setoption name MultiPV value 2")
        send("setoption name Move Overhead value 150")
        send("setoption name Draw Score value 0")
        send("setoption name Use Mobility Evaluation value false")
        send("setoption name Use King Safety Evaluation value false")
        send("setoption name Use Pawn Structure Evaluation value true")
        send("setoption name Policy Cache Size value 1024")
        send("setoption name Clear Hash")
        send("setoption name Use Neural Policy value true")
        send("position startpos")
        send("go depth 2")
        search_lines = wait_for(lambda line: line.startswith("bestmove "), "bestmove")

        if not any("info depth 1" in line for line in search_lines):
            raise RuntimeError("A busca terminou sem informar profundidade 1.")
        if not any("multipv 2" in line for line in search_lines):
            raise RuntimeError("MultiPV=2 não produziu a segunda variante.")
        bestmove = next(line for line in search_lines if line.startswith("bestmove "))
        if bestmove.strip() == "bestmove 0000":
            raise RuntimeError("O motor retornou bestmove 0000 na posição inicial.")

        print("\nSUCESSO: checkpoint carregado, opções UCI aceitas e busca retornou lance.")
        return 0
    except Exception as exc:
        print(f"\nFALHA NO TESTE: {exc}", file=sys.stderr)
        return 1
    finally:
        if process.poll() is None:
            try:
                send("quit")
                process.wait(timeout=5)
            except Exception:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
