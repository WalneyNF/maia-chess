#!/usr/bin/env python3
"""Motor UCI da Academia Kasparov (PyTorch, CPU).

Protocolo UCI persistente para Arena e outros clientes. A CNN original é usada
para ordenar lances dentro de uma busca Negamax/Alpha-Beta. A avaliação das folhas
é heurística; o checkpoint ainda não possui uma Value Head.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import chess
import chess.syzygy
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


def is_passed_pawn(board: chess.Board, square: chess.Square) -> bool:
    """Retorna True se não existe peão adversário à frente nas colunas adjacentes."""
    piece = board.piece_at(square)
    if piece is None or piece.piece_type != chess.PAWN:
        return False
    file_ = chess.square_file(square)
    rank = chess.square_rank(square)
    enemy_pawns = board.pieces(chess.PAWN, not piece.color)
    for enemy_square in enemy_pawns:
        enemy_file = chess.square_file(enemy_square)
        enemy_rank = chess.square_rank(enemy_square)
        if abs(enemy_file - file_) <= 1:
            if piece.color == chess.WHITE and enemy_rank > rank:
                return False
            if piece.color == chess.BLACK and enemy_rank < rank:
                return False
    return True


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



class SearchStopped(Exception):
    pass


class Searcher:
    """Negamax/Alpha-Beta com iterative deepening e quiescence search."""

    VALUES = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 335,
              chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
    MATE = 30000

    def __init__(self, engine, board, stop_event, depth, movetime, nodes_limit):
        self.engine, self.board, self.stop = engine, board.copy(), stop_event
        self.depth, self.movetime, self.nodes_limit = depth, movetime, nodes_limit
        self.started = time.monotonic()
        self.nodes = 0
        self.seldepth = 0
        self.tt = self.engine.tt
        self.policy_cache = {}
        self.killers = {}
        self.history = {}

    def check(self, ply):
        if self.stop.is_set():
            raise SearchStopped()
        if self.nodes_limit is not None and self.nodes >= self.nodes_limit:
            raise SearchStopped()
        if self.movetime is not None and (time.monotonic()-self.started)*1000 >= self.movetime:
            raise SearchStopped()

    def evaluate(self, board):
        score = 0
        for sq, piece in board.piece_map().items():
            sign = 1 if piece.color == chess.WHITE else -1
            value = self.VALUES[piece.piece_type] if self.engine.use_material else 0
            file_, rank = chess.square_file(sq), chess.square_rank(sq)
            rr = rank if piece.color == chess.WHITE else 7-rank
            center = max(0, 7-(abs(file_-3.5)+abs(rank-3.5)))
            positional = 0
            if not self.engine.use_positional:
                score += sign * value
                continue
            if piece.piece_type == chess.PAWN:
                positional = rr*7 + (8 if file_ in (3,4) else 0)
            elif piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                positional = int(center*6)
            elif piece.piece_type == chess.QUEEN:
                positional = int(center*2)
            elif piece.piece_type == chess.KING and len(board.piece_map()) <= 12:
                positional = int(center*5)
            score += sign*(value+positional)
        for color, sign in ((chess.WHITE,1),(chess.BLACK,-1)):
            if self.engine.use_positional and len(board.pieces(chess.BISHOP,color)) >= 2:
                score += sign*28
        if self.engine.use_pawn_structure:
            for color, sign in ((chess.WHITE,1),(chess.BLACK,-1)):
                pawns=board.pieces(chess.PAWN,color)
                files=[chess.square_file(sq) for sq in pawns]
                for file_no in range(8):
                    count=files.count(file_no)
                    if count>1: score -= sign*(count-1)*self.engine.pawn_structure_weight
                for sq in pawns:
                    file_no=chess.square_file(sq)
                    if not any(abs(file_no-other)<=1 for other in files if other!=file_no):
                        score -= sign*self.engine.pawn_structure_weight
                    if is_passed_pawn(board,sq):
                        advance=chess.square_rank(sq) if color==chess.WHITE else 7-chess.square_rank(sq)
                        score += sign*advance*self.engine.pawn_structure_weight//2
        if self.engine.use_king_safety:
            for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
                king = board.king(color)
                if king is None:
                    continue
                # Avalia a pressão sobre a casa do rei e sua vizinhança.
                # O limite por casa evita que uma única casa superataque a
                # avaliação e mantém o custo previsível durante a busca.
                king_zone = chess.SquareSet(
                    chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
                )
                pressure = 0
                for zone_square in king_zone:
                    pressure += min(
                        2, len(board.attackers(not color, zone_square))
                    )
                score -= sign * pressure * self.engine.king_safety_weight
        if self.engine.use_mobility:
            # Mobilidade estática por ataques das peças. Não invertemos
            # board.turn nem consultamos LegalMoveGenerator: trocar apenas
            # o lado a jogar cria estados artificiais (especialmente em
            # xeque e en passant) e pode quebrar a avaliação no Arena.
            white_mobility = 0
            black_mobility = 0
            for color in (chess.WHITE, chess.BLACK):
                own_occupancy = board.occupied_co[color]
                mobility = 0
                for square in board.pieces(chess.PAWN, color):
                    mobility += len(
                        board.attacks(square) & ~own_occupancy
                    )
                for piece_type in (
                    chess.KNIGHT, chess.BISHOP, chess.ROOK,
                    chess.QUEEN, chess.KING
                ):
                    for square in board.pieces(piece_type, color):
                        mobility += len(
                            board.attacks(square) & ~own_occupancy
                        )
                if color == chess.WHITE:
                    white_mobility = mobility
                else:
                    black_mobility = mobility
            score += (
                (white_mobility - black_mobility)
                * self.engine.mobility_weight
            )
        return score if board.turn == chess.WHITE else -score

    def terminal(self, board, ply):
        if board.is_checkmate(): return -self.MATE+ply
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_fifty_moves() or board.is_repetition(3):
            return self.engine.draw_score
        return None

    def policy(self, board):
        if not self.engine.use_neural_policy: return {}
        key=board.fen()
        if key in self.policy_cache: return self.policy_cache[key]
        model=self.engine.model
        if model is None: return {}
        try:
            with torch.inference_mode():
                logits = model(board_to_tensor(board).unsqueeze(0))[0]
                values = logits.tolist()
                scores = {
                    move_index(move): float(values[move_index(move)])
                    for move in board.legal_moves
                }
            limit=self.engine.policy_cache_size
            if limit > 0:
                if len(self.policy_cache)>=limit: self.policy_cache.clear()
                self.policy_cache[key]=scores
            return scores
        except Exception:
            return {}

    def ordered(self, board, moves, ttmove=None, ply=0):
        ps = (
            self.policy(board)
            if ply <= self.engine.neural_policy_max_ply
            else {}
        )
        def key(m):
            if ttmove and m.uci()==ttmove: return (2_000_000,0.0)
            tactical=0
            if board.is_capture(m):
                victim=board.piece_at(m.to_square)
                if board.is_en_passant(m): victim_value=100
                else: victim_value=self.VALUES[victim.piece_type] if victim else 0
                attacker=board.piece_at(m.from_square)
                attacker_value=self.VALUES[attacker.piece_type] if attacker else 0
                tactical=1_000_000+victim_value*10-attacker_value
            if m.promotion: tactical+=900_000+self.VALUES[m.promotion]
            if not tactical and not board.is_capture(m):
                killers=self.killers.get(ply,[])
                if m.uci() in killers: tactical += 500_000
                tactical += self.history.get((board.turn,m.from_square,m.to_square),0)
            return (tactical,ps.get(move_index(m),-1e9))
        return sorted(moves,key=key,reverse=True)

    def qsearch(self, board, alpha, beta, ply, qdepth):
        self.check(ply)
        self.nodes += 1
        self.seldepth = max(self.seldepth, ply)

        terminal = self.terminal(board, ply)
        if terminal is not None:
            return terminal

        tb_score = self.engine.probe_tablebase(board)
        if tb_score is not None:
            return tb_score

        in_check = board.is_check()
        if in_check:
            # Nunca usar stand-pat em xeque: o lado precisa responder com
            # um lance legal. A extensão continua até sair do xeque ou
            # alcançar uma posição terminal/repetida.
            moves = list(board.legal_moves)
        else:
            stand_pat = self.evaluate(board)
            if stand_pat >= beta:
                return beta
            alpha = max(alpha, stand_pat)
            if qdepth <= 0:
                return alpha
            moves = [
                move for move in board.legal_moves
                if board.is_capture(move) or move.promotion
            ]

        for move in self.ordered(board, moves, ply=ply):
            board.push(move)
            try:
                score = -self.qsearch(
                    board, -beta, -alpha, ply + 1, qdepth - 1
                )
            finally:
                board.pop()
            if score >= beta:
                return beta
            alpha = max(alpha, score)
        return alpha

    def search(self, board, depth, alpha, beta, ply):
        self.check(ply); self.nodes+=1; self.seldepth=max(self.seldepth,ply)
        terminal=self.terminal(board,ply)
        if terminal is not None: return terminal,[]
        if depth<=0: return self.qsearch(board,alpha,beta,ply,self.engine.qdepth),[]
        tb_score=self.engine.probe_tablebase(board)
        if tb_score is not None: return tb_score,[]
        key=board.fen(); entry=self.tt.get(key); ttmove=None
        if entry:
            td,ts,flag,ttmove=entry
            if td>=depth:
                if flag==0: return ts,([chess.Move.from_uci(ttmove)] if ttmove else [])
                if flag==1: alpha=max(alpha,ts)
                elif flag==2: beta=min(beta,ts)
                if alpha>=beta: return ts,([chess.Move.from_uci(ttmove)] if ttmove else [])
        original_alpha=alpha; original_beta=beta; best=-32000; bestmove=None; bestpv=[]
        moves=self.ordered(board,list(board.legal_moves),ttmove,ply)
        if not moves: return (-self.MATE+ply if board.is_check() else 0),[]
        for index, move in enumerate(moves):
            quiet = not board.is_capture(move) and not move.promotion
            board.push(move)
            try:
                if index == 0:
                    score,pv=self.search(board,depth-1,-beta,-alpha,ply+1); score=-score
                else:
                    score,pv=self.search(board,depth-1,-alpha-1,-alpha,ply+1); score=-score
                    if alpha < score < beta:
                        score,pv=self.search(board,depth-1,-beta,-alpha,ply+1); score=-score
            finally:
                board.pop()
            if score>best: best,bestmove,bestpv=score,move,[move]+pv
            alpha=max(alpha,score)
            if alpha>=beta:
                if quiet:
                    killers=self.killers.setdefault(ply,[])
                    if move.uci() not in killers:
                        killers.insert(0,move.uci())
                        del killers[2:]
                    side=board.turn
                    hkey=(side,move.from_square,move.to_square)
                    self.history[hkey]=min(200000,self.history.get(hkey,0)+depth*depth)
                break
        flag=2 if best<=original_alpha else (1 if best>=original_beta else 0)
        max_entries=max(2048,self.engine.hash_mb*2048)
        if len(self.tt)>max_entries: self.tt.clear()
        self.tt[key]=(depth,best,flag,bestmove.uci() if bestmove else None)
        return best,bestpv

    def run(self, root_moves):
        bestmove = root_moves[0]
        for depth in range(1, self.depth + 1):
            try:
                self.check(0)
                scored = []
                ordered = self.ordered(self.board, root_moves, bestmove.uci(), 0)
                root_alpha = -self.MATE
                for index, move in enumerate(ordered):
                    self.check(0)
                    self.board.push(move)
                    try:
                        if index == 0:
                            score, pv = self.search(
                                self.board, depth - 1, -self.MATE,
                                -root_alpha, 1
                            )
                            score = -score
                        else:
                            # PVS na raiz: primeiro testa com janela nula;
                            # reabre a janela somente se o lance superar alpha.
                            score, pv = self.search(
                                self.board, depth - 1, -root_alpha - 1,
                                -root_alpha, 1
                            )
                            score = -score
                            if root_alpha < score < self.MATE:
                                score, pv = self.search(
                                    self.board, depth - 1, -self.MATE,
                                    -root_alpha, 1
                                )
                                score = -score
                    finally:
                        self.board.pop()
                    scored.append((score, move, [move] + pv))
                    root_alpha = max(root_alpha, score)

                scored.sort(key=lambda item: item[0], reverse=True)
            except SearchStopped:
                break

            if scored:
                bestmove = scored[0][1]
                elapsed = max(0.001, time.monotonic() - self.started)
                for index, (score, move, pv) in enumerate(
                    scored[:self.engine.multipv], 1
                ):
                    pvtext = " ".join(move.uci() for move in pv)
                    self.engine.out(
                        f"info depth {depth} seldepth {self.seldepth} "
                        f"multipv {index} score cp {score} nodes {self.nodes} "
                        f"nps {int(self.nodes / elapsed)} "
                        f"time {int(elapsed * 1000)} pv {pvtext}"
                    )
        return bestmove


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
        self.hash_mb = 64
        self.tt = {}
        self.policy_cache_size = 1024
        self.use_material = True
        self.use_positional = True
        self.use_mobility = False
        self.use_king_safety = True
        self.use_pawn_structure = True
        self.mobility_weight = 2
        self.king_safety_weight = 12
        self.pawn_structure_weight = 10
        # Limite alto: em buscas por tempo, o relógio UCI encerra a pesquisa.
        self.search_depth = 64
        self.qdepth = 6
        self.use_neural_policy = True
        self.neural_policy_max_ply = 2
        self.multipv = 1
        self.move_overhead_ms = 150
        self.draw_score = 0
        self.syzygy_path = None
        self.tablebase = None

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

    def order_root_moves(self, board, moves, previous_best):
        ordered=list(moves)
        if previous_best in ordered:
            ordered.remove(previous_best)
            ordered.insert(0,previous_best)
        return ordered

    def probe_tablebase(self, board):
        if self.tablebase is None:
            return None
        if len(board.piece_map()) > 7:
            return None
        try:
            wdl=self.tablebase.probe_wdl(board)
            if wdl > 0: return 20000 + wdl * 100
            if wdl < 0: return -20000 + wdl * 100
            return self.draw_score
        except (KeyError, ValueError, chess.syzygy.MissingTableError):
            return None

    def cancel_search(self) -> None:
        with self.lock:
            if self.active_stop is not None:
                self.active_stop.set()
                self.active_stop = None
                self.active_id += 1

    def choose_move(self, board: chess.Board) -> tuple[chess.Move, float]:
        self.load_model()
        legal = list(board.legal_moves)
        if not legal:
            raise RuntimeError("A posição não possui movimentos legais.")
        assert self.model is not None
        with torch.inference_mode():
            logits = self.model(board_to_tensor(board).unsqueeze(0))[0]
            values = logits.tolist()
            ranked = []
            for move in legal:
                score = float(values[move_index(move)])
                # A codificação de treinamento ainda não distingue promoções.
                queen = 1 if move.promotion == chess.QUEEN else 0
                ranked.append((score, queen, move))
        score, _, move = max(ranked, key=lambda item: (item[0], item[1]))
        return move, score

    def start_search(self, tokens: list[str]) -> None:
        self.cancel_search()
        with self.lock:
            board=self.board.copy()
            legal=list(board.legal_moves)
            if "searchmoves" in tokens:
                at=tokens.index("searchmoves"); allowed=[]
                for token in tokens[at+1:]:
                    try: move=chess.Move.from_uci(token)
                    except ValueError: break
                    if move in legal: allowed.append(move)
                legal=allowed
            if not legal:
                self.out("bestmove 0000"); return
            fallback=legal[0].uci()
            self.active_id+=1; job_id=self.active_id
            stop_event=threading.Event()
            self.active_stop=stop_event; self.active_fallback=fallback
        values={}
        infinite="infinite" in [t.lower() for t in tokens]
        i=0
        while i<len(tokens):
            t=tokens[i].lower()
            if t in ("depth","nodes","movetime","wtime","btime","winc","binc","movestogo") and i+1<len(tokens):
                try: values[t]=int(tokens[i+1])
                except ValueError: pass
                i+=2
            else: i+=1
        depth=max(1,min(64,values.get("depth",self.search_depth)))
        movetime=values.get("movetime")
        if movetime is None and not infinite:
            remaining=values.get("wtime" if board.turn==chess.WHITE else "btime")
            inc=values.get("winc" if board.turn==chess.WHITE else "binc",0)
            if remaining is not None:
                movetime=max(20,min(remaining//max(1,values.get("movestogo",30))+inc*3//4,max(20,remaining//3))-self.move_overhead_ms)
        nodes_limit=values.get("nodes")
        if infinite and "depth" not in values: depth=64

        def calculate():
            selected=fallback
            try:
                self.load_model()
                selected=Searcher(self,board,stop_event,depth,None if infinite else movetime,nodes_limit).run(legal).uci()
            except SearchStopped:
                pass
            except Exception as exc:
                self.info(f"Falha na busca: {exc}")
            with self.lock:
                if self.closed or self.active_id!=job_id: return
                self.active_stop=None
            self.out("bestmove "+selected)
        threading.Thread(target=calculate,name=f"kasparov-search-{job_id}",daemon=True).start()

    def set_option(self, tokens: list[str]) -> None:
        if not tokens or tokens[0].lower()!="name":
            self.info("setoption inválido."); return
        lower=[t.lower() for t in tokens]
        try:
            at=lower.index("value"); name=" ".join(tokens[1:at]).strip().lower(); value=" ".join(tokens[at+1:]).strip()
            if name == "multipv":
                name = "multi pv"
        except ValueError:
            name=" ".join(tokens[1:]).strip().lower(); value=""
        try:
            if name=="threads":
                n=int(value)
                if not 1<=n<=16: raise ValueError
                self.threads=n
                if self.model is not None: torch.set_num_threads(n)
            elif name=="hash":
                n=int(value)
                if not 1<=n<=2048: raise ValueError
                self.hash_mb=n
            elif name=="search depth":
                n=int(value)
                if not 1<=n<=64: raise ValueError
                self.search_depth=n
            elif name=="quiescence depth":
                n=int(value)
                if not 0<=n<=16: raise ValueError
                self.qdepth=n
            elif name=="use material evaluation":
                if value.lower() not in ("true","false"): raise ValueError
                self.use_material=value.lower()=="true"
            elif name=="use positional evaluation":
                if value.lower() not in ("true","false"): raise ValueError
                self.use_positional=value.lower()=="true"
            elif name=="use mobility evaluation":
                if value.lower() not in ("true","false"): raise ValueError
                self.use_mobility=value.lower()=="true"
            elif name=="use king safety evaluation":
                if value.lower() not in ("true","false"): raise ValueError
                self.use_king_safety=value.lower()=="true"
            elif name=="use pawn structure evaluation":
                if value.lower() not in ("true","false"): raise ValueError
                self.use_pawn_structure=value.lower()=="true"
            elif name=="mobility weight":
                n=int(value)
                if not 0<=n<=20: raise ValueError
                self.mobility_weight=n
            elif name=="king safety weight":
                n=int(value)
                if not 0<=n<=100: raise ValueError
                self.king_safety_weight=n
            elif name=="pawn structure weight":
                n=int(value)
                if not 0<=n<=50: raise ValueError
                self.pawn_structure_weight=n
            elif name=="policy cache size":
                n=int(value)
                if not 0<=n<=100000: raise ValueError
                self.policy_cache_size=n
            elif name=="weightsfile":
                new_path=Path(value.strip('"')).expanduser().resolve()
                if not new_path.is_file(): raise ValueError
                self.weights=new_path
                self.model=None
                self.epoch="?"
                self.accuracy="?"
            elif name=="clear hash":
                self.tt.clear()
            elif name=="multi pv":
                n=int(value)
                if not 1<=n<=20: raise ValueError
                self.multipv=n
            elif name=="move overhead":
                n=int(value)
                if not 0<=n<=5000: raise ValueError
                self.move_overhead_ms=n
            elif name=="draw score":
                n=int(value)
                if not -500<=n<=500: raise ValueError
                self.draw_score=n
            elif name=="syzygypath":
                path=Path(value.strip('"')) if value else None
                if path is not None and not path.is_dir():
                    raise ValueError
                new_tablebase=chess.syzygy.open_tablebase(str(path)) if path else None
                if self.tablebase is not None: self.tablebase.close()
                self.tablebase=new_tablebase
                self.syzygy_path=path
            elif name=="use neural policy":
                if value.lower() not in ("true","false"): raise ValueError
                self.use_neural_policy=value.lower()=="true"
            elif name=="neural policy max ply":
                n=int(value)
                if not 0<=n<=16: raise ValueError
                self.neural_policy_max_ply=n
            else:
                self.info(f"Opção não reconhecida: {name}"); return
            self.info(f"{name} ajustado para {value}.")
        except ValueError:
            self.info(f"Valor inválido para {name}: {value}")

    def handle(self, raw: str) -> bool:
        parts = raw.strip().split()
        if not parts:
            return True
        command, tokens = parts[0].lower(), parts[1:]

        if command == "uci":
            self.out("id name WMK Kasparov Academy Search")
            self.out("id author Walney Moreira Klein")
            self.out("option name Threads type spin default 2 min 1 max 16")
            self.out("option name Hash type spin default 64 min 1 max 2048")
            self.out("option name Search Depth type spin default 64 min 1 max 64")
            self.out("option name Quiescence Depth type spin default 6 min 0 max 16")
            self.out("option name Use Neural Policy type check default true")
            self.out("option name Neural Policy Max Ply type spin default 2 min 0 max 16")
            self.out("option name WeightsFile type string default")
            self.out("option name Policy Cache Size type spin default 1024 min 0 max 100000")
            self.out("option name Clear Hash type button")
            self.out("option name Use Material Evaluation type check default true")
            self.out("option name Use Positional Evaluation type check default true")
            self.out("option name Use Mobility Evaluation type check default false")
            self.out("option name Use King Safety Evaluation type check default true")
            self.out("option name Use Pawn Structure Evaluation type check default true")
            self.out("option name Mobility Weight type spin default 2 min 0 max 20")
            self.out("option name King Safety Weight type spin default 12 min 0 max 100")
            self.out("option name Pawn Structure Weight type spin default 10 min 0 max 50")
            self.out("option name MultiPV type spin default 1 min 1 max 20")
            self.out("option name Move Overhead type spin default 150 min 0 max 5000")
            self.out("option name Draw Score type spin default 0 min -500 max 500")
            self.out("option name SyzygyPath type string default")
            self.out("uciok")
        elif command == "isready":
            self.out("readyok")
        elif command == "setoption":
            self.set_option(tokens)
        elif command == "ucinewgame":
            self.cancel_search()
            self.tt.clear()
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
            with self.lock:
                if self.active_stop is not None:
                    self.active_stop.set()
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
            if self.tablebase is not None:
                self.tablebase.close()
                self.tablebase = None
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
