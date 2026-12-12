import hashlib
import chess.pgn
from database import connect

def as_int(value):
    try: return int(value)
    except (TypeError,ValueError): return None

def import_pgn(db_path, path, library_id=1):
    seen=added=errors=0
    with connect(db_path) as c:
        if not c.execute("select 1 from libraries where id=?",(library_id,)).fetchone():
            raise ValueError("Biblioteca não encontrada.")
        cur=c.execute("insert into sources(library_id,filename) values(?,?)",(library_id,path.name))
        source_id=cur.lastrowid
        with open(path,"r",encoding="utf-8-sig",errors="replace") as src:
            while True:
                before=src.tell()
                try: game=chess.pgn.read_game(src)
                except Exception:
                    errors+=1
                    if src.tell()==before: break
                    continue
                if game is None: break
                seen+=1
                h=game.headers
                pgn=game.accept(chess.pgn.StringExporter(headers=True,variations=True,comments=True))
                digest=hashlib.sha256(pgn.encode("utf-8")).hexdigest()
                try:
                    ply=sum(1 for _ in game.mainline_moves())
                    c.execute("""insert or ignore into games(library_id,source_id,pgn_hash,event,site,date,round,white,black,white_elo,black_elo,result,eco,opening,ply_count,pgn)
                    values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (library_id,source_id,digest,h.get("Event",""),h.get("Site",""),h.get("Date",""),h.get("Round",""),
                     h.get("White","Unknown"),h.get("Black","Unknown"),as_int(h.get("WhiteElo")),as_int(h.get("BlackElo")),
                     h.get("Result","*"),h.get("ECO",""),h.get("Opening",""),ply,pgn))
                    if c.execute("select changes()").fetchone()[0]: added+=1
                except Exception: errors+=1
        c.execute("update sources set games_seen=?,games_added=?,errors=? where id=?",(seen,added,errors,source_id))
    return {"filename":path.name,"library_id":library_id,"games_seen":seen,"games_added":added,"duplicates":seen-added-errors,"errors":errors}
