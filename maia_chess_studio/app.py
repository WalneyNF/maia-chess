from pathlib import Path
from flask import Flask, request, jsonify, render_template, Response
from database import connect, init_db
from importer import import_pgn
from search import build_query
from trainer import train_model
import json, io
ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"; DATA.mkdir(exist_ok=True)
DB=DATA/"maia_chess_studio.sqlite3"
app=Flask(__name__); init_db(DB)

@app.get("/")
def index(): return render_template("index.html")

@app.get("/api/stats")
def stats():
    with connect(DB) as c:
        return jsonify({"games":c.execute("select count(*) from games").fetchone()[0],
          "players":c.execute("select count(*) from (select white as p from games union select black from games)").fetchone()[0],
          "sources":c.execute("select count(*) from sources").fetchone()[0]})

@app.get("/api/libraries")
def libraries():
    with connect(DB) as c: return jsonify([dict(r) for r in c.execute("select id,name,description from libraries order by id")])

@app.post("/api/libraries")
def create_library():
    data=request.get_json(silent=True) or {}; name=(data.get("name") or "").strip()
    if not name: return jsonify({"error":"Informe o nome da biblioteca."}),400
    try:
        with connect(DB) as c: cur=c.execute("insert into libraries(name,description) values(?,?)",(name,data.get("description","")))
        return jsonify({"id":cur.lastrowid,"name":name})
    except Exception as e: return jsonify({"error":str(e)}),400

@app.post("/api/import")
def do_import():
    f=request.files.get("pgn")
    if not f or not f.filename.lower().endswith((".pgn",".txt")): return jsonify({"error":"Selecione um arquivo PGN."}),400
    library_id=int(request.form.get("library_id",1))
    target=DATA/"imports"; target.mkdir(exist_ok=True)
    path=target/Path(f.filename).name; f.save(path)
    try: return jsonify(import_pgn(DB,path,library_id))
    except ValueError as e: return jsonify({"error":str(e)}),400

@app.get("/api/games")
def games():
    sql,params=build_query(request.args)
    with connect(DB) as c:
        total=c.execute("select count(*) "+sql,params).fetchone()[0]
        rows=c.execute("select g.id,g.white,g.black,g.white_elo,g.black_elo,g.result,g.date,g.event,g.eco,g.opening,g.ply_count "+sql+" order by g.id desc limit ? offset ?",
          params+[min(max(int(request.args.get("limit",50)),1),200),max(int(request.args.get("offset",0)),0)]).fetchall()
    return jsonify({"total":total,"items":[dict(r) for r in rows]})

@app.get("/api/games/<int:game_id>")
def game_detail(game_id):
    with connect(DB) as c: row=c.execute("select * from games where id=?",(game_id,)).fetchone()
    if not row: return jsonify({"error":"Partida não encontrada."}),404
    return jsonify(dict(row))

@app.post("/api/dataset/export")
def export_dataset():
    payload=request.get_json(silent=True) or {}; sql,params=build_query(payload.get("filters",{}))
    with connect(DB) as c: rows=c.execute("select g.id,g.library_id,g.white,g.black,g.white_elo,g.black_elo,g.result,g.pgn "+sql,params).fetchall()
    out=io.StringIO()
    for r in rows: out.write(json.dumps(dict(r),ensure_ascii=False)+"\\n")
    return Response(out.getvalue(),mimetype="application/x-ndjson",headers={"Content-Disposition":"attachment; filename=maia_dataset.jsonl"})

@app.post("/api/train")
def train():
    payload=request.get_json(silent=True) or {}; sql,params=build_query(payload.get("filters",{}))
    with connect(DB) as c: rows=c.execute("select g.pgn "+sql,params).fetchall()
    if not rows: return jsonify({"error":"Nenhuma partida corresponde aos filtros."}),400
    return jsonify(train_model([r["pgn"] for r in rows],DATA/"models",int(payload.get("epochs",1))))

if __name__=="__main__": app.run(host="127.0.0.1",port=8765,debug=False)
