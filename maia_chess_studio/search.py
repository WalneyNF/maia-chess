def build_query(args):
    clauses=[]; params=[]
    def val(k):
        v=args.get(k,"")
        return v.strip() if isinstance(v,str) else v
    library=val("library_id")
    if library not in ("",None): clauses.append("g.library_id=?"); params.append(int(library))
    player=val("player"); color=val("color")
    if player:
        if color=="white": clauses.append("g.white LIKE ?"); params.append("%"+player+"%")
        elif color=="black": clauses.append("g.black LIKE ?"); params.append("%"+player+"%")
        else: clauses.append("(g.white LIKE ? OR g.black LIKE ?)"); params.extend(["%"+player+"%","%"+player+"%"])
    for key,col in [("white_elo_min","g.white_elo"),("white_elo_max","g.white_elo"),("black_elo_min","g.black_elo"),("black_elo_max","g.black_elo")]:
        v=val(key)
        if v not in ("",None):
            clauses.append(col+(" >= ?" if key.endswith("_min") else " <= ?")); params.append(int(v))
    for key,col in [("eco","g.eco"),("result","g.result")]:
        v=val(key)
        if v:
            clauses.append(col+" LIKE ?" if key=="eco" else col+"=?")
            params.append(v+"%" if key=="eco" else v)
    for key,col in [("event","g.event"),("opening","g.opening")]:
        v=val(key)
        if v: clauses.append(col+" LIKE ?"); params.append("%"+v+"%")
    d1,d2=val("date_from"),val("date_to")
    if d1: clauses.append("g.date >= ?"); params.append(d1)
    if d2: clauses.append("g.date <= ?"); params.append(d2)
    return "from games g"+((" where "+" and ".join(clauses)) if clauses else ""),params
