"""Experimental move-imitation baseline. Not a Maia/LC0 weight exporter or UCI engine."""
from pathlib import Path
import json, time, io
import chess, chess.pgn
try:
    import torch
    from torch import nn
except ImportError:
    torch=None
    nn=None

def train_model(pgn_texts, output_dir, epochs=1):
    if torch is None:
        return {"error":"PyTorch não está instalado. Execute install_windows.bat novamente."}
    samples=[]
    for text in pgn_texts:
        game=chess.pgn.read_game(io.StringIO(text))
        if not game: continue
        board=game.board()
        for move in game.mainline_moves():
            samples.append((board.fen(),move.from_square*64+move.to_square))
            board.push(move)
    if len(samples)<2: return {"error":"Poucas posições válidas para treinar."}
    def encode(fen):
        b=chess.Board(fen); x=[0.0]*768
        for sq,p in b.piece_map().items():
            idx=(p.piece_type-1)*128+(0 if p.color else 64)+sq
            x[idx]=1.0
        return x
    # Keep tensors compact and train in mini-batches to avoid a huge 250k x 4096 logits matrix.
    X=torch.tensor([encode(f) for f,_ in samples],dtype=torch.float32)
    y=torch.tensor([m for _,m in samples],dtype=torch.long)
    model=nn.Sequential(nn.Linear(768,128),nn.ReLU(),nn.Linear(128,4096))
    opt=torch.optim.Adam(model.parameters(),lr=0.001)
    loss_fn=nn.CrossEntropyLoss()
    history=[]; batch_size=256; model.train()
    for epoch in range(max(1,min(int(epochs),30))):
        order=torch.randperm(len(X)); total_loss=0.0; seen=0
        for start in range(0,len(order),batch_size):
            idx=order[start:start+batch_size]
            opt.zero_grad()
            logits=model(X[idx]); loss=loss_fn(logits,y[idx])
            loss.backward(); opt.step()
            n=len(idx); total_loss+=float(loss.item())*n; seen+=n
        history.append({"epoch":epoch+1,"loss":round(total_loss/max(seen,1),6)})
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True)
    stamp=time.strftime("%Y%m%d-%H%M%S")
    weights=out/f"wmk-experimental-{stamp}.pt"
    torch.save(model.state_dict(),weights)
    meta={"kind":"experimental-move-imitation","compatible_with_maia_lc0":False,
          "is_uci_engine":False,"samples":len(samples),"architecture":"768-128-4096",
          "history":history,"limitations":["sem máscara de lances legais","promoções não são classes distintas","não é engine UCI","não gera pesos Maia/LC0"]}
    (out/(weights.stem+".json")).write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
    return {"status":"ok","model":weights.name,"samples":len(samples),"history":history,
            "warning":"Modelo didático experimental; ainda não é um jogador de xadrez completo."}
