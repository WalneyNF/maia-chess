import sqlite3
SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS libraries(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, description TEXT DEFAULT '', created_at TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS sources(id INTEGER PRIMARY KEY, library_id INTEGER NOT NULL REFERENCES libraries(id), filename TEXT NOT NULL, imported_at TEXT DEFAULT CURRENT_TIMESTAMP, games_seen INTEGER DEFAULT 0, games_added INTEGER DEFAULT 0, errors INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS games(
 id INTEGER PRIMARY KEY, library_id INTEGER NOT NULL REFERENCES libraries(id), source_id INTEGER REFERENCES sources(id),
 pgn_hash TEXT NOT NULL, event TEXT, site TEXT, date TEXT, round TEXT,
 white TEXT, black TEXT, white_elo INTEGER, black_elo INTEGER,
 result TEXT, eco TEXT, opening TEXT, ply_count INTEGER DEFAULT 0, pgn TEXT NOT NULL,
 UNIQUE(library_id,pgn_hash)
);
CREATE INDEX IF NOT EXISTS idx_games_library ON games(library_id);
CREATE INDEX IF NOT EXISTS idx_games_white_elo ON games(library_id,white,white_elo);
CREATE INDEX IF NOT EXISTS idx_games_black_elo ON games(library_id,black,black_elo);
CREATE INDEX IF NOT EXISTS idx_games_date ON games(library_id,date);
CREATE INDEX IF NOT EXISTS idx_games_eco ON games(library_id,eco);
CREATE INDEX IF NOT EXISTS idx_games_result ON games(library_id,result);
CREATE INDEX IF NOT EXISTS idx_games_event ON games(library_id,event);
"""
def connect(path):
    c=sqlite3.connect(str(path), timeout=30)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    c.execute("PRAGMA busy_timeout=30000")
    return c
def init_db(path):
    with connect(path) as c:
        c.executescript(SCHEMA)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("INSERT OR IGNORE INTO libraries(name,description) VALUES('Biblioteca principal','Biblioteca padrão')")
