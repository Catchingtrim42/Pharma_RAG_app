"""SQLite: document metadata + chat history."""
import sqlite3
from pathlib import Path
from typing import List


class Database:
    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.executescript("""
        CREATE TABLE IF NOT EXISTS documents(
            name TEXT PRIMARY KEY, chunks INTEGER, added TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS chat_history(
            id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT, role TEXT, content TEXT,
            ts TEXT DEFAULT CURRENT_TIMESTAMP);
        """)

    def upsert_document(self, name: str, chunks: int):
        self.conn.execute("REPLACE INTO documents(name, chunks) VALUES(?,?)", (name, chunks))
        self.conn.commit()

    def delete_document(self, name: str):
        self.conn.execute("DELETE FROM documents WHERE name=?", (name,))
        self.conn.commit()

    def list_documents(self) -> List[tuple]:
        return self.conn.execute("SELECT name, chunks, added FROM documents ORDER BY added").fetchall()

    def log_message(self, session: str, role: str, content: str):
        self.conn.execute("INSERT INTO chat_history(session, role, content) VALUES(?,?,?)",
                          (session, role, content))
        self.conn.commit()

    def history(self, session: str, limit: int = 50) -> List[tuple]:
        return self.conn.execute(
            "SELECT role, content, ts FROM chat_history WHERE session=? ORDER BY id DESC LIMIT ?",
            (session, limit)).fetchall()[::-1]
