import sqlite3
import json
from pathlib import Path

DB_PATH = Path("conversations.db")


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                messages TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)


def load_conversations():
    with get_connection() as connection:
        rows = connection.execute("""
            SELECT id, title, messages
            FROM conversations
            ORDER BY updated_at DESC
        """).fetchall()

    conversations = {}

    for conversation_id, title, messages in rows:
        conversations[conversation_id] = {
            "title": title,
            "messages": json.loads(messages)
        }

    return conversations


def save_conversation(conversation_id, title, messages):
    messages_json = json.dumps(messages, ensure_ascii=False)

    with get_connection() as connection:
        connection.execute("""
            INSERT INTO conversations (id, title, messages, updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                messages = excluded.messages,
                updated_at = CURRENT_TIMESTAMP
        """, (conversation_id, title, messages_json))


def delete_conversation(conversation_id):
    with get_connection() as connection:
        connection.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,)
        )


def rename_conversation(conversation_id, new_title):
    with get_connection() as connection:
        connection.execute("""
            UPDATE conversations
            SET title = ?, updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
        """, (new_title, conversation_id))
