import sqlite3

DB_NAME = "mehmet_ai.db"

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()

    # Tabel sesi obrolan
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Tabel pesan terhubung ke session_id
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            file_name TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES sessions (id) ON DELETE CASCADE
        )
    ''')

    message_columns = {
        row["name"]: row
        for row in cursor.execute("PRAGMA table_info(messages)").fetchall()
    }
    if "session_id" not in message_columns:
        cursor.execute("ALTER TABLE messages ADD COLUMN session_id INTEGER")
        cursor.execute("""
            UPDATE messages
            SET session_id = (
                SELECT id FROM sessions ORDER BY id ASC LIMIT 1
            )
            WHERE session_id IS NULL
        """)

    conn.commit()
    conn.close()

def create_session(title="Obrolan Baru"):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('INSERT INTO sessions (title) VALUES (?)', (title,))
    session_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return session_id

def get_all_sessions():
    conn = get_db_connection()
    sessions = conn.execute(
        'SELECT id, title, created_at FROM sessions ORDER BY id DESC'
    ).fetchall()
    conn.close()
    return [dict(s) for s in sessions]

def update_session_title(session_id, title):
    conn = get_db_connection()
    conn.execute('UPDATE sessions SET title = ? WHERE id = ?', (title[:50], session_id))
    conn.commit()
    conn.close()

def delete_session(session_id):
    conn = get_db_connection()
    conn.execute('DELETE FROM messages WHERE session_id = ?', (session_id,))
    conn.execute('DELETE FROM sessions WHERE id = ?', (session_id,))
    conn.commit()
    conn.close()

def save_message(session_id, role, content, file_name=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        'INSERT INTO messages (session_id, role, content, file_name) VALUES (?, ?, ?, ?)',
        (session_id, role, content, file_name)
    )
    conn.commit()
    conn.close()

def get_session_messages(session_id):
    conn = get_db_connection()
    messages = conn.execute(
        'SELECT role, content, file_name, timestamp FROM messages WHERE session_id = ? ORDER BY id ASC',
        (session_id,)
    ).fetchall()
    conn.close()
    return [dict(msg) for msg in messages]