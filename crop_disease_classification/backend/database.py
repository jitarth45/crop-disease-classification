import sqlite3
from datetime import datetime

DB_NAME = "app.db"

# -------------------------------
# DATABASE CONNECTION
# -------------------------------
def get_connection():
    return sqlite3.connect(DB_NAME, check_same_thread=False)


# -------------------------------
# INIT DATABASE
# -------------------------------
def init_db():
    conn = get_connection()
    cursor = conn.cursor()

    # Chat table only (since login is hardcoded)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chats (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        message TEXT,
        response TEXT,
        timestamp TEXT
    )
    """)

    conn.commit()
    conn.close()


# -------------------------------
# HARDCODED AUTH
# -------------------------------
# Demo credentials
DEMO_USER = {
    "username": "admin@gmail.com",
    "password": "Efive123"
}


def login_user(username, password):
    if username == DEMO_USER["username"] and password == DEMO_USER["password"]:
        return {
            "success": True,
            "username": username
        }
    return {
        "success": False,
        "message": "Invalid credentials"
    }


def logout_user():
    return {
        "success": True,
        "message": "Logged out successfully"
    }


# -------------------------------
# CHAT STORAGE
# -------------------------------
def save_chat(username, message, response):
    conn = get_connection()
    cursor = conn.cursor()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    cursor.execute("""
    INSERT INTO chats (username, message, response, timestamp)
    VALUES (?, ?, ?, ?)
    """, (username, message, response, timestamp))

    conn.commit()
    conn.close()


def get_chat_history(username):
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
    SELECT message, response, timestamp
    FROM chats
    WHERE username = ?
    ORDER BY id DESC
    """, (username,))

    rows = cursor.fetchall()
    conn.close()

    history = []
    for row in rows:
        history.append({
            "message": row[0],
            "response": row[1],
            "timestamp": row[2]
        })

    return history

def rename_chat(session_id: str, new_name: str) -> dict:
    """
    Sessions are stored in localStorage on the frontend.
    This endpoint is a no-op persistence hook — renaming is handled client-side.
    Returns success so the frontend can confirm the operation.
    """
    return {"success": True, "session_id": session_id, "new_name": new_name}

def delete_chat(session_id: str) -> dict:
    """
    Sessions are stored in localStorage on the frontend.
    This endpoint is a no-op persistence hook — deletion is handled client-side.
    Returns success so the frontend can confirm the operation.
    """
    return {"success": True, "session_id": session_id}