"""
app_store.py
SQLite persistence for user accounts and application settings.
Uses Python's built-in sqlite3 and Werkzeug's password hashing utilities.
"""

import json
import os
import sqlite3
import zlib
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from werkzeug.security import check_password_hash, generate_password_hash

DEFAULT_SETTINGS: Dict[str, Any] = {
    'default_model': 'temporal_transformer',
    'verdict_threshold': 50,
    'preview_limit': 100,
    'show_hex_gpa': True,
    'show_storage_telemetry': True,
    'compact_tables': False,
    'auto_scroll_results': True,
    'accent_color': 'purple',
    'theme': 'dark',
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _get_connection(db_path: str) -> sqlite3.Connection:
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str) -> None:
    """Initialize SQLite schema for accounts and settings."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'Security Analyst',
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_settings (
                owner_key TEXT PRIMARY KEY,
                settings_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS check_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                source_type TEXT NOT NULL,
                model_used TEXT NOT NULL,
                model_name TEXT NOT NULL,
                overall_verdict TEXT NOT NULL,
                risk_level TEXT NOT NULL,
                total_files_analyzed INTEGER NOT NULL,
                total_memory_operations INTEGER NOT NULL,
                ransomware_operations_count INTEGER NOT NULL,
                benign_operations_count INTEGER NOT NULL,
                ransomware_ratio_pct REAL NOT NULL,
                avg_confidence_pct REAL NOT NULL,
                filenames_json TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS labeled_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_key TEXT NOT NULL,
                sample_name TEXT NOT NULL,
                label INTEGER NOT NULL,
                ops_count INTEGER NOT NULL,
                vector_count INTEGER NOT NULL,
                embeddings_blob BLOB NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _row_to_user(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    return {
        'id': row['id'],
        'username': row['username'],
        'email': row['email'],
        'display_name': row['display_name'],
        'role': row['role'],
        'created_at': row['created_at'],
    }


def create_user(
    db_path: str,
    username: str,
    email: str,
    password: str,
    display_name: str = '',
    role: str = 'Security Analyst',
) -> Dict[str, Any]:
    """Create a new user account and return sanitized user details."""
    clean_username = (username or '').strip()
    clean_email = (email or '').strip().lower()
    clean_display = (display_name or '').strip() or clean_username
    clean_role = (role or '').strip() or 'Security Analyst'

    if len(clean_username) < 3:
        raise ValueError('Username must be at least 3 characters long.')
    if '@' not in clean_email or '.' not in clean_email.split('@')[-1]:
        raise ValueError('Please enter a valid email address.')
    if not password or len(password) < 6:
        raise ValueError('Password must be at least 6 characters long.')

    pw_hash = generate_password_hash(password)
    created_at = _utc_now_iso()

    with _get_connection(db_path) as conn:
        existing = conn.execute(
            'SELECT username, email FROM users WHERE lower(username) = lower(?) OR lower(email) = lower(?)',
            (clean_username, clean_email),
        ).fetchone()
        if existing:
            if existing['username'].lower() == clean_username.lower():
                raise ValueError('Username is already taken.')
            raise ValueError('An account with this email already exists.')

        cur = conn.execute(
            """
            INSERT INTO users (username, email, display_name, role, password_hash, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (clean_username, clean_email, clean_display, clean_role, pw_hash, created_at),
        )
        conn.commit()
        user_row = conn.execute('SELECT * FROM users WHERE id = ?', (cur.lastrowid,)).fetchone()
        return _row_to_user(user_row)


def authenticate_user(db_path: str, identifier: str, password: str) -> Optional[Dict[str, Any]]:
    """Authenticate by username or email and password."""
    clean_id = (identifier or '').strip()
    if not clean_id or not password:
        return None

    with _get_connection(db_path) as conn:
        row = conn.execute(
            'SELECT * FROM users WHERE lower(username) = lower(?) OR lower(email) = lower(?)',
            (clean_id, clean_id),
        ).fetchone()
        if row is None or not check_password_hash(row['password_hash'], password):
            return None
        return _row_to_user(row)


def get_user_by_id(db_path: str, user_id: Any) -> Optional[Dict[str, Any]]:
    """Fetch sanitized user record by primary key."""
    if user_id is None:
        return None
    with _get_connection(db_path) as conn:
        row = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
        return _row_to_user(row)


def update_user_profile(
    db_path: str,
    user_id: int,
    display_name: Optional[str] = None,
    email: Optional[str] = None,
    role: Optional[str] = None,
    new_password: Optional[str] = None,
) -> Dict[str, Any]:
    """Update profile fields for an authenticated user."""
    with _get_connection(db_path) as conn:
        row = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
        if row is None:
            raise ValueError('User account not found.')

        next_display = (display_name.strip() if display_name is not None else row['display_name']) or row['username']
        next_email = email.strip().lower() if email is not None else row['email']
        next_role = (role.strip() if role is not None else row['role']) or 'Security Analyst'

        if '@' not in next_email or '.' not in next_email.split('@')[-1]:
            raise ValueError('Please enter a valid email address.')

        if next_email != row['email']:
            dup = conn.execute(
                'SELECT id FROM users WHERE lower(email) = lower(?) AND id != ?',
                (next_email, user_id),
            ).fetchone()
            if dup:
                raise ValueError('Email is already registered to another account.')

        next_pw_hash = row['password_hash']
        if new_password:
            if len(new_password) < 6:
                raise ValueError('New password must be at least 6 characters long.')
            next_pw_hash = generate_password_hash(new_password)

        conn.execute(
            """
            UPDATE users
            SET display_name = ?, email = ?, role = ?, password_hash = ?
            WHERE id = ?
            """,
            (next_display, next_email, next_role, next_pw_hash, user_id),
        )
        conn.commit()
        updated = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
        return _row_to_user(updated)


def _normalize_settings(raw: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(DEFAULT_SETTINGS)

    if 'default_model' in raw and raw['default_model'] == 'temporal_transformer':
        merged['default_model'] = 'temporal_transformer'

    if 'verdict_threshold' in raw:
        try:
            merged['verdict_threshold'] = min(max(int(raw['verdict_threshold']), 10), 90)
        except (TypeError, ValueError):
            pass

    if 'preview_limit' in raw:
        try:
            limit = int(raw['preview_limit'])
            merged['preview_limit'] = min(max(limit, 10), 500)
        except (TypeError, ValueError):
            pass

    for bool_key in ('show_hex_gpa', 'show_storage_telemetry', 'compact_tables', 'auto_scroll_results'):
        if bool_key in raw:
            merged[bool_key] = bool(raw[bool_key])

    if 'accent_color' in raw and raw['accent_color'] in ('purple', 'blue', 'emerald'):
        merged['accent_color'] = raw['accent_color']

    if 'theme' in raw and raw['theme'] in ('dark', 'ash', 'onyx', 'light', 'dusk'):
        merged['theme'] = raw['theme']

    return merged


def get_settings(db_path: str, owner_key: str = 'guest') -> Dict[str, Any]:
    """Retrieve persisted settings for the given owner key, falling back to defaults."""
    with _get_connection(db_path) as conn:
        row = conn.execute(
            'SELECT settings_json FROM user_settings WHERE owner_key = ?',
            (owner_key,),
        ).fetchone()
        if row is None:
            return dict(DEFAULT_SETTINGS)
        try:
            parsed = json.loads(row['settings_json'])
            return _normalize_settings(parsed)
        except (json.JSONDecodeError, TypeError):
            return dict(DEFAULT_SETTINGS)


def save_settings(db_path: str, owner_key: str, updates: Dict[str, Any]) -> Dict[str, Any]:
    """Merge updates with existing settings and persist to SQLite."""
    current = get_settings(db_path, owner_key)
    current.update(updates or {})
    normalized = _normalize_settings(current)

    with _get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO user_settings (owner_key, settings_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(owner_key) DO UPDATE SET
                settings_json = excluded.settings_json,
                updated_at = excluded.updated_at
            """,
            (owner_key, json.dumps(normalized), _utc_now_iso()),
        )
        conn.commit()
    return normalized


def reset_settings(db_path: str, owner_key: str) -> Dict[str, Any]:
    """Reset persisted settings back to defaults."""
    defaults = dict(DEFAULT_SETTINGS)
    with _get_connection(db_path) as conn:
        conn.execute('DELETE FROM user_settings WHERE owner_key = ?', (owner_key,))
        conn.commit()
    return defaults


def build_check_log_entry(
    result: Dict[str, Any],
    source_type: str,
    filenames: List[str],
) -> Dict[str, Any]:
    """Build a compact log entry dictionary from a process_six_files result."""
    summary = result['summary']
    return {
        'created_at': _utc_now_iso(),
        'source_type': source_type,
        'model_used': summary['model_used'],
        'model_name': summary['model_name'],
        'overall_verdict': summary['overall_verdict'],
        'risk_level': summary['risk_level'],
        'total_files_analyzed': int(summary['total_files_analyzed']),
        'total_memory_operations': int(summary['total_memory_operations']),
        'ransomware_operations_count': int(summary['ransomware_operations_count']),
        'benign_operations_count': int(summary['benign_operations_count']),
        'ransomware_ratio_pct': float(summary['ransomware_ratio_pct']),
        'avg_confidence_pct': float(summary['avg_confidence_pct']),
        'filenames': [str(name) for name in filenames[:6]],
    }


def add_user_check_log(db_path: str, user_id: int, entry: Dict[str, Any]) -> Dict[str, Any]:
    """Persist a software-check run log for an authenticated user."""
    with _get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO check_logs (
                user_id, created_at, source_type, model_used, model_name,
                overall_verdict, risk_level, total_files_analyzed,
                total_memory_operations, ransomware_operations_count,
                benign_operations_count, ransomware_ratio_pct,
                avg_confidence_pct, filenames_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                entry['created_at'],
                entry['source_type'],
                entry['model_used'],
                entry['model_name'],
                entry['overall_verdict'],
                entry['risk_level'],
                entry['total_files_analyzed'],
                entry['total_memory_operations'],
                entry['ransomware_operations_count'],
                entry['benign_operations_count'],
                entry['ransomware_ratio_pct'],
                entry['avg_confidence_pct'],
                json.dumps(entry.get('filenames', [])),
            ),
        )
        conn.commit()
        saved = dict(entry)
        saved['id'] = cur.lastrowid
        return saved


def get_user_check_logs(db_path: str, user_id: int, limit: int = 50) -> List[Dict[str, Any]]:
    """Retrieve stored software-check logs for an authenticated user (newest first)."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            'SELECT * FROM check_logs WHERE user_id = ? ORDER BY id DESC LIMIT ?',
            (user_id, int(limit)),
        ).fetchall()
        logs: List[Dict[str, Any]] = []
        for row in rows:
            try:
                filenames = json.loads(row['filenames_json'])
            except (json.JSONDecodeError, TypeError):
                filenames = []
            logs.append({
                'id': row['id'],
                'created_at': row['created_at'],
                'source_type': row['source_type'],
                'model_used': row['model_used'],
                'model_name': row['model_name'],
                'overall_verdict': row['overall_verdict'],
                'risk_level': row['risk_level'],
                'total_files_analyzed': row['total_files_analyzed'],
                'total_memory_operations': row['total_memory_operations'],
                'ransomware_operations_count': row['ransomware_operations_count'],
                'benign_operations_count': row['benign_operations_count'],
                'ransomware_ratio_pct': row['ransomware_ratio_pct'],
                'avg_confidence_pct': row['avg_confidence_pct'],
                'filenames': filenames,
            })
        return logs


def clear_user_check_logs(db_path: str, user_id: int) -> None:
    """Delete all stored software-check logs for a user."""
    with _get_connection(db_path) as conn:
        conn.execute('DELETE FROM check_logs WHERE user_id = ?', (user_id,))
        conn.commit()


def add_labeled_sample(
    db_path: str,
    owner_key: str,
    sample_name: str,
    label: int,
    embeddings: np.ndarray,
    ops_count: int,
) -> Dict[str, Any]:
    """Store compressed frozen Transformer embeddings for a user-labeled sample."""
    arr = np.asarray(embeddings, dtype=np.float32)
    blob = zlib.compress(arr.tobytes(), level=6)
    created_at = _utc_now_iso()
    clean_name = (sample_name or '').strip() or ('New Ransomware' if int(label) == 1 else 'Benign Sample')
    clean_label = 1 if int(label) == 1 else 0
    vec_count = int(arr.shape[0])

    with _get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO labeled_samples (owner_key, sample_name, label, ops_count, vector_count, embeddings_blob, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (owner_key, clean_name, clean_label, int(ops_count), vec_count, blob, created_at),
        )
        conn.commit()
        return {
            'id': cur.lastrowid,
            'sample_name': clean_name,
            'label': clean_label,
            'label_text': 'RANSOMWARE' if clean_label == 1 else 'BENIGN',
            'ops_count': int(ops_count),
            'vector_count': vec_count,
            'created_at': created_at,
        }


def get_labeled_samples(db_path: str, owner_key: str) -> List[Dict[str, Any]]:
    """List metadata of stored labeled reference samples for an owner."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, sample_name, label, ops_count, vector_count, created_at
            FROM labeled_samples
            WHERE owner_key = ?
            ORDER BY id DESC
            """,
            (owner_key,),
        ).fetchall()
        return [
            {
                'id': r['id'],
                'sample_name': r['sample_name'],
                'label': r['label'],
                'label_text': 'RANSOMWARE' if r['label'] == 1 else 'BENIGN',
                'ops_count': r['ops_count'],
                'vector_count': r['vector_count'],
                'created_at': r['created_at'],
            }
            for r in rows
        ]


def get_owner_embedding_arrays(db_path: str, owner_key: str, emb_dim: int = 64) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load concatenated normalized embedding vectors and labels for similarity matching."""
    with _get_connection(db_path) as conn:
        rows = conn.execute(
            'SELECT label, vector_count, embeddings_blob FROM labeled_samples WHERE owner_key = ?',
            (owner_key,),
        ).fetchall()
        if not rows:
            return None, None
        emb_list = []
        lbl_list = []
        for r in rows:
            raw = zlib.decompress(r['embeddings_blob'])
            arr = np.frombuffer(raw, dtype=np.float32).reshape(r['vector_count'], emb_dim)
            emb_list.append(arr)
            lbl_list.append(np.full(r['vector_count'], float(r['label']), dtype=np.float32))
        return np.vstack(emb_list), np.concatenate(lbl_list)


def delete_labeled_sample(db_path: str, owner_key: str, sample_id: int) -> bool:
    """Delete a specific labeled sample owned by owner_key."""
    with _get_connection(db_path) as conn:
        cur = conn.execute(
            'DELETE FROM labeled_samples WHERE id = ? AND owner_key = ?',
            (int(sample_id), owner_key),
        )
        conn.commit()
        return cur.rowcount > 0


def clear_labeled_samples(db_path: str, owner_key: str) -> None:
    """Delete all stored labeled samples for owner_key."""
    with _get_connection(db_path) as conn:
        conn.execute('DELETE FROM labeled_samples WHERE owner_key = ?', (owner_key,))
        conn.commit()
