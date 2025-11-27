import sqlite3
import json
import os
import logging
from typing import Optional, Dict, Any, List
from datetime import datetime

logger = logging.getLogger("db_utils")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_FILE = os.path.join(DATA_DIR, "fraud_db.sqlite")
JSON_DB_FILE = os.path.join(DATA_DIR, "fraud_db.json")

def get_db_connection():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize the database table."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS fraud_cases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            security_identifier TEXT,
            card_ending TEXT,
            case_type TEXT,
            transaction_name TEXT,
            transaction_time TEXT,
            transaction_category TEXT,
            transaction_source TEXT,
            amount TEXT,
            location TEXT,
            security_question TEXT,
            security_answer TEXT,
            status TEXT,
            outcome_notes TEXT,
            last_updated TEXT
        )
    ''')
    
    conn.commit()
    conn.close()

def seed_db():
    """Seed the database with data from the JSON file if the table is empty."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('SELECT count(*) FROM fraud_cases')
    count = cursor.fetchone()[0]
    
    if count == 0 and os.path.exists(JSON_DB_FILE):
        logger.info("Seeding database from JSON file...")
        try:
            with open(JSON_DB_FILE, "r") as f:
                data = json.load(f)
            
            if isinstance(data, list):
                cases = data
            else:
                cases = [data]
                
            for case in cases:
                cursor.execute('''
                    INSERT INTO fraud_cases (
                        username, security_identifier, card_ending, case_type,
                        transaction_name, transaction_time, transaction_category,
                        transaction_source, amount, location, security_question,
                        security_answer, status, outcome_notes, last_updated
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    case.get("userName"),
                    case.get("securityIdentifier"),
                    case.get("cardEnding"),
                    case.get("case"),
                    case.get("transactionName"),
                    case.get("transactionTime"),
                    case.get("transactionCategory"),
                    case.get("transactionSource"),
                    case.get("amount"),
                    case.get("location"),
                    case.get("securityQuestion"),
                    case.get("securityAnswer"),
                    case.get("status"),
                    case.get("outcome_notes"),
                    case.get("last_updated")
                ))
            
            conn.commit()
            logger.info("Database seeded successfully.")
        except Exception as e:
            logger.error(f"Failed to seed database: {e}")
    
    conn.close()

def get_case_by_username(username: str) -> Optional[Dict[str, Any]]:
    """Retrieve a fraud case by username."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('SELECT * FROM fraud_cases WHERE username LIKE ?', (username,))
    row = cursor.fetchone()
    conn.close()
    
    if row:
        return dict(row)
    return None

def update_case_status(username: str, status: str, notes: str) -> bool:
    """Update the status and outcome notes of a fraud case."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('''
        UPDATE fraud_cases 
        SET status = ?, outcome_notes = ?, last_updated = ?
        WHERE username LIKE ?
    ''', (status, notes, datetime.now().isoformat(), username))
    
    rows_affected = cursor.rowcount
    conn.commit()
    conn.close()
    
    return rows_affected > 0
