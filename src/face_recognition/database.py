"""
Database module for face recognition system.
Handles SQLite operations for storing users and face embeddings.
"""

import sqlite3
import pickle
import numpy as np
from datetime import datetime
from typing import List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceDatabase:
    def __init__(self, db_path: str = "faces.db"):
        """Initialize database connection and create tables if needed."""
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()
        logger.info(f"Database initialized at {db_path}")
    
    def _create_tables(self):
        """Create required tables if they don't exist."""
        cursor = self.conn.cursor()
        
        # Users table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT UNIQUE NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Face templates table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS face_templates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        
        # Online verification results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS verification_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                image_url TEXT NOT NULL,
                similarity_score REAL NOT NULL,
                is_verified BOOLEAN NOT NULL,
                checked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)
        
        self.conn.commit()
        logger.info("Database tables created/verified")
    
    def insert_user_and_template(self, full_name: str, embedding: np.ndarray) -> int:
        """Insert a new user with their face embedding."""
        cursor = self.conn.cursor()
        
        try:
            # Check if user already exists
            existing = cursor.execute(
                "SELECT id FROM users WHERE full_name = ?", (full_name,)
            ).fetchone()
            
            if existing:
                response = input(f"User '{full_name}' already exists. Overwrite? [y/N]: ")
                if not response.lower().startswith('y'):
                    logger.info("Registration cancelled")
                    return -1
                
                # Delete existing templates
                user_id = existing['id']
                cursor.execute("DELETE FROM face_templates WHERE user_id = ?", (user_id,))
            else:
                # Insert new user
                cursor.execute("INSERT INTO users (full_name) VALUES (?)", (full_name,))
                user_id = cursor.lastrowid
            
            # Store embedding as BLOB
            embedding_blob = pickle.dumps(embedding.astype(np.float32))
            cursor.execute(
                "INSERT INTO face_templates (user_id, embedding) VALUES (?, ?)",
                (user_id, embedding_blob)
            )
            
            self.conn.commit()
            logger.info(f"User '{full_name}' registered successfully")
            return user_id
            
        except Exception as e:
            self.conn.rollback()
            logger.error(f"Error registering user: {e}")
            raise
    
    def load_all_templates(self) -> List[Tuple[str, np.ndarray]]:
        """Load all user templates for recognition."""
        cursor = self.conn.cursor()
        
        results = cursor.execute("""
            SELECT u.full_name, ft.embedding
            FROM users u
            JOIN face_templates ft ON u.id = ft.user_id
            ORDER BY ft.created_at DESC
        """).fetchall()
        
        templates = []
        for row in results:
            name = row['full_name']
            embedding = pickle.loads(row['embedding'])
            templates.append((name, embedding))
        
        logger.info(f"Loaded {len(templates)} face templates")
        return templates
    
    def get_template(self, full_name: str) -> Optional[np.ndarray]:
        """Get the face template for a specific user."""
        cursor = self.conn.cursor()
        
        result = cursor.execute("""
            SELECT ft.embedding
            FROM users u
            JOIN face_templates ft ON u.id = ft.user_id
            WHERE u.full_name = ?
            ORDER BY ft.created_at DESC
            LIMIT 1
        """, (full_name,)).fetchone()
        
        if result:
            return pickle.loads(result['embedding'])
        return None
    
    def record_verification_result(self, full_name: str, image_url: str, 
                                 similarity_score: float, is_verified: bool):
        """Record the result of an online verification attempt."""
        cursor = self.conn.cursor()
        
        # Get user ID
        user = cursor.execute(
            "SELECT id FROM users WHERE full_name = ?", (full_name,)
        ).fetchone()
        
        if not user:
            logger.error(f"User '{full_name}' not found")
            return
        
        cursor.execute("""
            INSERT INTO verification_results 
            (user_id, image_url, similarity_score, is_verified)
            VALUES (?, ?, ?, ?)
        """, (user['id'], image_url, similarity_score, is_verified))
        
        self.conn.commit()
        logger.info(f"Recorded verification result for {full_name}")
    
    def delete_user(self, full_name: str) -> bool:
        """Delete a user and all associated data."""
        cursor = self.conn.cursor()
        
        result = cursor.execute(
            "DELETE FROM users WHERE full_name = ?", (full_name,)
        )
        
        self.conn.commit()
        
        if result.rowcount > 0:
            logger.info(f"User '{full_name}' deleted successfully")
            return True
        else:
            logger.warning(f"User '{full_name}' not found")
            return False
    
    def list_users(self) -> List[str]:
        """List all registered users."""
        cursor = self.conn.cursor()
        
        results = cursor.execute(
            "SELECT full_name FROM users ORDER BY full_name"
        ).fetchall()
        
        return [row['full_name'] for row in results]
    
    def close(self):
        """Close database connection."""
        self.conn.close()
        logger.info("Database connection closed")


if __name__ == "__main__":
    # Test database operations
    db = FaceDatabase("test_faces.db")
    
    # Test with dummy embedding
    dummy_embedding = np.random.randn(512).astype(np.float32)
    dummy_embedding = dummy_embedding / np.linalg.norm(dummy_embedding)
    
    # Test insert
    user_id = db.insert_user_and_template("Test User", dummy_embedding)
    print(f"Inserted user with ID: {user_id}")
    
    # Test load
    templates = db.load_all_templates()
    print(f"Loaded {len(templates)} templates")
    
    # Test get specific template
    template = db.get_template("Test User")
    print(f"Retrieved template shape: {template.shape if template is not None else 'None'}")
    
    # List users
    users = db.list_users()
    print(f"Registered users: {users}")
    
    # Clean up
    db.delete_user("Test User")
    db.close()
    
    import os
    os.remove("test_faces.db")
