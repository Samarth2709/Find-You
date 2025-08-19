"""
Face recognition module that combines face engine and database.
Handles registration, recognition, and verification workflows.
"""

import numpy as np
import logging
from typing import Tuple, Optional
from database import FaceDatabase
from face_engine import FaceEngine
from online_verification import OnlineVerification

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceRecognitionSystem:
    def __init__(self, db_path: str = "faces.db", recognition_threshold: float = 0.65):
        """
        Initialize face recognition system.
        
        Args:
            db_path: Path to SQLite database
            recognition_threshold: Minimum similarity for recognition
        """
        self.db = FaceDatabase(db_path)
        self.engine = FaceEngine()
        self.online_verifier = OnlineVerification()
        self.recognition_threshold = recognition_threshold
        logger.info(f"Recognition system initialized with threshold: {recognition_threshold}")
    
    def recognize_local(self, embedding: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Recognize a face embedding against the local database.
        
        Args:
            embedding: Face embedding to recognize
            
        Returns:
            Tuple of (name, similarity_score) or (None, -1) if not recognized
        """
        templates = self.db.load_all_templates()
        
        if not templates:
            logger.info("No templates in database")
            return None, -1.0
        
        best_name = None
        best_similarity = -1.0
        
        for name, template in templates:
            similarity = self.engine.cosine_similarity(embedding, template)
            
            if similarity > best_similarity:
                best_name = name
                best_similarity = similarity
        
        logger.info(f"Best match: {best_name} with similarity {best_similarity:.3f}")
        
        if best_similarity >= self.recognition_threshold:
            return best_name, best_similarity
        else:
            return None, best_similarity
    
    def register_user(self, full_name: str, n_frames: int = 5) -> bool:
        """
        Register a new user by capturing face frames.
        
        Args:
            full_name: User's full name
            n_frames: Number of frames to capture
            
        Returns:
            True if registration successful
        """
        print(f"\nRegistering user: {full_name}")
        print("This will store a face embedding (not a photo) locally in faces.db.")
        consent = input("Proceed? [y/N]: ")
        
        if not consent.lower().startswith('y'):
            print("Registration cancelled")
            return False
        
        # Capture face embedding
        embedding = self.engine.get_embedding_from_webcam(n_frames)
        
        if embedding is None:
            print("Failed to capture face embedding")
            return False
        
        # Ensure windows are closed after capture
        self.engine.cleanup()
        
        # Store in database
        user_id = self.db.insert_user_and_template(full_name, embedding)
        
        if user_id > 0:
            print(f"Successfully registered {full_name}")
            return True
        else:
            print("Registration failed")
            return False
    
    def recognize_from_webcam(self) -> Tuple[Optional[str], float]:
        """
        Capture face from webcam and recognize against database.
        
        Returns:
            Tuple of (name, similarity_score) or (None, -1) if not recognized
        """
        print("\nCapturing face for recognition...")
        embedding = self.engine.get_embedding_from_webcam(n_frames=1)
        
        if embedding is None:
            print("Failed to capture face")
            return None, -1.0
        
        # Ensure windows are closed after capture
        self.engine.cleanup()
        
        return self.recognize_local(embedding)
    
    def interactive_recognition(self) -> Optional[str]:
        """
        Interactive recognition flow with registration option.
        
        Returns:
            Recognized or newly registered name, or None
        """
        name, similarity = self.recognize_from_webcam()
        
        if name is not None:
            print(f"\nWelcome back, {name}! (confidence: {similarity:.3f})")
            return name
        else:
            print(f"\nFace not recognized (best match: {similarity:.3f})")
            
            # Show registered users
            users = self.db.list_users()
            if users:
                print(f"Registered users: {', '.join(users)}")
            
            # Offer registration
            register = input("\nWould you like to register? [y/N]: ")
            
            if register.lower().startswith('y'):
                full_name = input("Enter your full name: ").strip()
                
                if full_name:
                    if self.register_user(full_name):
                        return full_name
            
            return None
    
    def verify_online(self, full_name: str) -> bool:
        """
        Perform online identity verification for a user.
        
        Args:
            full_name: User's full name
            
        Returns:
            True if verification successful
        """
        # Get user's template
        user_embedding = self.db.get_template(full_name)
        
        if user_embedding is None:
            print(f"User '{full_name}' not found in database")
            return False
        
        # Perform online verification
        verified, candidates = self.online_verifier.verify_identity(
            full_name, user_embedding, self.db
        )
        
        return verified
    
    def complete_workflow(self, perform_online_check: bool = True) -> Optional[str]:
        """
        Complete workflow: recognize or register, then optionally verify online.
        
        Args:
            perform_online_check: Whether to perform online verification
            
        Returns:
            Recognized or registered name, or None
        """
        # First, try to recognize
        name = self.interactive_recognition()
        
        if name and perform_online_check:
            print(f"\n--- Online Identity Verification ---")
            verify = input(f"Verify '{name}' online? [y/N]: ")
            
            if verify.lower().startswith('y'):
                self.verify_online(name)
        
        return name
    
    def list_users(self):
        """List all registered users."""
        users = self.db.list_users()
        
        if users:
            print("\nRegistered users:")
            for i, name in enumerate(users, 1):
                print(f"  {i}. {name}")
        else:
            print("\nNo users registered")
    
    def delete_user(self, full_name: str):
        """Delete a user from the system."""
        if self.db.delete_user(full_name):
            print(f"User '{full_name}' deleted successfully")
        else:
            print(f"User '{full_name}' not found")
    
    def close(self):
        """Clean up resources."""
        self.engine.cleanup()  # Clean up any OpenCV windows
        self.online_verifier.cleanup()  # Clean up online verifier
        self.db.close()


def test_recognition_system():
    """Test the recognition system."""
    print("=== Face Recognition System Test ===")
    
    system = FaceRecognitionSystem()
    
    while True:
        print("\n--- Menu ---")
        print("1. Register new user")
        print("2. Recognize face")
        print("3. List users")
        print("4. Delete user")
        print("5. Exit")
        
        choice = input("\nSelect option: ").strip()
        
        if choice == '1':
            name = input("Enter full name: ").strip()
            if name:
                system.register_user(name)
        
        elif choice == '2':
            system.interactive_recognition()
        
        elif choice == '3':
            system.list_users()
        
        elif choice == '4':
            name = input("Enter name to delete: ").strip()
            if name:
                system.delete_user(name)
        
        elif choice == '5':
            break
        
        else:
            print("Invalid option")
    
    system.close()
    print("\nTest complete!")


if __name__ == "__main__":
    test_recognition_system()
