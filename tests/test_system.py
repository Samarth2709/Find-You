"""
Test script for the facial recognition system.
Tests face detection, registration, and recognition functionality.
"""

import cv2
import os
import sys
import numpy as np

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from face_recognition import FaceEngine, FaceDatabase, FaceRecognitionSystem
import os


def test_face_engine_with_synthetic_data():
    """Test face engine with synthetic data."""
    print("\n=== Testing Face Engine with Synthetic Data ===")
    
    engine = FaceEngine()
    
    # Create a synthetic test image (simple gradient)
    test_image = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Add some variation to make it more realistic
    test_image[:, :, 0] = np.linspace(0, 255, 640).astype(np.uint8)
    test_image[:, :, 1] = np.linspace(0, 255, 480).astype(np.uint8)[:, np.newaxis]
    
    # Test face detection (will fail with synthetic image, but tests the pipeline)
    face = engine.detect_best_face(test_image)
    
    if face is None:
        print("✓ Face detection correctly returned None for synthetic image")
    else:
        print("✗ Unexpected: Face detected in synthetic image")
    
    # Test cosine similarity
    emb1 = np.random.randn(512).astype(np.float32)
    emb1 = emb1 / np.linalg.norm(emb1)
    
    emb2 = np.random.randn(512).astype(np.float32)
    emb2 = emb2 / np.linalg.norm(emb2)
    
    similarity = engine.cosine_similarity(emb1, emb1)
    print(f"✓ Self-similarity: {similarity:.3f} (should be ~1.0)")
    
    similarity = engine.cosine_similarity(emb1, emb2)
    print(f"✓ Random similarity: {similarity:.3f} (should be near 0)")
    
    print("Face engine tests completed!")


def test_database_operations():
    """Test database operations."""
    print("\n=== Testing Database Operations ===")
    
    # Use test database
    test_db = "test_system.db"
    
    # Clean up if exists
    if os.path.exists(test_db):
        os.remove(test_db)
    
    db = FaceDatabase(test_db)
    
    # Test user creation
    dummy_embedding = np.random.randn(512).astype(np.float32)
    dummy_embedding = dummy_embedding / np.linalg.norm(dummy_embedding)
    
    user_id = db.insert_user_and_template("John Doe", dummy_embedding)
    print(f"✓ Created user with ID: {user_id}")
    
    # Test loading templates
    templates = db.load_all_templates()
    print(f"✓ Loaded {len(templates)} templates")
    
    # Test getting specific template
    template = db.get_template("John Doe")
    if template is not None and template.shape == (512,):
        print("✓ Retrieved template successfully")
    
    # Test listing users
    users = db.list_users()
    print(f"✓ Listed users: {users}")
    
    # Test verification recording
    db.record_verification_result("John Doe", "http://example.com/image.jpg", 0.85, True)
    print("✓ Recorded verification result")
    
    # Clean up
    db.delete_user("John Doe")
    db.close()
    os.remove(test_db)
    
    print("Database tests completed!")


def test_recognition_system():
    """Test the complete recognition system."""
    print("\n=== Testing Recognition System ===")
    
    # Use test database
    test_db = "test_recognition.db"
    
    # Clean up if exists
    if os.path.exists(test_db):
        os.remove(test_db)
    
    system = FaceRecognitionSystem(test_db, recognition_threshold=0.65)
    
    # Test with synthetic embeddings
    print("\nTesting recognition with synthetic data:")
    
    # Create a known embedding
    known_embedding = np.random.randn(512).astype(np.float32)
    known_embedding = known_embedding / np.linalg.norm(known_embedding)
    
    # Register it
    system.db.insert_user_and_template("Test User", known_embedding)
    
    # Test recognition with same embedding (should match)
    name, similarity = system.recognize_local(known_embedding)
    print(f"✓ Same embedding: {name} (similarity: {similarity:.3f})")
    
    # Test with slightly different embedding (should match if similar enough)
    similar_embedding = known_embedding + np.random.randn(512) * 0.1
    similar_embedding = similar_embedding / np.linalg.norm(similar_embedding)
    
    name, similarity = system.recognize_local(similar_embedding)
    print(f"✓ Similar embedding: {name} (similarity: {similarity:.3f})")
    
    # Test with very different embedding (should not match)
    different_embedding = np.random.randn(512).astype(np.float32)
    different_embedding = different_embedding / np.linalg.norm(different_embedding)
    
    name, similarity = system.recognize_local(different_embedding)
    print(f"✓ Different embedding: {name} (similarity: {similarity:.3f})")
    
    # List users
    system.list_users()
    
    # Clean up
    system.close()
    os.remove(test_db)
    
    print("\nRecognition system tests completed!")


def main():
    """Run all tests."""
    print("Starting Facial Recognition System Tests")
    print("=" * 50)
    
    # Test individual components
    test_face_engine_with_synthetic_data()
    test_database_operations()
    test_recognition_system()
    
    print("\n" + "=" * 50)
    print("All tests completed!")
    print("\nTo test with real webcam, run: python recognition.py")


if __name__ == "__main__":
    main()
