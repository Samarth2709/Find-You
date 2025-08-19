"""
Face detection and embedding engine using InsightFace.
Handles face detection, embedding generation, and similarity comparison.
"""

import numpy as np
import cv2
import insightface
from insightface.app import FaceAnalysis
import logging
from typing import Optional, List, Tuple
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceEngine:
    def __init__(self, model_name: str = 'buffalo_l', detection_size: tuple = (640, 640)):
        """Initialize InsightFace model for detection and embedding."""
        try:
            # Initialize face analysis app
            self.app = FaceAnalysis(
                name=model_name,
                providers=['CPUExecutionProvider']  # Use CPU for compatibility
            )
            self.app.prepare(ctx_id=0, det_size=detection_size)
            self.detection_size = detection_size
            logger.info(f"Face engine initialized with model: {model_name}, detection size: {detection_size}")
        except Exception as e:
            logger.error(f"Error initializing face engine: {e}")
            raise
    
    def detect_best_face(self, image: np.ndarray) -> Optional[dict]:
        """
        Detect faces in image and return the best one (largest by area).
        
        Args:
            image: BGR image from OpenCV
            
        Returns:
            Face object from InsightFace or None if no face detected
        """
        try:
            # InsightFace expects RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Detect faces
            faces = self.app.get(rgb_image)
            
            if not faces:
                logger.warning("No faces detected in image")
                return None
            
            # Select face with largest bounding box area
            best_face = max(faces, key=lambda f: 
                           (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            
            logger.info(f"Detected {len(faces)} face(s), selected best one")
            return best_face
            
        except Exception as e:
            logger.error(f"Error detecting faces: {e}")
            return None
    
    def get_embedding(self, face: dict) -> np.ndarray:
        """
        Extract embedding from detected face.
        
        Args:
            face: Face object from detect_best_face
            
        Returns:
            512-dimensional normalized embedding
        """
        # InsightFace already provides normalized embeddings
        embedding = face.embedding
        
        # Ensure normalization
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding.astype(np.float32)
    
    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings.
        
        Args:
            emb1, emb2: Normalized embeddings
            
        Returns:
            Similarity score between -1 and 1 (higher is more similar)
        """
        # Since embeddings are normalized, cosine similarity is just dot product
        return float(np.dot(emb1, emb2))
    
    def capture_frames_from_webcam(self, n_frames: int = 3, 
                                  camera_index: int = 0,
                                  camera_width: int = 640,
                                  camera_height: int = 480) -> List[np.ndarray]:
        """
        Capture multiple frames from webcam.
        
        Args:
            n_frames: Number of frames to capture
            camera_index: Camera device index
            
        Returns:
            List of captured frames (BGR format)
        """
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            logger.error("Failed to open webcam")
            return []
        
        # Set camera properties for better quality
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
        
        frames = []
        frame_count = 0
        
        print(f"\nCapturing {n_frames} frames. Press SPACE to capture, 'q' to quit.")
        
        try:
            while frame_count < n_frames:
                ret, frame = cap.read()
                
                if not ret:
                    logger.error("Failed to read frame from webcam")
                    break
                
                # Draw preview with face detection
                display_frame = frame.copy()
                face = self.detect_best_face(frame)
                
                if face is not None:
                    # Draw bounding box
                    bbox = face.bbox.astype(int)
                    cv2.rectangle(display_frame, 
                                (bbox[0], bbox[1]), 
                                (bbox[2], bbox[3]), 
                                (0, 255, 0), 2)
                    cv2.putText(display_frame, "Face Detected", 
                               (bbox[0], bbox[1] - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Show frame count
                cv2.putText(display_frame, 
                           f"Frame {frame_count}/{n_frames} - Press SPACE to capture", 
                           (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.imshow('Face Capture', display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord(' ') and face is not None:  # Space to capture
                    frames.append(frame)
                    frame_count += 1
                    print(f"Captured frame {frame_count}/{n_frames}")
                elif key == ord('q'):  # Quit
                    break
        
        finally:
            # Always clean up, even if an exception occurs
            cap.release()
            cv2.destroyAllWindows()
            # Add a small delay to ensure window closes properly
            cv2.waitKey(1)
        
        logger.info(f"Captured {len(frames)} frames")
        return frames
    
    def get_embedding_from_webcam(self, n_frames: int = 3, 
                                 camera_index: int = 0,
                                 camera_width: int = 640,
                                 camera_height: int = 480) -> Optional[np.ndarray]:
        """
        Capture frames from webcam and compute average embedding.
        
        Args:
            n_frames: Number of frames to capture
            
        Returns:
            Averaged and normalized embedding or None if failed
        """
        frames = self.capture_frames_from_webcam(n_frames, camera_index, camera_width, camera_height)
        
        if not frames:
            return None
        
        embeddings = []
        
        for i, frame in enumerate(frames):
            face = self.detect_best_face(frame)
            if face is not None:
                embedding = self.get_embedding(face)
                embeddings.append(embedding)
            else:
                logger.warning(f"No face detected in frame {i+1}")
        
        if not embeddings:
            logger.error("No valid embeddings extracted")
            return None
        
        # Average embeddings
        avg_embedding = np.mean(np.stack(embeddings), axis=0)
        
        # Normalize
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
        
        logger.info(f"Created average embedding from {len(embeddings)} faces")
        return avg_embedding.astype(np.float32)
    
    def process_image_from_file(self, image_path: str) -> Optional[np.ndarray]:
        """
        Process an image file and extract face embedding.
        
        Args:
            image_path: Path to image file
            
        Returns:
            Face embedding or None if no face detected
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Failed to load image: {image_path}")
                return None
            
            face = self.detect_best_face(image)
            if face is None:
                return None
            
            return self.get_embedding(face)
            
        except Exception as e:
            logger.error(f"Error processing image {image_path}: {e}")
            return None
    
    def cleanup(self):
        """Clean up any remaining OpenCV windows."""
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def test_face_engine():
    """Test face engine functionality."""
    print("Testing Face Engine...")
    
    engine = FaceEngine()
    
    # Test with a sample image if available
    test_image_path = "test_face.jpg"
    
    if os.path.exists(test_image_path):
        print(f"\nTesting with image: {test_image_path}")
        embedding = engine.process_image_from_file(test_image_path)
        if embedding is not None:
            print(f"Embedding shape: {embedding.shape}")
            print(f"Embedding norm: {np.linalg.norm(embedding)}")
    
    # Test webcam capture (optional)
    response = input("\nTest webcam capture? [y/N]: ")
    if response.lower().startswith('y'):
        print("\nTesting webcam capture...")
        embedding = engine.get_embedding_from_webcam(n_frames=2)
        if embedding is not None:
            print(f"Successfully captured embedding")
            print(f"Embedding shape: {embedding.shape}")
            print(f"Embedding norm: {np.linalg.norm(embedding)}")
        else:
            print("Failed to capture embedding")
    
    # Clean up any remaining windows
    engine.cleanup()
    
    print("\nFace engine test complete!")


if __name__ == "__main__":
    test_face_engine()
