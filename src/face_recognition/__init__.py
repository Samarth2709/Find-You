"""
Face Recognition System Package

A comprehensive facial recognition system with local storage and online verification.

Main Components:
- FaceEngine: Face detection and embedding generation using InsightFace
- FaceDatabase: SQLite storage for face embeddings and user data
- FaceRecognitionSystem: Complete recognition workflow
- OnlineVerification: SerpAPI-based identity verification
- ConfigurationManager: Settings management
"""

from .face_engine import FaceEngine
from .database import FaceDatabase
from .recognition import FaceRecognitionSystem
from .online_verification import OnlineVerification
from .configure import ConfigurationManager, FaceRecognitionConfig

__version__ = "1.0.0"
__author__ = "Face Recognition System"

__all__ = [
    "FaceEngine",
    "FaceDatabase", 
    "FaceRecognitionSystem",
    "OnlineVerification",
    "ConfigurationManager",
    "FaceRecognitionConfig"
]
