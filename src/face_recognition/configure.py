#!/usr/bin/env python3
"""
Configuration manager for the facial recognition system.
Allows users to customize camera, thresholds, and other settings.
"""

import json
import os
import cv2
import logging
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class FaceRecognitionConfig:
    """Configuration settings for the facial recognition system."""
    
    # Camera settings
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    
    # Recognition settings
    recognition_threshold: float = 0.65
    verification_threshold: float = 0.60
    
    # Capture settings
    registration_frames: int = 5
    recognition_frames: int = 1
    
    # Database settings
    database_path: str = "data/faces.db"
    
    # Model settings
    model_name: str = "buffalo_l"
    detection_size: tuple = (640, 640)
    
    # Online verification settings
    max_search_results: int = 8
    image_timeout: int = 15
    
    # UI settings
    show_confidence: bool = True
    use_emojis: bool = True
    verbose_logging: bool = False


class ConfigurationManager:
    """Manages configuration settings for the facial recognition system."""
    
    def __init__(self, config_file: str = "config/config.json"):
        self.config_file = config_file
        self.config = self.load_config()
        
        # Ensure data directory exists
        import os
        os.makedirs("data", exist_ok=True)
    
    def load_config(self) -> FaceRecognitionConfig:
        """Load configuration from file or create default."""
        # Ensure config directory exists
        import os
        config_dir = os.path.dirname(self.config_file)
        if config_dir:  # Only create directory if there is one
            os.makedirs(config_dir, exist_ok=True)
        
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    data = json.load(f)
                    # Convert tuple back from list for detection_size
                    if isinstance(data.get('detection_size'), list):
                        data['detection_size'] = tuple(data['detection_size'])
                    return FaceRecognitionConfig(**data)
            except Exception as e:
                logger.warning(f"Error loading config: {e}. Using defaults.")
        
        return FaceRecognitionConfig()
    
    def save_config(self):
        """Save current configuration to file."""
        try:
            config_dict = asdict(self.config)
            # Convert tuple to list for JSON serialization
            if isinstance(config_dict.get('detection_size'), tuple):
                config_dict['detection_size'] = list(config_dict['detection_size'])
            
            with open(self.config_file, 'w') as f:
                json.dump(config_dict, f, indent=2)
            logger.info(f"Configuration saved to {self.config_file}")
        except Exception as e:
            logger.error(f"Error saving config: {e}")
    
    def detect_cameras(self) -> List[Dict[str, Any]]:
        """Detect available cameras on the system."""
        cameras = []
        
        # Test up to 10 camera indices
        for i in range(10):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                # Get camera properties
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                
                cameras.append({
                    'index': i,
                    'width': width,
                    'height': height,
                    'fps': fps,
                    'name': f"Camera {i}"
                })
                cap.release()
        
        return cameras
    
    def test_camera(self, camera_index: int) -> bool:
        """Test if a camera works properly."""
        try:
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                return False
            
            # Try to read a frame
            ret, frame = cap.read()
            cap.release()
            
            return ret and frame is not None
        except Exception:
            return False
    
    def configure_camera(self):
        """Interactive camera configuration."""
        print("\n📹 Camera Configuration")
        print("=" * 30)
        
        # Detect available cameras
        cameras = self.detect_cameras()
        
        if not cameras:
            print("❌ No cameras detected!")
            return
        
        print(f"🔍 Found {len(cameras)} camera(s):")
        for cam in cameras:
            status = "✅" if self.test_camera(cam['index']) else "❌"
            print(f"  {cam['index']}. {cam['name']} - {cam['width']}x{cam['height']} @ {cam['fps']:.0f}fps {status}")
        
        print(f"\n📋 Current camera: {self.config.camera_index}")
        
        try:
            choice = input(f"Choose camera (0-{len(cameras)-1}, Enter to keep current): ").strip()
            if choice:
                new_index = int(choice)
                if 0 <= new_index < len(cameras):
                    if self.test_camera(new_index):
                        self.config.camera_index = new_index
                        print(f"✅ Camera set to {new_index}")
                    else:
                        print(f"❌ Camera {new_index} is not working properly")
                else:
                    print("❌ Invalid camera index")
        except ValueError:
            print("❌ Please enter a valid number")
    
    def configure_thresholds(self):
        """Interactive threshold configuration."""
        print("\n🎯 Recognition Thresholds")
        print("=" * 30)
        print("Recognition threshold: How similar faces must be to match (higher = stricter)")
        print("Verification threshold: How similar web images must be to show as candidates")
        print()
        
        print(f"📊 Current settings:")
        print(f"  Recognition: {self.config.recognition_threshold:.2f} (recommended: 0.60-0.70)")
        print(f"  Verification: {self.config.verification_threshold:.2f} (recommended: 0.55-0.65)")
        
        # Recognition threshold
        try:
            response = input(f"\nNew recognition threshold (Enter to keep {self.config.recognition_threshold:.2f}): ").strip()
            if response:
                new_threshold = float(response)
                if 0.1 <= new_threshold <= 1.0:
                    self.config.recognition_threshold = new_threshold
                    print(f"✅ Recognition threshold set to {new_threshold:.2f}")
                else:
                    print("❌ Threshold must be between 0.1 and 1.0")
        except ValueError:
            print("❌ Please enter a valid number")
        
        # Verification threshold
        try:
            response = input(f"New verification threshold (Enter to keep {self.config.verification_threshold:.2f}): ").strip()
            if response:
                new_threshold = float(response)
                if 0.1 <= new_threshold <= 1.0:
                    self.config.verification_threshold = new_threshold
                    print(f"✅ Verification threshold set to {new_threshold:.2f}")
                else:
                    print("❌ Threshold must be between 0.1 and 1.0")
        except ValueError:
            print("❌ Please enter a valid number")
    
    def configure_capture(self):
        """Interactive capture settings configuration."""
        print("\n📸 Capture Settings")
        print("=" * 30)
        print("Registration frames: More frames = better accuracy but slower registration")
        print("Recognition frames: Usually 1 frame is enough for recognition")
        print()
        
        print(f"📊 Current settings:")
        print(f"  Registration frames: {self.config.registration_frames}")
        print(f"  Recognition frames: {self.config.recognition_frames}")
        print(f"  Camera resolution: {self.config.camera_width}x{self.config.camera_height}")
        
        # Registration frames
        try:
            response = input(f"\nRegistration frames (1-10, Enter to keep {self.config.registration_frames}): ").strip()
            if response:
                frames = int(response)
                if 1 <= frames <= 10:
                    self.config.registration_frames = frames
                    print(f"✅ Registration frames set to {frames}")
                else:
                    print("❌ Must be between 1 and 10")
        except ValueError:
            print("❌ Please enter a valid number")
        
        # Camera resolution
        print(f"\nCamera resolution options:")
        resolutions = [(640, 480), (800, 600), (1280, 720), (1920, 1080)]
        for i, (w, h) in enumerate(resolutions):
            current = "👈 current" if (w, h) == (self.config.camera_width, self.config.camera_height) else ""
            print(f"  {i+1}. {w}x{h} {current}")
        
        try:
            response = input(f"Choose resolution (1-{len(resolutions)}, Enter to keep current): ").strip()
            if response:
                choice = int(response) - 1
                if 0 <= choice < len(resolutions):
                    self.config.camera_width, self.config.camera_height = resolutions[choice]
                    print(f"✅ Resolution set to {self.config.camera_width}x{self.config.camera_height}")
                else:
                    print("❌ Invalid choice")
        except ValueError:
            print("❌ Please enter a valid number")
    
    def configure_database(self):
        """Interactive database configuration."""
        print("\n💾 Database Settings")
        print("=" * 30)
        
        print(f"📊 Current database: {self.config.database_path}")
        
        if os.path.exists(self.config.database_path):
            # Count users in database
            try:
                import sqlite3
                conn = sqlite3.connect(self.config.database_path)
                cursor = conn.execute("SELECT COUNT(*) FROM users")
                user_count = cursor.fetchone()[0]
                conn.close()
                print(f"📈 Users in database: {user_count}")
            except:
                print("📈 Database exists but couldn't read user count")
        else:
            print("📈 Database doesn't exist yet")
        
        response = input(f"\nNew database path (Enter to keep '{self.config.database_path}'): ").strip()
        if response:
            self.config.database_path = response
            print(f"✅ Database path set to {response}")
    
    def show_current_config(self):
        """Display current configuration."""
        print("\n⚙️  Current Configuration")
        print("=" * 40)
        
        config_dict = asdict(self.config)
        categories = {
            "📹 Camera": ["camera_index", "camera_width", "camera_height"],
            "🎯 Recognition": ["recognition_threshold", "verification_threshold"],
            "📸 Capture": ["registration_frames", "recognition_frames"],
            "💾 Storage": ["database_path"],
            "🤖 Model": ["model_name", "detection_size"],
            "🌐 Online": ["max_search_results", "image_timeout"],
            "🎨 Interface": ["show_confidence", "use_emojis", "verbose_logging"]
        }
        
        for category, keys in categories.items():
            print(f"\n{category}:")
            for key in keys:
                value = config_dict.get(key)
                print(f"  {key}: {value}")
    
    def reset_to_defaults(self):
        """Reset configuration to defaults."""
        confirm = input("⚠️  Really reset all settings to defaults? [y/N]: ")
        if confirm.lower().startswith('y'):
            self.config = FaceRecognitionConfig()
            print("✅ Configuration reset to defaults")
        else:
            print("❌ Reset cancelled")


def main():
    """Main configuration interface."""
    print("⚙️  Face Recognition System Configuration")
    print("=" * 45)
    
    config_manager = ConfigurationManager()
    
    while True:
        print("\n📋 Configuration Options:")
        print()
        print("1. 📹 Configure Camera")
        print("2. 🎯 Configure Recognition Thresholds")
        print("3. 📸 Configure Capture Settings")
        print("4. 💾 Configure Database")
        print("5. 📊 Show Current Configuration")
        print("6. 🔄 Reset to Defaults")
        print("7. 💾 Save & Exit")
        print("8. 🚪 Exit without Saving")
        print()
        
        choice = input("Choose option (1-8): ").strip()
        
        if choice == '1':
            config_manager.configure_camera()
        elif choice == '2':
            config_manager.configure_thresholds()
        elif choice == '3':
            config_manager.configure_capture()
        elif choice == '4':
            config_manager.configure_database()
        elif choice == '5':
            config_manager.show_current_config()
        elif choice == '6':
            config_manager.reset_to_defaults()
        elif choice == '7':
            config_manager.save_config()
            print("\n✅ Configuration saved successfully!")
            break
        elif choice == '8':
            confirm = input("⚠️  Exit without saving changes? [y/N]: ")
            if confirm.lower().startswith('y'):
                print("❌ Exited without saving")
                break
        else:
            print("❌ Invalid option. Please choose 1-8.")


if __name__ == "__main__":
    main()
