"""
Online identity verification module.
Uses SerpAPI Google Images to verify faces against web images.
"""

import os
import requests
import numpy as np
from PIL import Image
from io import BytesIO
import logging
from typing import List, Tuple, Optional, Dict, Any
from dotenv import load_dotenv
from .face_engine import FaceEngine
from .database import FaceDatabase

# Load environment variables
load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OnlineVerification:
    def __init__(self, verification_threshold: float = 0.60):
        """
        Initialize online verification system.
        
        Args:
            verification_threshold: Minimum similarity for verification candidates
        """
        self.verification_threshold = verification_threshold
        self.engine = FaceEngine()
        
        # Get API credentials from environment
        self.api_key = os.getenv('SERPAPI_API_KEY')
        self.endpoint = "https://serpapi.com/search.json"
        
        if not self.api_key:
            logger.warning("SerpAPI key not found. Online verification will be disabled.")
        else:
            logger.info("Online verification initialized with SerpAPI")
    
    def search_images(self, query: str, count: int = 8) -> List[str]:
        """
        Search for images using SerpAPI Google Images.
        
        Args:
            query: Search query
            count: Number of images to retrieve
            
        Returns:
            List of image URLs
        """
        if not self.api_key:
            logger.error("No API key available for image search")
            return []
        
        params = {
            'engine': 'google_images',
            'q': query,
            'api_key': self.api_key,
            'imgType': 'face',  # Focus on face images
            'imgSize': 'large',  # Get higher quality images
            'safe': 'active',   # Safe search
            'num': min(count, 20)  # SerpAPI typically returns up to 20 results per page
        }
        
        try:
            response = requests.get(self.endpoint, params=params, timeout=15)
            response.raise_for_status()
            
            search_results = response.json()
            
            if 'images_results' not in search_results:
                logger.warning("No search results found")
                return []
            
            urls = []
            for result in search_results['images_results']:
                # Prefer original image, fallback to thumbnail
                url = result.get('original') or result.get('thumbnail')
                if url:
                    urls.append(url)
                
                if len(urls) >= count:
                    break
            
            logger.info(f"Found {len(urls)} image URLs for query: {query}")
            return urls
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error searching images: {e}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error during image search: {e}")
            return []
    
    def download_and_process_image(self, url: str) -> Optional[np.ndarray]:
        """
        Download image from URL and extract face embedding.
        
        Args:
            url: Image URL
            
        Returns:
            Face embedding or None if no face found
        """
        try:
            # Download image with proper headers
            headers = {
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
            }
            response = requests.get(url, timeout=15, stream=True, headers=headers)
            response.raise_for_status()
            
            # Open image
            image = Image.open(BytesIO(response.content))
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Convert PIL to OpenCV format (RGB to BGR)
            import cv2
            opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Detect face and get embedding
            face = self.engine.detect_best_face(opencv_image)
            
            if face is None:
                logger.debug(f"No face detected in image: {url}")
                return None
            
            embedding = self.engine.get_embedding(face)
            logger.debug(f"Successfully processed image: {url}")
            return embedding
            
        except requests.exceptions.RequestException as e:
            logger.warning(f"Failed to download image {url}: {e}")
            return None
        except Exception as e:
            logger.warning(f"Error processing image {url}: {e}")
            return None
    
    def verify_identity(self, full_name: str, user_embedding: np.ndarray, 
                       db: FaceDatabase) -> Tuple[bool, List[dict]]:
        """
        Verify user identity against online images.
        
        Args:
            full_name: User's full name
            user_embedding: User's face embedding
            db: Database instance for recording results
            
        Returns:
            Tuple of (verification_success, candidate_results)
        """
        if not self.api_key:
            print("Online verification unavailable: No API key configured")
            return False, []
        
        print(f"\n=== Online Identity Verification for {full_name} ===")
        
        # Generate search queries
        queries = [
            f'"{full_name}" headshot',
            f'"{full_name}" portrait',
            f'"{full_name}" profile photo'
        ]
        
        all_candidates = []
        verified = False
        
        for query in queries:
            if verified:
                break
                
            print(f"\nSearching: {query}")
            image_urls = self.search_images(query, count=5)
            
            if not image_urls:
                print("No images found for this query")
                continue
            
            for i, url in enumerate(image_urls, 1):
                print(f"Processing image {i}/{len(image_urls)}...")
                
                # Download and process image
                web_embedding = self.download_and_process_image(url)
                
                if web_embedding is None:
                    continue
                
                # Calculate similarity
                similarity = self.engine.cosine_similarity(user_embedding, web_embedding)
                
                candidate = {
                    'url': url,
                    'similarity': similarity,
                    'query': query,
                    'is_verified': False
                }
                
                # Check if similarity meets threshold
                if similarity >= self.verification_threshold:
                    print(f"\nCandidate found (similarity: {similarity:.3f})")
                    print(f"Image URL: {url}")
                    
                    # Ask user for verification
                    response = input("Is this you? [y/N]: ").strip().lower()
                    
                    if response.startswith('y'):
                        candidate['is_verified'] = True
                        verified = True
                        print("✓ Identity verified!")
                        
                        # Record successful verification
                        db.record_verification_result(full_name, url, similarity, True)
                        all_candidates.append(candidate)
                        break
                    else:
                        # Record rejected verification
                        db.record_verification_result(full_name, url, similarity, False)
                
                all_candidates.append(candidate)
        
        if not verified:
            print("\n✗ Could not verify identity online")
            if all_candidates:
                best = max(all_candidates, key=lambda x: x['similarity'])
                print(f"Best match: {best['similarity']:.3f} (threshold: {self.verification_threshold})")
        
        return verified, all_candidates
    
    def cleanup(self):
        """Clean up resources."""
        self.engine.cleanup()


def test_online_verification():
    """Test online verification with a known public figure."""
    print("=== Testing Online Verification with SerpAPI ===")
    
    verifier = OnlineVerification()
    
    if not verifier.api_key:
        print("❌ No API key found. Please set SERPAPI_API_KEY in .env file")
        print("Create a .env file with:")
        print("SERPAPI_API_KEY=your_api_key_here")
        return
    
    # Test image search
    test_query = "Albert Einstein portrait"
    print(f"\nTesting image search with query: '{test_query}'")
    
    urls = verifier.search_images(test_query, count=3)
    
    if urls:
        print(f"✓ Found {len(urls)} images")
        for i, url in enumerate(urls, 1):
            print(f"  {i}. {url}")
        
        # Test image processing
        print(f"\nTesting image processing...")
        embedding = verifier.download_and_process_image(urls[0])
        
        if embedding is not None:
            print(f"✓ Successfully extracted embedding (shape: {embedding.shape})")
        else:
            print("❌ Failed to extract embedding")
    else:
        print("❌ No images found")
    
    verifier.cleanup()
    print("\nOnline verification test complete!")


if __name__ == "__main__":
    test_online_verification()
