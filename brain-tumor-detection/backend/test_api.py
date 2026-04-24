"""
Simple API testing script for Brain Tumor Detection
Tests health check and prediction endpoints
"""

import requests
import json
import os


def test_health():
    """Test the health check endpoint."""
    print("Testing Health Check Endpoint...")
    print("-" * 50)
    
    try:
        response = requests.get('http://localhost:5000/api/health')
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        
        if response.status_code == 200:
            print("✅ Health check passed")
        else:
            print("❌ Health check failed")
            
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to API. Make sure the server is running.")
        print("   Run: python app.py")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
    
    print()


def test_prediction(image_path=None):
    """Test the prediction endpoint with an image."""
    print("Testing Prediction Endpoint...")
    print("-" * 50)
    
    # Use a sample image if available
    if image_path is None:
        print("⚠️  No image path provided")
        print("Usage: test_prediction('path/to/image.jpg')")
        print("\nTo test prediction, you need to:")
        print("1. Place a test image in the dataset folder")
        print("2. Call: test_prediction('../dataset/tumor/sample.jpg')")
        return
    
    if not os.path.exists(image_path):
        print(f"❌ Error: Image file not found at {image_path}")
        return
    
    try:
        # Open and send the image
        with open(image_path, 'rb') as img_file:
            files = {'file': img_file}
            response = requests.post('http://localhost:5000/api/predict', files=files)
        
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        
        if response.status_code == 200:
            result = response.json()
            print("\n✅ Prediction successful!")
            print(f"   Diagnosis: {result['diagnosis']}")
            print(f"   Confidence: {result['confidence']}%")
            print(f"   Has Tumor: {result['has_tumor']}")
        else:
            print("❌ Prediction failed")
            
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to API. Make sure the server is running.")
        print("   Run: python app.py")
    except Exception as e:
        print(f"❌ Error: {str(e)}")
    
    print()


def test_invalid_file():
    """Test with invalid file to check error handling."""
    print("Testing Error Handling (Invalid File)...")
    print("-" * 50)
    
    try:
        # Create a temporary text file
        with open('temp_test.txt', 'w') as f:
            f.write('This is not an image')
        
        # Try to upload it
        with open('temp_test.txt', 'rb') as f:
            files = {'file': f}
            response = requests.post('http://localhost:5000/api/predict', files=files)
        
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        
        if response.status_code == 400:
            print("✅ Error handling works correctly")
        else:
            print("⚠️  Unexpected response")
        
        # Clean up
        os.remove('temp_test.txt')
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
    
    print()


def main():
    """Run all tests."""
    print("="*60)
    print("BRAIN TUMOR DETECTION API - TEST SUITE")
    print("="*60)
    print()
    
    # Test 1: Health check
    test_health()
    
    # Test 2: Invalid file handling
    test_invalid_file()
    
    # Test 3: Prediction (requires image)
    print("For prediction tests:")
    print("  test_prediction('../dataset/tumor/image.jpg')")
    print()
    print("="*60)


if __name__ == "__main__":
    main()
