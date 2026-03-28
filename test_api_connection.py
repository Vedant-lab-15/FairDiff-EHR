#!/usr/bin/env python3
"""
Quick test script to verify the API connection and functionality.
"""

import requests
import json
import time

API_BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint."""
    print("🔍 Testing health check...")
    response = requests.get(f"{API_BASE_URL}/api/health")
    
    if response.status_code == 200:
        data = response.json()
        print("✅ Health check passed!")
        print(f"   Backend Available: {data['backend_available']}")
        print(f"   Model Available: {data['model_available']}")
        print(f"   Data Available: {data['data_available']}")
        print(f"   Checkpoint: {data['checkpoint_path']}")
        return True
    else:
        print(f"❌ Health check failed: {response.status_code}")
        return False

def test_generation_api():
    """Test the generation API with a small dataset."""
    print("\n🚀 Testing generation API...")
    
    config = {
        "numPatients": 100,  # Small test
        "features": ["demographics", "vitals"],
        "dateRange": {"start": "2020-01-01", "end": "2023-12-31"},
        "modelType": "diffusion",
        "privacyEpsilon": 1.0,
        "correlationPreservation": True,
        "rareEventInclusion": False
    }
    
    # Start generation
    response = requests.post(f"{API_BASE_URL}/api/generate", json={"config": config})
    
    if response.status_code == 200:
        result = response.json()
        job_id = result["jobId"]
        print(f"✅ Generation started! Job ID: {job_id}")
        
        # Poll for status
        print("⏳ Monitoring progress...")
        for i in range(30):  # Max 30 checks (60 seconds)
            time.sleep(2)
            status_response = requests.get(f"{API_BASE_URL}/api/generate/{job_id}/status")
            
            if status_response.status_code == 200:
                status = status_response.json()
                print(f"   Status: {status['status']} - {status['progress']:.1f}% - {status['currentStep']}")
                
                if status["status"] == "completed":
                    print("✅ Generation completed successfully!")
                    print(f"   Dataset: {status['result']['rowCount']} patients, {status['result']['columnCount']} features")
                    print(f"   Privacy Epsilon: {status['result']['privacyMetrics']['epsilon']}")
                    return True
                elif status["status"] == "failed":
                    print(f"❌ Generation failed: {status.get('error', 'Unknown error')}")
                    return False
            else:
                print(f"❌ Status check failed: {status_response.status_code}")
                return False
        
        print("⏰ Generation timed out (may still be running)")
        return False
    else:
        print(f"❌ Generation start failed: {response.status_code}")
        print(response.text)
        return False

if __name__ == "__main__":
    print("🧪 Testing SynthEHR API Connection")
    print("=" * 50)
    
    # Test health check
    if not test_health_check():
        print("❌ Health check failed. Make sure the API server is running.")
        exit(1)
    
    # Test generation
    if test_generation_api():
        print("\n🎉 All tests passed! The API is working correctly.")
        print("\n📱 Frontend should now be able to generate real synthetic data!")
        print("   Frontend: http://localhost:3000")
        print("   API Docs: http://localhost:8000/docs")
    else:
        print("\n⚠️  Generation test failed, but API is responding.")
        print("   This might be normal for the first run or if models need more time.")