#!/usr/bin/env python3
"""
Quick status check for FairDiff-EHR system
"""

import requests
import sys

def check_backend():
    """Check if backend is running and healthy."""
    try:
        response = requests.get("http://localhost:8000/api/health", timeout=5)
        if response.status_code == 200:
            data = response.json()
            print("✅ Backend: RUNNING")
            print(f"   - Status: {data['status']}")
            print(f"   - Backend Available: {data['backend_available']}")
            print(f"   - Model Available: {data['model_available']}")
            print(f"   - Checkpoint: {data.get('checkpoint_path', 'N/A')}")
            return True
        else:
            print(f"❌ Backend: ERROR (Status {response.status_code})")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Backend: NOT RUNNING")
        print("   Start with: python api_server.py")
        return False
    except Exception as e:
        print(f"❌ Backend: ERROR ({e})")
        return False

def check_frontend():
    """Check if frontend is running."""
    try:
        response = requests.get("http://localhost:3000", timeout=5)
        if response.status_code == 200:
            print("✅ Frontend: RUNNING")
            return True
        else:
            print(f"❌ Frontend: ERROR (Status {response.status_code})")
            return False
    except requests.exceptions.ConnectionError:
        print("❌ Frontend: NOT RUNNING")
        print("   Start with: cd synthetic-ehr-frontend && npm run dev")
        return False
    except Exception as e:
        print(f"❌ Frontend: ERROR ({e})")
        return False

def main():
    """Main status check."""
    print("🔍 FairDiff-EHR System Status Check")
    print("=" * 50)
    
    backend_ok = check_backend()
    print()
    frontend_ok = check_frontend()
    print()
    
    if backend_ok and frontend_ok:
        print("🎉 System Status: FULLY OPERATIONAL")
        print()
        print("📱 Access Points:")
        print("   - Frontend: http://localhost:3000")
        print("   - Backend API: http://localhost:8000")
        print("   - API Docs: http://localhost:8000/docs")
        print()
        print("✨ Ready to generate synthetic EHR data!")
        return 0
    else:
        print("⚠️  System Status: PARTIAL OR DOWN")
        print()
        print("Please start the missing services:")
        if not backend_ok:
            print("   Backend: python api_server.py")
        if not frontend_ok:
            print("   Frontend: cd synthetic-ehr-frontend && npm run dev")
        return 1

if __name__ == "__main__":
    sys.exit(main())
