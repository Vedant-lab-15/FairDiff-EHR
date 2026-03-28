#!/usr/bin/env python3
"""
SecureWipe: Verifiable Data Erasure Audit System
Research prototype for IEEE academic paper
"""

import os
import time
import json
from securewipe.erasure import ErasureModule
from securewipe.audit import AuditLogger
from securewipe.verification import LogVerifier


def generate_job_id():
    """Generate unique job identifier."""
    return f"job_{int(time.time() * 1000000)}"


def execute_erasure_with_audit(erasure_module, audit_logger, target_id, method):
    """Execute erasure operation with audit logging."""
    job_id = generate_job_id()
    
    print(f"Executing: {job_id}")
    print(f"  Target: {target_id}")
    print(f"  Method: {method}")
    
    # Perform erasure
    metadata = erasure_module.wipe_target(target_id, method)
    
    # Create audit entry
    audit_entry = audit_logger.log_erasure_operation(job_id, metadata)
    
    print(f"  Status: {metadata['status']}")
    print(f"  Time: {metadata['execution_time']:.4f}s")
    print(f"  Passes: {metadata['passes']}")
    print(f"  Hash: {audit_entry['current_hash'][:12]}...")
    print()
    
    return job_id, audit_entry


def demonstrate_tampering_detection(verifier):
    """Demonstrate log tampering detection capability."""
    print("Tampering Detection Test")
    print("-" * 25)
    
    # Load original log
    with open('audit_log.json', 'r') as f:
        original_logs = json.load(f)
    
    if len(original_logs) < 2:
        print("Insufficient entries for tampering test")
        return
    
    # Create tampered version
    tampered_logs = original_logs.copy()
    tampered_logs[1]['status'] = 'tampered_status'  # Alter second entry
    
    # Save tampered log
    with open('tampered_log.json', 'w') as f:
        json.dump(tampered_logs, f, indent=2)
    
    # Verify tampered log
    result = verifier.verify_from_file('tampered_log.json')
    
    print(f"Tampered log valid: {result['valid']}")
    print(f"Tampered entries: {result['tampered_entries']}")
    print(f"Result: {result['message']}")
    print()
    
    # Cleanup
    os.remove('tampered_log.json')


def main():
    """Main demonstration of SecureWipe system."""
    print("SecureWipe: Verifiable Data Erasure Audit System")
    print("=" * 55)
    print()
    
    # Initialize system components
    erasure_module = ErasureModule()
    audit_logger = AuditLogger('audit_log.json')
    verifier = LogVerifier()
    
    # Create test targets
    test_targets = [
        ('sensitive_doc.pdf', 'dod_3pass'),
        ('database_backup.sql', 'dod_7pass'),
        ('crypto_keys.bin', 'gutmann_35pass')
    ]
    
    # Create actual test files for realistic simulation
    for target, _ in test_targets:
        with open(target, 'w') as f:
            f.write("Test data for erasure simulation\n" * 50)
    
    print("Phase 1: Secure Erasure Operations")
    print("-" * 35)
    
    # Execute erasure operations
    for target, method in test_targets:
        execute_erasure_with_audit(erasure_module, audit_logger, target, method)
        time.sleep(0.01)  # Brief delay between operations
    
    print("Phase 2: Audit Log Verification")
    print("-" * 30)
    
    # Verify audit log integrity
    verification_result = verifier.verify_from_file('audit_log.json')
    
    print(f"Chain integrity: {verification_result['valid']}")
    print(f"Total entries: {verification_result['total_entries']}")
    print(f"Verified entries: {verification_result['verified_entries']}")
    print(f"Status: {verification_result['message']}")
    print()
    
    print("Phase 3: Tampering Detection")
    print("-" * 28)
    
    # Demonstrate tampering detection
    demonstrate_tampering_detection(verifier)
    
    # Cleanup test files
    for target, _ in test_targets:
        if os.path.exists(target):
            os.remove(target)
    
    print("System demonstration complete.")
    print(f"Audit log saved: audit_log.json")


if __name__ == "__main__":
    main()