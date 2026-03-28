import json
import hashlib


class LogVerifier:
    """Cryptographic verification of audit log chain integrity."""
    
    def verify_chain_integrity(self, log_chain):
        """
        Verify complete audit log chain for tampering.
        
        Args:
            log_chain: List of audit log entries
        
        Returns:
            dict: Verification results with tampering details
        """
        if not log_chain:
            return self._create_verification_result(True, 0, 0, [], "Empty chain")
        
        tampered_indices = []
        verified_count = 0
        
        for index, entry in enumerate(log_chain):
            if self._verify_single_entry(entry, log_chain, index):
                verified_count += 1
            else:
                tampered_indices.append(index)
        
        is_valid = len(tampered_indices) == 0
        message = "Chain integrity verified" if is_valid else f"Tampering detected at indices: {tampered_indices}"
        
        return self._create_verification_result(
            is_valid, len(log_chain), verified_count, tampered_indices, message
        )
    
    def verify_from_file(self, log_file_path):
        """
        Load and verify audit log from file.
        
        Args:
            log_file_path: Path to audit log JSON file
        
        Returns:
            dict: Verification results
        """
        try:
            with open(log_file_path, 'r') as f:
                log_chain = json.load(f)
            return self.verify_chain_integrity(log_chain)
        except FileNotFoundError:
            return self._create_verification_result(False, 0, 0, [], "Log file not found")
        except json.JSONDecodeError:
            return self._create_verification_result(False, 0, 0, [], "Invalid JSON format")
        except Exception as e:
            return self._create_verification_result(False, 0, 0, [], f"Verification error: {e}")
    
    def _verify_single_entry(self, entry, log_chain, index):
        """Verify individual log entry integrity."""
        # Verify hash chain linkage
        if not self._verify_chain_linkage(entry, log_chain, index):
            return False
        
        # Verify entry hash integrity
        if not self._verify_entry_hash(entry):
            return False
        
        return True
    
    def _verify_chain_linkage(self, entry, log_chain, index):
        """Verify hash chain linkage between entries."""
        expected_previous_hash = "0" * 64 if index == 0 else log_chain[index - 1]['current_hash']
        return entry['previous_hash'] == expected_previous_hash
    
    def _verify_entry_hash(self, entry):
        """Verify SHA-256 hash of individual entry."""
        # Extract entry data without current_hash
        entry_without_hash = {k: v for k, v in entry.items() if k != 'current_hash'}
        
        # Recalculate hash
        canonical_json = json.dumps(entry_without_hash, sort_keys=True, separators=(',', ':'))
        calculated_hash = hashlib.sha256(canonical_json.encode('utf-8')).hexdigest()
        
        return entry['current_hash'] == calculated_hash
    
    def _create_verification_result(self, valid, total, verified, tampered, message):
        """Create standardized verification result."""
        return {
            'valid': valid,
            'total_entries': total,
            'verified_entries': verified,
            'tampered_entries': tampered,
            'message': message
        }