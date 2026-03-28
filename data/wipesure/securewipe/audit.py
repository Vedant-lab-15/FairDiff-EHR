import json
import hashlib
import time
import os


class AuditLogger:
    """Tamper-evident audit logging with SHA-256 hash chaining."""
    
    def __init__(self, log_file='audit_log.json'):
        self.log_file = log_file
        self.log_entries = []
        self._load_existing_logs()
    
    def log_erasure_operation(self, job_id, erasure_metadata):
        """
        Create hash-chained audit entry for erasure operation.
        
        Args:
            job_id: Unique operation identifier
            erasure_metadata: Metadata from erasure module
        
        Returns:
            dict: Generated audit entry
        """
        previous_hash = self._get_chain_head_hash()
        
        # Construct audit entry (excluding current_hash for calculation)
        entry = {
            'job_id': job_id,
            'target_id': erasure_metadata['target_id'],
            'wipe_method': erasure_metadata['method'],
            'overwrite_passes': erasure_metadata['passes'],
            'start_time': erasure_metadata['start_time'],
            'end_time': erasure_metadata['end_time'],
            'execution_time': erasure_metadata['execution_time'],
            'status': erasure_metadata['status'],
            'previous_hash': previous_hash
        }
        
        # Calculate SHA-256 hash of entry
        entry['current_hash'] = self._calculate_entry_hash(entry)
        
        # Append to chain and persist
        self.log_entries.append(entry)
        self._persist_log_chain()
        
        return entry
    
    def _get_chain_head_hash(self):
        """Get hash of most recent log entry (chain head)."""
        if not self.log_entries:
            return "0" * 64  # Genesis block hash
        return self.log_entries[-1]['current_hash']
    
    def _calculate_entry_hash(self, entry_without_hash):
        """Calculate SHA-256 hash of log entry."""
        # Create canonical JSON representation
        canonical_json = json.dumps(entry_without_hash, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(canonical_json.encode('utf-8')).hexdigest()
    
    def _load_existing_logs(self):
        """Load existing audit log chain from disk."""
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, 'r') as f:
                    self.log_entries = json.load(f)
            except (json.JSONDecodeError, IOError):
                self.log_entries = []
    
    def _persist_log_chain(self):
        """Write audit log chain to disk."""
        with open(self.log_file, 'w') as f:
            json.dump(self.log_entries, f, indent=2)
    
    def get_log_chain(self):
        """Return complete audit log chain."""
        return self.log_entries.copy()
    
    def get_chain_length(self):
        """Return number of entries in log chain."""
        return len(self.log_entries)