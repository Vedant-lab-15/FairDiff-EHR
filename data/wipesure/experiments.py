#!/usr/bin/env python3
"""
Experimental harness for SecureWipe performance analysis
Generates data suitable for IEEE paper tables and figures
"""

import time
import statistics
import json
from securewipe.erasure import ErasureModule
from securewipe.audit import AuditLogger
from securewipe.verification import LogVerifier


class ExperimentHarness:
    """Experimental measurement framework for SecureWipe system."""
    
    def __init__(self):
        self.erasure_module = ErasureModule()
        self.results = {}
    
    def measure_erasure_time_vs_passes(self):
        """Measure erasure time as function of overwrite passes."""
        print("Experiment 1: Erasure Time vs Overwrite Passes")
        print("-" * 45)
        
        pass_counts = [1, 3, 7, 15, 35, 50]
        target_id = "test_target.bin"
        
        # Create test file
        with open(target_id, 'w') as f:
            f.write("X" * 1024 * 100)  # 100KB test file
        
        results = {}
        
        for passes in pass_counts:
            execution_times = []
            
            # Multiple runs for statistical significance
            for run in range(10):
                metadata = self.erasure_module.wipe_target(target_id, 'dod_3pass', custom_passes=passes)
                execution_times.append(metadata['execution_time'])
            
            mean_time = statistics.mean(execution_times)
            std_time = statistics.stdev(execution_times) if len(execution_times) > 1 else 0
            
            results[passes] = {
                'mean_time': mean_time,
                'std_time': std_time,
                'samples': len(execution_times)
            }
            
            print(f"  {passes:2d} passes: {mean_time:.4f}s ± {std_time:.4f}s")
        
        # Cleanup
        import os
        os.remove(target_id)
        
        self.results['erasure_time_vs_passes'] = results
        return results
    
    def measure_verification_time_vs_log_size(self):
        """Measure verification time as function of log chain length."""
        print("\nExperiment 2: Verification Time vs Log Chain Length")
        print("-" * 50)
        
        verifier = LogVerifier()
        audit_logger = AuditLogger('experiment_log.json')
        
        chain_lengths = [10, 25, 50, 100, 250, 500]
        results = {}
        
        for length in chain_lengths:
            # Build log chain of specified length
            audit_logger.log_entries = []  # Reset chain
            
            for i in range(length):
                metadata = self.erasure_module.wipe_target(f'target_{i}', 'dod_3pass')
                audit_logger.log_erasure_operation(f'job_{i}', metadata)
            
            # Measure verification time
            verification_times = []
            for run in range(5):
                start_time = time.time()
                result = verifier.verify_chain_integrity(audit_logger.get_log_chain())
                verification_time = time.time() - start_time
                verification_times.append(verification_time)
            
            mean_time = statistics.mean(verification_times)
            std_time = statistics.stdev(verification_times) if len(verification_times) > 1 else 0
            
            results[length] = {
                'mean_time': mean_time,
                'std_time': std_time,
                'chain_valid': result['valid']
            }
            
            print(f"  {length:3d} entries: {mean_time:.6f}s ± {std_time:.6f}s")
        
        # Cleanup
        import os
        if os.path.exists('experiment_log.json'):
            os.remove('experiment_log.json')
        
        self.results['verification_time_vs_log_size'] = results
        return results
    
    def measure_log_growth_vs_wipe_count(self):
        """Measure audit log file size growth vs number of wipe operations."""
        print("\nExperiment 3: Log File Growth vs Wipe Operations")
        print("-" * 45)
        
        audit_logger = AuditLogger('growth_experiment.json')
        wipe_counts = [10, 50, 100, 500, 1000]
        results = {}
        
        for wipe_count in wipe_counts:
            # Reset log
            audit_logger.log_entries = []
            
            # Generate specified number of wipe operations
            for i in range(wipe_count):
                metadata = self.erasure_module.wipe_target(f'file_{i}.dat', 'dod_3pass')
                audit_logger.log_erasure_operation(f'wipe_{i}', metadata)
            
            # Measure log file size
            import os
            log_size_bytes = os.path.getsize('growth_experiment.json')
            log_size_kb = log_size_bytes / 1024
            
            results[wipe_count] = {
                'log_size_bytes': log_size_bytes,
                'log_size_kb': log_size_kb,
                'bytes_per_entry': log_size_bytes / wipe_count
            }
            
            print(f"  {wipe_count:4d} wipes: {log_size_kb:.2f} KB ({log_size_bytes / wipe_count:.1f} bytes/entry)")
        
        # Cleanup
        import os
        if os.path.exists('growth_experiment.json'):
            os.remove('growth_experiment.json')
        
        self.results['log_growth_vs_wipe_count'] = results
        return results
    
    def measure_tampering_detection_accuracy(self):
        """Measure tampering detection accuracy and false positive rate."""
        print("\nExperiment 4: Tampering Detection Accuracy")
        print("-" * 40)
        
        verifier = LogVerifier()
        audit_logger = AuditLogger('tampering_test.json')
        
        # Create baseline log chain
        chain_length = 100
        for i in range(chain_length):
            metadata = self.erasure_module.wipe_target(f'test_{i}', 'dod_3pass')
            audit_logger.log_erasure_operation(f'baseline_{i}', metadata)
        
        original_chain = audit_logger.get_log_chain()
        
        # Test 1: Verify clean chain (should be 100% valid)
        clean_result = verifier.verify_chain_integrity(original_chain)
        
        # Test 2: Test tampering detection at different positions
        tampering_results = {}
        tamper_positions = [0, 25, 50, 75, 99]  # Different positions in chain
        
        for pos in tamper_positions:
            tampered_chain = original_chain.copy()
            tampered_chain[pos]['status'] = 'tampered_entry'  # Alter entry
            
            tamper_result = verifier.verify_chain_integrity(tampered_chain)
            tampering_results[pos] = {
                'detected': not tamper_result['valid'],
                'tampered_entries': tamper_result['tampered_entries'],
                'correct_position': pos in tamper_result['tampered_entries']
            }
        
        results = {
            'clean_chain_valid': clean_result['valid'],
            'tampering_detection': tampering_results
        }
        
        print(f"  Clean chain valid: {clean_result['valid']}")
        print(f"  Tampering detection rate: {sum(1 for r in tampering_results.values() if r['detected']) / len(tampering_results) * 100:.1f}%")
        print(f"  Position accuracy: {sum(1 for r in tampering_results.values() if r['correct_position']) / len(tampering_results) * 100:.1f}%")
        
        # Cleanup
        import os
        if os.path.exists('tampering_test.json'):
            os.remove('tampering_test.json')
        
        self.results['tampering_detection_accuracy'] = results
        return results
    
    def save_results(self, filename='experiment_results.json'):
        """Save all experimental results to JSON file."""
        with open(filename, 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\nExperimental results saved to {filename}")
    
    def print_summary_table(self):
        """Print summary table suitable for IEEE paper."""
        print("\nSummary Table for IEEE Paper")
        print("=" * 40)
        
        if 'erasure_time_vs_passes' in self.results:
            print("\nTable 1: Erasure Performance vs Overwrite Passes")
            print("Passes | Mean Time (s) | Std Dev (s)")
            print("-------|---------------|------------")
            for passes, data in self.results['erasure_time_vs_passes'].items():
                print(f"{passes:6d} | {data['mean_time']:11.4f} | {data['std_time']:10.4f}")
        
        if 'verification_time_vs_log_size' in self.results:
            print("\nTable 2: Verification Performance vs Chain Length")
            print("Entries | Mean Time (s) | Std Dev (s)")
            print("--------|---------------|------------")
            for length, data in self.results['verification_time_vs_log_size'].items():
                print(f"{length:7d} | {data['mean_time']:11.6f} | {data['std_time']:10.6f}")


def main():
    """Run complete experimental suite."""
    print("SecureWipe Experimental Harness")
    print("=" * 35)
    print("Generating data for IEEE paper analysis")
    print()
    
    harness = ExperimentHarness()
    
    # Run all experiments
    harness.measure_erasure_time_vs_passes()
    harness.measure_verification_time_vs_log_size()
    harness.measure_log_growth_vs_wipe_count()
    harness.measure_tampering_detection_accuracy()
    
    # Save results and print summary
    harness.save_results()
    harness.print_summary_table()
    
    print("\nExperimental analysis complete.")


if __name__ == "__main__":
    main()