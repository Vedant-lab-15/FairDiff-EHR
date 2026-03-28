# SecureWipe: Verifiable Data Erasure Audit System

Research prototype implementing cryptographic audit trails for secure data erasure operations.

## System Architecture

The SecureWipe system consists of three core modules:

- **Erasure Module**: Simulates secure data wiping with standard methods (DoD 3-pass, 7-pass, Gutmann 35-pass)
- **Audit Logger**: Generates tamper-evident logs using SHA-256 hash chaining
- **Verification Module**: Validates log chain integrity and detects tampering

## Running the System

### Basic Demonstration
```bash
python main.py
```

Executes complete system demonstration including:
- Multiple erasure operations with different standards
- Audit log generation with hash chaining
- Chain integrity verification
- Tampering detection test

### Performance Analysis
```bash
python experiments.py
```

Runs experimental harness measuring:
- Erasure time vs overwrite passes
- Verification time vs log chain length
- Log file growth vs operation count
- Tampering detection accuracy

## Output Files

- `audit_log.json`: Hash-chained audit log entries
- `experiment_results.json`: Performance measurement data

## Technical Implementation

### Hash Chaining
Each audit entry contains SHA-256 hash of previous entry, creating tamper-evident chain:
```
Entry[n].previous_hash = SHA-256(Entry[n-1])
Entry[n].current_hash = SHA-256(Entry[n] without current_hash)
```

### Erasure Standards
- **DoD 3-pass**: 3 overwrite operations
- **DoD 7-pass**: 7 overwrite operations  
- **Gutmann 35-pass**: 35 overwrite operations

### Verification Algorithm
1. Traverse entire log chain sequentially
2. Verify hash linkage between adjacent entries
3. Recalculate and verify each entry's hash
4. Report specific indices of tampered entries

## Experimental Results

The system generates performance data suitable for IEEE paper tables:

| Passes | Mean Time (s) | Std Dev (s) |
|--------|---------------|-------------|
| 3      | 0.0046        | 0.0001      |
| 7      | 0.0109        | 0.0001      |
| 35     | 0.0557        | 0.0006      |

## Research Applications

This prototype serves as:
- Reference implementation for hash-chained audit systems
- Performance baseline for data erasure audit overhead
- Experimental platform for tampering detection research
- Demonstration of cryptographic log integrity

## Dependencies

- Python 3.6+ standard library only
- No external packages required

## File Structure

```
securewipe/
├── erasure.py          # Secure erasure simulation
├── audit.py            # Hash-chained audit logging
└── verification.py     # Log integrity verification
main.py                 # System demonstration
experiments.py          # Performance analysis harness
```