"""
MIMIC-IV Data Preprocessing for FairDiff-EHR
Converts MIMIC-IV CSV files into format suitable for fairness-constrained diffusion training.
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import argparse
from tqdm import tqdm


class MIMICPreprocessor:
    """Preprocessor for MIMIC-IV data to create longitudinal EHR sequences."""
    
    def __init__(self, data_dir: str = 'data'):
        """
        Initialize MIMIC preprocessor.
        
        Args:
            data_dir: Directory containing MIMIC-IV CSV files
        """
        self.data_dir = data_dir
        self.label_encoders = {}
        self.scalers = {}
        self.medication_encoder = None
        self.procedure_encoder = None
        
    def load_data(self) -> Dict[str, pd.DataFrame]:
        """Load all MIMIC-IV CSV files."""
        print("Loading MIMIC-IV data files...")
        
        data = {}
        
        # Load patients (demographics)
        patients_path = os.path.join(self.data_dir, 'patients.csv')
        if os.path.exists(patients_path):
            data['patients'] = pd.read_csv(patients_path)
            print(f"Loaded patients: {len(data['patients'])} records")
        
        # Load admissions (if Excel file exists, we'll handle it separately)
        real_patient_path = os.path.join(self.data_dir, 'real_patient_data.csv')
        if os.path.exists(real_patient_path):
            data['admissions'] = pd.read_csv(real_patient_path)
            print(f"Loaded admissions: {len(data['admissions'])} records")
        
        # Load medications
        emar_path = os.path.join(self.data_dir, 'emar.csv')
        if os.path.exists(emar_path):
            data['emar'] = pd.read_csv(emar_path)
            print(f"Loaded EMAR: {len(data['emar'])} records")
            
        prescriptions_path = os.path.join(self.data_dir, 'prescriptions.csv')
        if os.path.exists(prescriptions_path):
            data['prescriptions'] = pd.read_csv(prescriptions_path)
            print(f"Loaded prescriptions: {len(data['prescriptions'])} records")
            
        pharmacy_path = os.path.join(self.data_dir, 'pharmacy.csv')
        if os.path.exists(pharmacy_path):
            data['pharmacy'] = pd.read_csv(pharmacy_path)
            print(f"Loaded pharmacy: {len(data['pharmacy'])} records")
        
        # Load procedures
        procedures_path = os.path.join(self.data_dir, 'procedureevents.csv')
        if os.path.exists(procedures_path):
            data['procedures'] = pd.read_csv(procedures_path)
            print(f"Loaded procedures: {len(data['procedures'])} records")
            
        # Load HCPCS events
        hcpcs_path = os.path.join(self.data_dir, 'hcpcsevents.csv')
        if os.path.exists(hcpcs_path):
            data['hcpcs'] = pd.read_csv(hcpcs_path)
            print(f"Loaded HCPCS: {len(data['hcpcs'])} records")
        
        return data
    
    def extract_demographics(self, patients_df: pd.DataFrame, admissions_df: Optional[pd.DataFrame] = None) -> Dict[str, np.ndarray]:
        """
        Extract and process demographic information.
        
        Args:
            patients_df: Patients dataframe
            admissions_df: Admissions dataframe (optional)
            
        Returns:
            Dictionary of processed demographics
        """
        print("Processing demographics...")
        
        demographics = {}
        
        # Gender: M/F -> 0/1
        if 'gender' in patients_df.columns:
            gender_encoder = LabelEncoder()
            demographics['gender'] = gender_encoder.fit_transform(patients_df['gender'])
            self.label_encoders['gender'] = gender_encoder
            print(f"Gender distribution: {np.bincount(demographics['gender'])}")
        
        # Age groups: <65, >=65
        if 'anchor_age' in patients_df.columns:
            demographics['age_group'] = (patients_df['anchor_age'] >= 65).astype(int)
            print(f"Age group distribution: {np.bincount(demographics['age_group'])}")
        
        # Ethnicity from admissions if available
        if admissions_df is not None and 'race' in admissions_df.columns:
            # Convert ehr_id to string to match subject_id type
            admissions_df = admissions_df.copy()
            admissions_df['ehr_id'] = admissions_df['ehr_id'].astype(str)
            patients_df_copy = patients_df.copy()
            patients_df_copy['subject_id'] = patients_df_copy['subject_id'].astype(str)
            
            # Merge with patients to get ethnicity per patient
            merged = patients_df_copy.merge(admissions_df[['ehr_id', 'race']], 
                                          left_on='subject_id', right_on='ehr_id', how='left')
            
            # Simplify ethnicity to White/Non-White
            ethnicity_white = merged['race'].str.contains('WHITE', case=False, na=False)
            demographics['ethnicity'] = (~ethnicity_white).astype(int)  # 1 for non-white
            print(f"Ethnicity distribution: {np.bincount(demographics['ethnicity'])}")
        else:
            # Create dummy ethnicity if not available
            demographics['ethnicity'] = np.random.randint(0, 2, len(patients_df))
            print("Created dummy ethnicity data")
        
        # Mortality (from death date)
        if 'dod' in patients_df.columns:
            demographics['mortality'] = (~patients_df['dod'].isna()).astype(int)
            print(f"Mortality distribution: {np.bincount(demographics['mortality'])}")
        else:
            demographics['mortality'] = np.random.randint(0, 2, len(patients_df))
            print("Created dummy mortality data")
        
        return demographics
    
    def process_medications(self, emar_df: pd.DataFrame, prescriptions_df: pd.DataFrame, 
                          pharmacy_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process medication data into unified format.
        
        Args:
            emar_df: EMAR dataframe
            prescriptions_df: Prescriptions dataframe  
            pharmacy_df: Pharmacy dataframe
            
        Returns:
            Unified medication dataframe
        """
        print("Processing medications...")
        
        medications = []
        
        # Process EMAR data
        if not emar_df.empty:
            emar_meds = emar_df[['subject_id', 'hadm_id', 'charttime', 'medication', 'event_txt']].copy()
            emar_meds['source'] = 'emar'
            emar_meds['timestamp'] = pd.to_datetime(emar_meds['charttime'])
            emar_meds['status'] = emar_meds['event_txt']
            medications.append(emar_meds[['subject_id', 'hadm_id', 'timestamp', 'medication', 'status', 'source']])
        
        # Process prescriptions
        if not prescriptions_df.empty:
            rx_meds = prescriptions_df[['subject_id', 'hadm_id', 'starttime', 'drug', 'dose_val_rx', 'route']].copy()
            rx_meds['source'] = 'prescriptions'
            rx_meds['timestamp'] = pd.to_datetime(rx_meds['starttime'])
            rx_meds['medication'] = rx_meds['drug']
            rx_meds['status'] = 'prescribed'
            medications.append(rx_meds[['subject_id', 'hadm_id', 'timestamp', 'medication', 'status', 'source']])
        
        # Process pharmacy
        if not pharmacy_df.empty:
            pharm_meds = pharmacy_df[['subject_id', 'hadm_id', 'starttime', 'medication', 'status']].copy()
            pharm_meds['source'] = 'pharmacy'
            pharm_meds['timestamp'] = pd.to_datetime(pharm_meds['starttime'])
            medications.append(pharm_meds[['subject_id', 'hadm_id', 'timestamp', 'medication', 'status', 'source']])
        
        # Combine all medication data
        if medications:
            all_meds = pd.concat(medications, ignore_index=True)
            all_meds = all_meds.dropna(subset=['medication', 'timestamp'])
            all_meds = all_meds.sort_values(['subject_id', 'timestamp'])
            print(f"Total medication events: {len(all_meds)}")
            return all_meds
        else:
            return pd.DataFrame()
    
    def process_procedures(self, procedures_df: pd.DataFrame, hcpcs_df: pd.DataFrame) -> pd.DataFrame:
        """
        Process procedure data into unified format.
        
        Args:
            procedures_df: Procedure events dataframe
            hcpcs_df: HCPCS events dataframe
            
        Returns:
            Unified procedures dataframe
        """
        print("Processing procedures...")
        
        procedures = []
        
        # Process procedure events
        if not procedures_df.empty:
            proc_events = procedures_df[['subject_id', 'hadm_id', 'starttime', 'itemid', 'ordercategorydescription']].copy()
            proc_events['source'] = 'procedures'
            proc_events['timestamp'] = pd.to_datetime(proc_events['starttime'])
            proc_events['procedure'] = proc_events['ordercategorydescription'].fillna('Unknown')
            proc_events['code'] = proc_events['itemid'].astype(str)
            procedures.append(proc_events[['subject_id', 'hadm_id', 'timestamp', 'procedure', 'code', 'source']])
        
        # Process HCPCS events
        if not hcpcs_df.empty:
            hcpcs_events = hcpcs_df[['subject_id', 'hadm_id', 'chartdate', 'hcpcs_cd', 'short_description']].copy()
            hcpcs_events['source'] = 'hcpcs'
            hcpcs_events['timestamp'] = pd.to_datetime(hcpcs_events['chartdate'])
            hcpcs_events['procedure'] = hcpcs_events['short_description']
            hcpcs_events['code'] = hcpcs_events['hcpcs_cd']
            procedures.append(hcpcs_events[['subject_id', 'hadm_id', 'timestamp', 'procedure', 'code', 'source']])
        
        # Combine all procedure data
        if procedures:
            all_procedures = pd.concat(procedures, ignore_index=True)
            all_procedures = all_procedures.dropna(subset=['procedure', 'timestamp'])
            all_procedures = all_procedures.sort_values(['subject_id', 'timestamp'])
            print(f"Total procedure events: {len(all_procedures)}")
            return all_procedures
        else:
            return pd.DataFrame()
    
    def create_vocabulary(self, medications_df: pd.DataFrame, procedures_df: pd.DataFrame, 
                         max_features: int = 1000) -> Dict[str, any]:
        """
        Create vocabularies for medications and procedures.
        
        Args:
            medications_df: Processed medications dataframe
            procedures_df: Processed procedures dataframe
            max_features: Maximum number of features to keep
            
        Returns:
            Dictionary containing encoders and vocabularies
        """
        print("Creating vocabularies...")
        
        vocabularies = {}
        
        # Medication vocabulary
        if not medications_df.empty:
            unique_meds = medications_df['medication'].value_counts().head(max_features//2)
            med_vocab = {med: idx for idx, med in enumerate(unique_meds.index)}
            vocabularies['medications'] = med_vocab
            print(f"Medication vocabulary size: {len(med_vocab)}")
        
        # Procedure vocabulary  
        if not procedures_df.empty:
            unique_procs = procedures_df['procedure'].value_counts().head(max_features//2)
            proc_vocab = {proc: idx for idx, proc in enumerate(unique_procs.index)}
            vocabularies['procedures'] = proc_vocab
            print(f"Procedure vocabulary size: {len(proc_vocab)}")
        
        return vocabularies
    
    def create_patient_sequences(self, medications_df: pd.DataFrame, procedures_df: pd.DataFrame,
                               vocabularies: Dict[str, dict], max_seq_len: int = 50,
                               time_window_hours: int = 24) -> Tuple[np.ndarray, List[int]]:
        """
        Create temporal sequences for each patient.
        
        Args:
            medications_df: Processed medications dataframe
            procedures_df: Processed procedures dataframe
            vocabularies: Feature vocabularies
            max_seq_len: Maximum sequence length
            time_window_hours: Time window for aggregating events (hours)
            
        Returns:
            Tuple of (sequences_array, patient_ids)
        """
        print("Creating patient sequences...")
        
        # Get all unique patients
        all_patients = set()
        if not medications_df.empty:
            all_patients.update(medications_df['subject_id'].unique())
        if not procedures_df.empty:
            all_patients.update(procedures_df['subject_id'].unique())
        
        all_patients = sorted(list(all_patients))
        print(f"Processing {len(all_patients)} patients")
        
        # Calculate feature dimensions
        med_vocab_size = len(vocabularies.get('medications', {}))
        proc_vocab_size = len(vocabularies.get('procedures', {}))
        feature_dim = med_vocab_size + proc_vocab_size + 2  # +2 for timestamp features
        
        sequences = []
        valid_patients = []
        
        for patient_id in tqdm(all_patients, desc="Processing patients"):
            # Get patient events
            patient_meds = medications_df[medications_df['subject_id'] == patient_id] if not medications_df.empty else pd.DataFrame()
            patient_procs = procedures_df[procedures_df['subject_id'] == patient_id] if not procedures_df.empty else pd.DataFrame()
            
            # Combine and sort by timestamp
            events = []
            
            for _, med in patient_meds.iterrows():
                events.append({
                    'timestamp': med['timestamp'],
                    'type': 'medication',
                    'item': med['medication']
                })
            
            for _, proc in patient_procs.iterrows():
                events.append({
                    'timestamp': proc['timestamp'],
                    'type': 'procedure', 
                    'item': proc['procedure']
                })
            
            if not events:
                continue  # Skip patients with no events
                
            events = sorted(events, key=lambda x: x['timestamp'])
            
            # Create time windows
            if len(events) == 0:
                continue
                
            start_time = events[0]['timestamp']
            sequence = []
            
            current_window_start = start_time
            window_features = np.zeros(feature_dim)
            
            for event in events:
                # Check if we need to start a new time window
                hours_diff = (event['timestamp'] - current_window_start).total_seconds() / 3600
                
                if hours_diff >= time_window_hours:
                    # Save current window and start new one
                    if np.any(window_features):  # Only add non-empty windows
                        sequence.append(window_features.copy())
                    
                    current_window_start = event['timestamp']
                    window_features = np.zeros(feature_dim)
                
                # Add event to current window
                if event['type'] == 'medication' and event['item'] in vocabularies.get('medications', {}):
                    idx = vocabularies['medications'][event['item']]
                    window_features[idx] = 1
                elif event['type'] == 'procedure' and event['item'] in vocabularies.get('procedures', {}):
                    idx = med_vocab_size + vocabularies['procedures'][event['item']]
                    window_features[idx] = 1
                
                # Add temporal features
                window_features[-2] = hours_diff / 24.0  # Days since start
                window_features[-1] = event['timestamp'].hour / 24.0  # Hour of day
            
            # Add final window
            if np.any(window_features):
                sequence.append(window_features.copy())
            
            # Pad or truncate sequence
            if len(sequence) > max_seq_len:
                sequence = sequence[:max_seq_len]
            elif len(sequence) < max_seq_len:
                # Pad with zeros
                padding = [np.zeros(feature_dim) for _ in range(max_seq_len - len(sequence))]
                sequence.extend(padding)
            
            if len(sequence) == max_seq_len:  # Only keep patients with valid sequences
                sequences.append(np.array(sequence))
                valid_patients.append(patient_id)
        
        sequences_array = np.array(sequences)
        print(f"Created sequences for {len(valid_patients)} patients")
        print(f"Sequence shape: {sequences_array.shape}")
        
        return sequences_array, valid_patients
    
    def preprocess_mimic_data(self, max_seq_len: int = 50, max_features: int = 1000,
                            time_window_hours: int = 24) -> Dict[str, any]:
        """
        Complete preprocessing pipeline for MIMIC-IV data.
        
        Args:
            max_seq_len: Maximum sequence length
            max_features: Maximum number of features
            time_window_hours: Time window for event aggregation
            
        Returns:
            Dictionary containing processed data
        """
        print("Starting MIMIC-IV preprocessing pipeline...")
        
        # Load data
        data = self.load_data()
        
        if 'patients' not in data:
            raise ValueError("patients.csv not found in data directory")
        
        # Extract demographics
        demographics = self.extract_demographics(
            data['patients'], 
            data.get('admissions')
        )
        
        # Process medications
        medications_df = pd.DataFrame()
        if any(key in data for key in ['emar', 'prescriptions', 'pharmacy']):
            medications_df = self.process_medications(
                data.get('emar', pd.DataFrame()),
                data.get('prescriptions', pd.DataFrame()),
                data.get('pharmacy', pd.DataFrame())
            )
        
        # Process procedures
        procedures_df = pd.DataFrame()
        if any(key in data for key in ['procedures', 'hcpcs']):
            procedures_df = self.process_procedures(
                data.get('procedures', pd.DataFrame()),
                data.get('hcpcs', pd.DataFrame())
            )
        
        # Create vocabularies
        vocabularies = self.create_vocabulary(medications_df, procedures_df, max_features)
        
        # Create patient sequences
        sequences, valid_patients = self.create_patient_sequences(
            medications_df, procedures_df, vocabularies, max_seq_len, time_window_hours
        )
        
        # Filter demographics to match valid patients
        patients_df = data['patients']
        
        # Create mapping from subject_id to index in valid_patients
        valid_patient_set = set(valid_patients)
        patient_to_idx = {pid: idx for idx, pid in enumerate(valid_patients)}
        
        # Filter demographics to only include valid patients
        filtered_demographics = {}
        for key, values in demographics.items():
            # Get indices of patients that are in valid_patients
            valid_indices = []
            for i, subject_id in enumerate(patients_df['subject_id']):
                if subject_id in valid_patient_set:
                    valid_indices.append(i)
            
            # Filter demographics using valid indices
            if len(valid_indices) == len(valid_patients):
                filtered_demographics[key] = values[valid_indices]
            else:
                # If sizes don't match, create array matching valid_patients order
                filtered_values = np.zeros(len(valid_patients), dtype=values.dtype)
                for i, subject_id in enumerate(valid_patients):
                    # Find this patient in the original patients_df
                    patient_idx = np.where(patients_df['subject_id'] == subject_id)[0]
                    if len(patient_idx) > 0:
                        filtered_values[i] = values[patient_idx[0]]
                    else:
                        # Default value if patient not found
                        filtered_values[i] = 0
                filtered_demographics[key] = filtered_values
        
        print(f"Final dataset: {len(valid_patients)} patients, {sequences.shape[1]} timesteps, {sequences.shape[2]} features")
        
        return {
            'ehr_data': sequences,
            'demographics': filtered_demographics,
            'patient_ids': valid_patients,
            'vocabularies': vocabularies,
            'metadata': {
                'max_seq_len': max_seq_len,
                'max_features': max_features,
                'time_window_hours': time_window_hours,
                'feature_dim': sequences.shape[2],
                'n_patients': len(valid_patients)
            }
        }


def main():
    """Main preprocessing function."""
    parser = argparse.ArgumentParser(description='Preprocess MIMIC-IV data for FairDiff-EHR')
    
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Directory containing MIMIC-IV CSV files')
    parser.add_argument('--output_dir', type=str, default='processed_data',
                       help='Output directory for processed data')
    parser.add_argument('--max_seq_len', type=int, default=50,
                       help='Maximum sequence length')
    parser.add_argument('--max_features', type=int, default=1000,
                       help='Maximum number of features')
    parser.add_argument('--time_window_hours', type=int, default=24,
                       help='Time window for event aggregation (hours)')
    parser.add_argument('--train_split', type=float, default=0.8,
                       help='Training data split ratio')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize preprocessor
    preprocessor = MIMICPreprocessor(args.data_dir)
    
    # Preprocess data
    processed_data = preprocessor.preprocess_mimic_data(
        max_seq_len=args.max_seq_len,
        max_features=args.max_features,
        time_window_hours=args.time_window_hours
    )
    
    # Split into train/test with stratification to ensure both sets have mortality cases
    from sklearn.model_selection import train_test_split
    
    n_samples = len(processed_data['patient_ids'])
    indices = np.arange(n_samples)
    
    # Use mortality for stratification if available
    if 'mortality' in processed_data['demographics']:
        mortality_labels = processed_data['demographics']['mortality']
        print(f"Stratifying by mortality: {np.sum(mortality_labels)}/{len(mortality_labels)} positive cases")
        
        train_idx, test_idx = train_test_split(
            indices, 
            test_size=1-args.train_split,
            stratify=mortality_labels,
            random_state=42
        )
    else:
        # Fallback to random split if no mortality labels
        train_idx, test_idx = train_test_split(
            indices,
            test_size=1-args.train_split,
            random_state=42
        )
    
    # Create train split
    train_data = {
        'data': processed_data['ehr_data'][train_idx],
        'ehr_data': processed_data['ehr_data'][train_idx],
        **{key: values[train_idx] for key, values in processed_data['demographics'].items()}
    }
    
    # Create test split
    test_data = {
        'data': processed_data['ehr_data'][test_idx],
        'ehr_data': processed_data['ehr_data'][test_idx],
        **{key: values[test_idx] for key, values in processed_data['demographics'].items()}
    }
    
    # Print split statistics
    if 'mortality' in processed_data['demographics']:
        train_mortality = train_data['mortality']
        test_mortality = test_data['mortality']
        print(f"Train mortality: {np.sum(train_mortality)}/{len(train_mortality)} ({100*np.mean(train_mortality):.1f}%)")
        print(f"Test mortality: {np.sum(test_mortality)}/{len(test_mortality)} ({100*np.mean(test_mortality):.1f}%)")
    
    # Save processed data
    train_path = os.path.join(args.output_dir, 'mimic_train.npz')
    test_path = os.path.join(args.output_dir, 'mimic_test.npz')
    
    np.savez(train_path, **train_data)
    np.savez(test_path, **test_data)
    
    # Save metadata
    metadata_path = os.path.join(args.output_dir, 'metadata.json')
    import json
    with open(metadata_path, 'w') as f:
        json.dump(processed_data['metadata'], f, indent=2)
    
    print(f"\nPreprocessing completed!")
    print(f"Training data: {train_path} (shape: {train_data['data'].shape})")
    print(f"Test data: {test_path} (shape: {test_data['data'].shape})")
    print(f"Metadata: {metadata_path}")
    
    # Print summary statistics
    print(f"\nDataset Summary:")
    print(f"Total patients: {n_samples}")
    print(f"Training patients: {len(train_data['data'])}")
    print(f"Test patients: {len(test_data['data'])}")
    print(f"Sequence length: {processed_data['metadata']['max_seq_len']}")
    print(f"Feature dimension: {processed_data['metadata']['feature_dim']}")
    
    print(f"\nDemographic Distribution (Training):")
    for key, values in train_data.items():
        if key not in ['data', 'ehr_data'] and isinstance(values, np.ndarray):
            if len(np.unique(values)) <= 10:  # Only show for categorical variables
                unique, counts = np.unique(values, return_counts=True)
                print(f"  {key}: {dict(zip(unique, counts))}")


if __name__ == '__main__':
    main()