import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy import stats
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import time
from datetime import datetime
import warnings

# Suppress TensorFlow warnings
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='Compiled the loaded model')

# ========================================
# STEP 1: LOAD AND PROCESS DATA
    # ========================================

def load_sisfall_data(dataset_path):
    """
    Load all text files from SisFall dataset
    Returns: X (sensor data), y (labels: 0=ADL, 1=Fall)
    """
    print("Loading SisFall dataset...")
    
    all_data = []
    all_labels = []
    
    # Get all subject folders
    folders = [f for f in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, f))]
    
    for folder in folders:
        folder_path = os.path.join(dataset_path, folder)
        files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]
        
        for file in files:
            file_path = os.path.join(folder_path, file)
            
            # Read sensor data (expect at least 3 columns: accel_x, accel_y, accel_z)
            try:
                # SisFall .txt files use comma-space as separator and end with semicolon
                data = pd.read_csv(file_path, 
                                 header=None, 
                                 sep=r',\s*',  # Comma followed by optional whitespace
                                 engine='python',
                                 on_bad_lines='skip',
                                 dtype=str)  # Read as strings first to handle all content
                
                # Remove semicolons from the last column
                if not data.empty:
                    data.iloc[:, -1] = data.iloc[:, -1].str.replace(';', '')
                
                # Convert all columns to numeric, replacing errors with NaN
                data = data.apply(pd.to_numeric, errors='coerce')
                
                # Drop rows with NaNs/non-numeric content
                data = data.dropna()
                if data.empty:
                    print(f"Warning: {file} contains no numeric data after conversion - skipping.")
                    continue

                # Ensure at least 3 columns. If more columns exist, take the first 3 (x,y,z)
                if data.shape[1] < 3:
                    print(f"Warning: {file} has {data.shape[1]} columns (expected >=3) - skipping.")
                    continue

                sensor_values = data.iloc[:, :3].values

                # Extract features from the time series
                try:
                    features = extract_features(sensor_values)
                except Exception as e:
                    print(f"Error extracting features from {file}: {e}")
                    continue

                all_data.append(features)

                # Label: F = Fall (1), D = Daily activity (0)
                if file.startswith('F'):
                    all_labels.append(1)  # Fall
                else:
                    all_labels.append(0)  # ADL (Activities of Daily Living)

            except Exception as e:
                print(f"Error reading {file}: {e}")
                continue
    
    if len(all_data) == 0:
        raise RuntimeError(f"No valid samples loaded from dataset path: {dataset_path}. Check DATASET_PATH and file formats.")

    print(f"Loaded {len(all_data)} samples")
    print(f"Falls: {sum(all_labels)}, ADL: {len(all_labels) - sum(all_labels)}")

    return np.array(all_data), np.array(all_labels)


def extract_features(sensor_data):
    """
    Extract comprehensive features from raw sensor data
    Input: sensor_data with shape (time_steps, 3) for x, y, z accelerometer
    """
    features = []
    
    try:
        sensor_data = np.asarray(sensor_data, dtype=np.float64)
        
        # Time-domain features for each axis (x, y, z)
        for axis in range(sensor_data.shape[1]):
            axis_data = sensor_data[:, axis]
            
            # Basic statistics (5 features per axis)
            features.extend([
                float(np.mean(axis_data)),
                float(np.std(axis_data)),
                float(np.min(axis_data)),
                float(np.max(axis_data)),
                float(np.median(axis_data))
            ])
        
        # Overall magnitude features
        magnitude = np.sqrt(np.sum(np.square(sensor_data), axis=1))
        features.extend([
            float(np.mean(magnitude)),
            float(np.max(magnitude)),
            float(np.min(magnitude)),
            float(np.std(magnitude))
        ])
        
        # Advanced statistical features
        features.extend([
            float(stats.skew(magnitude)),  # Skewness
            float(stats.kurtosis(magnitude)),  # Kurtosis
            float(np.percentile(magnitude, 25)),  # 25th percentile
            float(np.percentile(magnitude, 75)),  # 75th percentile
        ])
        
    except (ValueError, TypeError) as e:
        print(f"Error in feature extraction: {str(e)}")
        raise
    
    return features


# ========================================
# STEP 2: BUILD DEEP LEARNING MODEL
# ========================================

def create_model(input_shape):
    
    model = keras.Sequential([
        layers.Input(shape=(input_shape,)),
        
        # Hidden layers
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),
        
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        
        # Output layer (binary classification: fall or not)
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model


# ========================================
# STEP 3: TRAIN THE MODEL
# ========================================

def train_model(dataset_path):
    """
    Complete training pipeline
    """
    # Load data
    X, y = load_sisfall_data(dataset_path)
    
    # Split into train and test sets
    # Check class balance to decide whether to use stratify (requires >=2 samples per class)
    unique, counts = np.unique(y, return_counts=True)
    if len(unique) < 2:
        raise ValueError(f"Need at least two classes for training, found classes: {unique}")
    stratify_arg = y if np.all(counts >= 2) else None
    if stratify_arg is None:
        print("Warning: some classes have fewer than 2 samples; proceeding without stratify in train_test_split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_arg
    )
    
    # Normalize the data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Create model
    model = create_model(X_train.shape[1])
    print("\nModel architecture:")
    model.summary()
    
    # Train model
    print("\nTraining model...")
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=30,
        batch_size=32,
        verbose=1
    )
    
    # Evaluate
    print("\nEvaluating model...")
    test_loss, test_acc = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    
    # Plot training history
    plot_training_history(history)
    
    # Save model and scaler
    model.save('fall_detection_model.h5')
    np.save('scaler_mean.npy', scaler.mean_)
    np.save('scaler_scale.npy', scaler.scale_)
    print("\nModel saved successfully!")
    
    return model, scaler


def plot_training_history(history):
    """
    Plot training accuracy and loss
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Train')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title('Model Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Loss
    ax2.plot(history.history['loss'], label='Train')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title('Model Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Training history plot saved!")
    plt.show()


# ========================================
# STEP 4: SIMULATED IoT MONITORING SYSTEM
# ========================================

class IoTFallDetector:
    """
    IoT device using REAL sensor data from test set
    """
    def __init__(self, model_path='fall_detection_model.h5', test_data_path=None):
        print("Initializing IoT Fall Detector...")
        
        # Load trained model
        self.model = keras.models.load_model(model_path)
        
        # Load scaler parameters
        self.scaler_mean = np.load('scaler_mean.npy')
        self.scaler_scale = np.load('scaler_scale.npy')
        
        # Load real test files
        self.test_files = []
        if test_data_path:
            self._load_test_files(test_data_path)
        
        print(f"IoT Device Ready! Loaded {len(self.test_files)} test samples")
    
    def _load_test_files(self, dataset_path):
        """Load actual sensor files from dataset"""
        folders = [f for f in os.listdir(dataset_path) 
                  if os.path.isdir(os.path.join(dataset_path, f))]
        
        for folder in folders:
            folder_path = os.path.join(dataset_path, folder)
            files = [f for f in os.listdir(folder_path) if f.endswith('.txt')]
            
            for file in files[:5]:  # Take first 5 files per folder for demo
                file_path = os.path.join(folder_path, file)
                try:
                    data = pd.read_csv(file_path, header=None, sep=r',\s*', 
                                     engine='python', on_bad_lines='skip', dtype=str)
                    if not data.empty:
                        data.iloc[:, -1] = data.iloc[:, -1].str.replace(';', '')
                    data = data.apply(pd.to_numeric, errors='coerce').dropna()
                    
                    if data.shape[1] >= 3 and len(data) > 0:
                        sensor_values = data.iloc[:, :3].values
                        is_fall = file.startswith('F')
                        self.test_files.append({
                            'data': sensor_values,
                            'label': is_fall,
                            'filename': file
                        })
                except Exception as e:
                    continue
    
    def get_real_sensor_reading(self):
        """Get a random real sensor recording from test set"""
        if not self.test_files:
            raise ValueError("No test files loaded!")
        
        sample = np.random.choice(self.test_files)
        return sample['data'], sample['label'], sample['filename']
    
    def detect_fall(self, sensor_data):
        """Detect if sensor data indicates a fall"""
        features = extract_features(sensor_data)
        features = np.array(features).reshape(1, -1)
        features = (features - self.scaler_mean) / self.scaler_scale
        prediction = self.model.predict(features, verbose=0)[0][0]
        return prediction
    
    def monitor(self, duration_seconds=30):
        """Monitor using REAL sensor data"""
        print(f"\n{'='*60}")
        print("FALL DETECTION MONITORING (REAL DATA)")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        reading_count = 0
        correct_predictions = 0
        
        while time.time() - start_time < duration_seconds:
            reading_count += 1
            
            # Get REAL sensor reading
            sensor_data, actual_label, filename = self.get_real_sensor_reading()
            
            # Detect fall
            fall_probability = self.detect_fall(sensor_data)
            predicted_fall = fall_probability > 0.5
            
            # Check if prediction is correct
            is_correct = predicted_fall == actual_label
            if is_correct:
                correct_predictions += 1
            
            current_time = datetime.now().strftime("%H:%M:%S")
            
            # Display result
            status = "✓ CORRECT" if is_correct else "✗ WRONG"
            actual_str = "FALL" if actual_label else "NORMAL"
            
            if predicted_fall:
                print(f"⚠️  [{current_time}] FALL DETECTED! Prob: {fall_probability:.2%} | "
                      f"Actual: {actual_str} | {status}")
                print(f"    📱 Alert sent | 📄 File: {filename}")
            else:
                print(f"✓  [{current_time}] Normal activity (Prob: {fall_probability:.2%}) | "
                      f"Actual: {actual_str} | {status}")
            
            time.sleep(2)
        
        accuracy = (correct_predictions / reading_count) * 100
        print(f"\n{'='*60}")
        print(f"Monitoring complete. Readings: {reading_count}")
        print(f"Accuracy: {correct_predictions}/{reading_count} = {accuracy:.1f}%")
        print(f"{'='*60}\n")


# (Optional) Example usage removed. Use the `if __name__ == "__main__"` block at the
# bottom of this file to run training or the IoT simulation. Instantiating
# `IoTFallDetector` at module import time can cause errors and unexpected
# execution; keep usage inside the main guard.

# class IoTFallDetector:
#     """
#     Simulated IoT device for real-time fall detection
#     """
#     def __init__(self, model_path='fall_detection_model.h5'):
#         print("Initializing IoT Fall Detector...")
        
#         # Load trained model
#         self.model = keras.models.load_model(model_path)
        
#         # Load scaler parameters
#         self.scaler_mean = np.load('scaler_mean.npy')
#         self.scaler_scale = np.load('scaler_scale.npy')
        
#         print("IoT Device Ready!")
    
#     def simulate_sensor_reading(self, is_fall=False):
#         """
#         Simulate accelerometer data (in real IoT, this comes from actual sensors)
#         """
#         if is_fall:
#             # Simulate fall: high acceleration spike
#             x = np.random.normal(8, 3, 100)  # High acceleration
#             y = np.random.normal(7, 3, 100)
#             z = np.random.normal(-9, 3, 100)
#         else:
#             # Simulate normal activity
#             x = np.random.normal(0, 1, 100)
#             y = np.random.normal(0, 1, 100)
#             z = np.random.normal(-1, 0.5, 100)
        
#         return np.column_stack([x, y, z])
    
#     def detect_fall(self, sensor_data):
#         """
#         Detect if sensor data indicates a fall
#         """
#         # Extract features
#         features = extract_features(sensor_data)
#         features = np.array(features).reshape(1, -1)
        
#         # Normalize
#         features = (features - self.scaler_mean) / self.scaler_scale
        
#         # Predict
#         prediction = self.model.predict(features, verbose=0)[0][0]
        
#         return prediction
    
#     def monitor(self, duration_seconds=30):
#         """
#         Simulate continuous monitoring
#         """
#         print(f"\n{'='*60}")
#         print("STARTING FALL DETECTION MONITORING")
#         print(f"{'='*60}\n")
        
#         start_time = time.time()
#         reading_count = 0
        
#         while time.time() - start_time < duration_seconds:
#             reading_count += 1
            
#             # Simulate sensor reading (90% normal, 10% fall for demo)
#             is_fall_simulation = np.random.random() < 0.1
#             sensor_data = self.simulate_sensor_reading(is_fall=is_fall_simulation)
            
#             # Detect fall
#             fall_probability = self.detect_fall(sensor_data)
            
#             # Alert if fall detected (threshold: 0.5)
#             current_time = datetime.now().strftime("%H:%M:%S")
            
#             if fall_probability > 0.5:
#                 print(f"⚠️  [{current_time}] FALL DETECTED! Probability: {fall_probability:.2%}")
#                 print(f"    📱 Sending alert to emergency contacts...")
#                 print(f"    📍 Location: Home")
#             else:
#                 print(f"✓  [{current_time}] Normal activity (Fall prob: {fall_probability:.2%})")
            
#             time.sleep(2)  # Check every 2 seconds
        
#         print(f"\n{'='*60}")
#         print(f"Monitoring complete. Total readings: {reading_count}")
#         print(f"{'='*60}\n")


# # ========================================
# MAIN EXECUTION
# ========================================

if __name__ == "__main__":
    # Path to your dataset
    DATASET_PATH = r"C:\Users\ryker\Desktop\ryker\Projects\Fall\SisFall_dataset"
    
    print("="*60)
    print("FALL DETECTION SYSTEM - ML + IoT SIMULATION")
    print("="*60)
    
    # Check if model exists
    if not os.path.exists('fall_detection_model.h5'):
        print("\nNo trained model found. Training new model...")
        model, scaler = train_model(DATASET_PATH)
    else:
        print("\nTrained model found. Skipping training...")
    
    # Start IoT monitoring simulation
    print("\n" + "="*60)
    print("STARTING IoT SIMULATION")
    print("="*60)
    
    detector = IoTFallDetector(test_data_path=DATASET_PATH)
    detector.monitor(duration_seconds=30)  # Monitor for 30 seconds
    
    print("\n✅ System demonstration complete!")
    print("\nTo monitor again, run: detector.monitor(duration_seconds=30)") 