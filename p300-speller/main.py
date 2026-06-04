import glob
import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt, decimate
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

def butter_bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, data, axis=0)

def preprocess_eeg(y, fs):
    filtered_data = butter_bandpass_filter(y, 0.5, 30.0, fs, order=4)
    decimated_data = decimate(filtered_data, q=12, axis=0)
    return decimated_data

def extract_epochs(eeg_data, trig, downsample_factor=12):
    fs_ds = 250.0 / downsample_factor
    samples_pre = int(0.1 * fs_ds)
    samples_post = int(0.7 * fs_ds)
    total_samples_per_window = samples_pre + samples_post
    
    raw_flash_indices = np.where((trig == 1) | (trig == -1))
    
    epochs = []
    labels = []
    
    for raw_idx in raw_flash_indices[0]:
        ds_idx = int(round(float(raw_idx) / downsample_factor))
        
        if ds_idx - samples_pre >= 0 and ds_idx + samples_post < len(eeg_data):
            window = eeg_data[ds_idx - samples_pre : ds_idx + samples_post, :]
            if window.shape == (total_samples_per_window, eeg_data.shape[1]):
                epochs.append(window)
                labels.append(1 if trig[raw_idx] == 1 else -1)
                
    return np.array(epochs), np.array(labels)

mat_files = sorted(glob.glob('S*.mat'))

for file_path in mat_files:
    subject_id = "".join(filter(str.isdigit, file_path))
    print(f"\n========================================")
    print(f"⚡ Processing Subject {subject_id} ({file_path})...")
    print(f"========================================")
    
    mat_contents = sio.loadmat(file_path)
    fs = float(mat_contents['fs'].item())
    y = mat_contents['y']
    trig = mat_contents['trig'].flatten()
    
    print(f"Raw EEG shape: {y.shape} | Original sampling rate: {fs} Hz")
    
    print("Filtering and downsampling signals...")
    clean_eeg = preprocess_eeg(y, fs)
    
    print("Windowing data into epochs...")
    epochs, labels = extract_epochs(clean_eeg, trig, downsample_factor=12)
    print(f"Extracted {epochs.shape} trials.")
    
    num_trials, samples_win, channels = epochs.shape
    X_vectorized = epochs.reshape(num_trials, samples_win * channels)
    y_labels = labels
    
    print(f"Feature Vector array ready for Classification: {X_vectorized.shape}")
    
    target_idx = np.where(y_labels == 1)
    nontarget_idx = np.where(y_labels == -1)
    
    avg_target = np.mean(epochs[target_idx], axis=0)
    avg_nontarget = np.mean(epochs[nontarget_idx], axis=0)
    
    time_axis = np.linspace(-100, 700, samples_win)
    
    plt.figure(figsize=(9, 5))
    plt.plot(time_axis, avg_target[:, 1], color='crimson', lw=2)
    plt.plot(time_axis, avg_nontarget[:, 1], color='dimgray', linestyle='--')
    plt.axvline(0, color='black', alpha=0.5, linestyle=':')
    plt.axvline(300, color='purple', alpha=0.3, linestyle='--')
    plt.title(f'Subject {subject_id}: Event-Related Potential (ERP) Comparison at Cz')
    plt.xlabel('Time (ms)')
    plt.ylabel('Amplitude (normalized)')
    plt.grid(True, alpha=0.3)
    
    output_plot_name = f'subject{subject_id}_erp_output.png'
    plt.savefig(output_plot_name, dpi=300)
    plt.close()
    print(f"Saved ERP analysis plot as '{output_plot_name}'.")
    
    print("Evaluating Classifier performance using 5-Fold Cross Validation...")
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    clf = LDA()
    
    for train_idx, test_idx in kf.split(X_vectorized):
        X_train, X_test = X_vectorized[train_idx], X_vectorized[test_idx]
        y_train, y_test = y_labels[train_idx], y_labels[test_idx]
        
        mean = np.mean(X_train, axis=0)
        std = np.std(X_train, axis=0) + 1e-6
        X_train_white = (X_train - mean) / std
        X_test_white = (X_test - mean) / std
        
        clf.fit(X_train_white, y_train)
        scores.append(clf.score(X_test_white, y_test))
        
    print(f"Subject {subject_id} Mean Classification Accuracy: {np.mean(scores) * 100:.2f}%")