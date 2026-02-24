"""
Data preprocessing for LoRa RFFI
CIS + PIR residual calculation
"""

import numpy as np
import h5py
from scipy import signal
from typing import Tuple, List, Optional, Dict
from scipy.signal import correlate, correlation_lags


class LoRaPreprocessor:
    """LoRa signal preprocessing - CIS and PIR residual"""
    
    def __init__(self, SF=7, BW=125e3, Fs=1e6, 
                 win_len=256, overlap=128, crop_ratio=0.3):
        self.SF = SF
        self.BW = BW
        self.Fs = Fs
        self.win_len = win_len
        self.overlap = overlap
        self.nfft = win_len
        self.crop_ratio = crop_ratio
        
    # ----------------------------------------------------------------------
    # Data loading
    # ----------------------------------------------------------------------
    def _convert_to_complex(self, data):
        """Convert concatenated I/Q to complex"""
        return data[:, :data.shape[1]//2] + 1j * data[:, data.shape[1]//2:]
    
    def load_h5(self, file_path: str, device_range: List[int], 
                num_packets: Optional[int] = None, seed: Optional[int] = None):
        """
        Load LoRa IQ samples from HDF5
        - If num_packets=None: load all available
        - If num_packets>0: random sample with seed
        """
        if seed is not None:
            np.random.seed(seed)
            
        f = h5py.File(file_path, 'r')
        data = f['data'][:]
        label = f['label'][:].astype(int).flatten() - 1
        
        # Dataset info
        print(f"Dataset: devices {label[0]+1}-{label[-1]+1}, "
              f"{len(label)//(label[-1]-label[0]+1)} packets/device")
        
        # Convert device range to list
        if len(device_range) == 2:
            devices = list(range(device_range[0], device_range[1] + 1))
        else:
            devices = device_range
            
        # Select samples
        sample_indices = []
        for dev in devices:
            dev_idx = dev - 1 if dev > 0 else dev
            dev_indices = np.where(label == dev_idx)[0]
            
            if num_packets is not None and len(dev_indices) > num_packets:
                selected = np.random.choice(dev_indices, num_packets, replace=False)
            else:
                selected = dev_indices
            sample_indices.extend(selected)
            
        data = data[sample_indices]
        data = self._convert_to_complex(data)
        labels = label[sample_indices]
        f.close()
        
        return data, labels
    
    # ----------------------------------------------------------------------
    # CIS implementation
    # ----------------------------------------------------------------------
    def _normalize_rms(self, signal):
        """RMS normalization"""
        rms = np.sqrt(np.mean(np.abs(signal) ** 2))
        return signal / (rms + 1e-12)
    
    def _crop_spectrogram(self, x):
        """Crop 30% top/bottom"""
        n = x.shape[0]
        return x[int(n * 0.3):int(n * 0.7)]
    
    def _stft_cis(self, sig):
        """STFT + CIS computation"""
        # STFT with rectangular window
        _, _, spec = signal.stft(
            sig,
            window='boxcar',
            nperseg=self.win_len,
            noverlap=self.overlap,
            nfft=self.nfft,
            return_onesided=False,
            padded=False,
            boundary=None
        )
        # FFT shift
        spec = np.fft.fftshift(spec, axes=0)
        # CIS = column division
        cis = spec[:, 1:] / (spec[:, :-1] + 1e-12)
        # log10 magnitude squared
        return np.log10(np.abs(cis) ** 2 + 1e-12)
    
    def compute_cis(self, signal: np.ndarray) -> np.ndarray:
        """Compute Channel Independent Spectrogram (CIS)"""
        signal = self._normalize_rms(signal)
        cis = self._stft_cis(signal)
        return self._crop_spectrogram(cis)
    
    # ----------------------------------------------------------------------
    # PIR implementation (Physics-Informed Residual)
    # ----------------------------------------------------------------------
    def generate_ideal_preamble(self, length: int = 8192) -> np.ndarray:
        """Generate ideal LoRa preamble (8 up-chirps)"""
        chirp_len = length // 8
        t = np.arange(chirp_len) / self.Fs
        T = chirp_len / self.Fs
        
        preamble = np.zeros(length, dtype=complex)
        for i in range(8):
            f_inst = -self.BW/2 + (self.BW/T) * t
            phase = 2 * np.pi * np.cumsum(f_inst) / self.Fs
            chirp = np.exp(1j * phase)
            preamble[i * chirp_len:(i + 1) * chirp_len] = chirp
            
        return self._normalize_rms(preamble)
    
    def align_signals(self, signal, reference):
        """Align signal with reference via cross-correlation"""
        corr = correlate(signal, reference, mode='full')
        lags = correlation_lags(len(signal), len(reference), mode='full')
        lag = lags[np.argmax(np.abs(corr))]
        
        if lag >= 0:
            sig_aligned = signal[lag:]
            ref_aligned = reference
        else:
            sig_aligned = signal
            ref_aligned = reference[-lag:]
            
        min_len = min(len(sig_aligned), len(ref_aligned))
        return sig_aligned[:min_len], ref_aligned[:min_len]
    
    def compute_pir_residual(self, signal: np.ndarray) -> np.ndarray:
        """
        Compute PIR residual: CIS(real) - CIS(ideal_aligned)
        """
        # 1. Generate ideal preamble
        ideal = self.generate_ideal_preamble(len(signal))
        
        # 2. Align real signal with ideal preamble
        sig_aligned, ideal_aligned = self.align_signals(signal, ideal)
        
        # 3. Compute CIS of both
        cis_real = self.compute_cis(sig_aligned)
        cis_ideal = self.compute_cis(ideal_aligned)
        
        # 4. Ensure same dimensions
        h = min(cis_real.shape[0], cis_ideal.shape[0])
        w = min(cis_real.shape[1], cis_ideal.shape[1])
        
        # 5. Residual = real - ideal
        residual = cis_real[:h, :w] - cis_ideal[:h, :w]
        
        return residual
    
    # ----------------------------------------------------------------------
    # Dataset preparation
    # ----------------------------------------------------------------------
    def prepare_features(self, signals: np.ndarray, method: str = 'cis') -> np.ndarray:
        """
        Prepare features from IQ signals
        
        Args:
            signals: Complex IQ samples (n_samples, n_iq)
            method: 'cis' | 'pir' | 'pir_cis' (concatenate CIS + PIR)
        
        Returns:
            Features: (n_samples, H, W, C)
        """
        import tensorflow as tf  # Lazy import to avoid overhead if not used
        
        features = []
        target_shape = (102, 62) # Standard shape for this dataset
        
        for i, sig in enumerate(signals):
            if method == 'cis':
                feat = self.compute_cis(sig)
                feat = np.expand_dims(feat, axis=-1)
                
            elif method == 'pir':
                feat = self.compute_pir_residual(sig)
                feat = np.expand_dims(feat, axis=-1)
                
            elif method == 'pir_cis':
                # Concatenate CIS and PIR along channel dimension
                cis = self.compute_cis(sig)
                pir = self.compute_pir_residual(sig)
                
                # Match dimensions - crop to min
                h = min(cis.shape[0], pir.shape[0])
                w = min(cis.shape[1], pir.shape[1])
                cis = cis[:h, :w]
                pir = pir[:h, :w]
                
                # Stack as 2-channel input
                feat = np.stack([cis, pir], axis=-1)
                
            else:
                raise ValueError(f"Unknown method: {method}")
            
            # RESIZE TO FIXED SHAPE
            # Convert to tensor and resize
            # tf.image.resize expects [batch, h, w, c] or [h, w, c]
            feat_resized = tf.image.resize(feat, target_shape)
            features.append(feat_resized.numpy())
            
            if (i + 1) % 100 == 0:
                print(f"Processed {i + 1}/{len(signals)}")
                
        return np.array(features)
    
    def prepare_dataset(self, file_path: str, device_range: List[int],
                       num_packets: int, method: str, seed: int = 42):
        """Complete dataset preparation pipeline"""
        signals, labels = self.load_h5(file_path, device_range, num_packets, seed)
        features = self.prepare_features(signals, method)
        return features, labels