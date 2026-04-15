import os
import numpy as np
import torch
import soundfile as sf
import librosa
from torch.utils.data import Dataset
import logging
from tqdm import tqdm
import random
import time

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GTZANDataset(Dataset):
    def __init__(self, root_dir, split='train', num_memory_frames=5, segment_duration=3, transform=None, 
                 sample_rate=22050, classes=None, seed=42, concat_chroma=False, augment=True):
        self.root_dir = root_dir
        self.split = split
        self.num_memory = num_memory_frames
        self.segment_duration = segment_duration
        self.transform = transform
        self.total_segments = num_memory_frames + 1
        self.segment_samples = int(sample_rate * segment_duration)
        self.sample_rate = sample_rate
        self.seed = seed
        self.concat_chroma = concat_chroma  # Flag to include chroma features
        self.augment = augment  # Flag to enable/disable augmentation
        
        # Default classes if not provided
        if classes is None:
            self.classes = ['blues', 'classical', 'country', 'disco', 'hiphop', 
                           'jazz', 'metal', 'pop', 'reggae', 'rock']
        else:
            self.classes = classes

        # Collect valid audio files and labels
        self.file_paths = []
        self.labels = []
        
        logger.info(f"Loading dataset from {root_dir}")
        for genre_idx, genre in enumerate(self.classes):
            genre_dir = os.path.join(root_dir, genre)
            
            if not os.path.exists(genre_dir):
                logger.warning(f"Genre directory not found: {genre_dir}")
                continue
                
            for file in os.listdir(genre_dir):
                if file.endswith('.wav'):
                    file_path = os.path.join(genre_dir, file)
                    try:
                        # Check if file is readable using soundfile
                        info = sf.info(file_path)
                        self.file_paths.append(file_path)
                        self.labels.append(genre_idx)
                    except Exception as e:
                        logger.warning(f"Skipping corrupted file {file_path}: {str(e)}")

        # Log dataset statistics
        logger.info(f"Loaded {len(self.file_paths)} valid audio files")
        for genre_idx, genre in enumerate(self.classes):
            count = sum(1 for label in self.labels if label == genre_idx)
            logger.info(f"  {genre}: {count} files")

        if len(self.file_paths) == 0:
            raise RuntimeError(f"No valid audio files found in {root_dir}")

        # Group files by their base name to prevent data leakage
        self.file_groups = self._group_files_by_source()
        self._split_dataset()
            
        logger.info(f"{split} set size: {len(self.indices)} examples")
        logger.info("Using combined mel spectrogram and chromagram features" if self.concat_chroma else "Using mel spectrogram features only")
        
        if self.augment and self.split == 'train':
            logger.info("Data augmentation enabled for training set")
        else:
            logger.info("Data augmentation disabled")

    def _group_files_by_source(self):
        """Group files by their base name to avoid data leakage."""
        file_groups = {}
        for idx, file_path in enumerate(self.file_paths):
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            if base_name not in file_groups:
                file_groups[base_name] = []
            file_groups[base_name].append(idx)
        return file_groups

    def _split_dataset(self):
        """Split dataset into train/val/test ensuring no group leakage."""
        group_keys = list(self.file_groups.keys())
        num_groups = len(group_keys)
        rng = np.random.RandomState(self.seed)
        rng.shuffle(group_keys)
        
        train_end = int(0.8 * num_groups)
        val_end = int(0.9 * num_groups)
        
        if self.split == 'train':
            selected_groups = group_keys[:train_end]
        elif self.split == 'val':
            selected_groups = group_keys[train_end:val_end]
        else:
            selected_groups = group_keys[val_end:]
        
        self.indices = []
        for group_key in selected_groups:
            self.indices.extend(self.file_groups[group_key])

    def __len__(self):
        return len(self.indices)

    def _apply_time_stretch(self, waveform, rate=None):
        """Apply time stretching augmentation."""
        if rate is None:
            # Random rate between 0.85 and 1.15
            rate = np.random.uniform(0.85, 1.15)
        return librosa.effects.time_stretch(waveform, rate=rate)
    
    def _apply_pitch_shift(self, waveform, n_steps=None):
        """Apply pitch shifting augmentation."""
        if n_steps is None:
            # Random pitch shift between -3 and 3 semitones
            n_steps = np.random.uniform(-3, 3)
        return librosa.effects.pitch_shift(waveform, sr=self.sample_rate, n_steps=n_steps)
    
    def _apply_noise(self, waveform, noise_level=None):
        """Add random noise to the waveform."""
        if noise_level is None:
            # Random noise level between 0.001 and 0.01
            noise_level = np.random.uniform(0.001, 0.01)
        noise = np.random.normal(0, noise_level, len(waveform))
        return waveform + noise
    
    def _apply_time_masking(self, spec, max_time_mask=20):
        """Apply time masking to spectrogram."""
        time_len = spec.shape[2]
        mask_length = random.randint(1, max_time_mask)
        start = random.randint(0, time_len - mask_length)
        spec[:, :, start:start+mask_length] = 0
        return spec
    
    def _apply_freq_masking(self, spec, max_freq_mask=12):
        """Apply frequency masking to spectrogram."""
        freq_len = spec.shape[1]
        mask_length = random.randint(1, max_freq_mask)
        start = random.randint(0, freq_len - mask_length)
        spec[:, start:start+mask_length, :] = 0
        return spec
    
    def _apply_random_gain(self, waveform, min_gain_db=-6, max_gain_db=6):
        """Apply random gain to waveform."""
        gain_db = np.random.uniform(min_gain_db, max_gain_db)
        gain_factor = 10.0 ** (gain_db / 20.0)
        return waveform * gain_factor
    
    def _apply_random_crop_pad(self, waveform, required_length):
        """Randomly crop or pad waveform to required length."""
        if len(waveform) > required_length:
            # Random crop
            start = np.random.randint(0, len(waveform) - required_length + 1)
            return waveform[start:start+required_length]
        else:
            # Pad with silence
            return np.pad(waveform, (0, required_length - len(waveform)), mode='constant')

    def __getitem__(self, idx):
        file_idx = self.indices[idx]
        audio_path = self.file_paths[file_idx]
        label = self.labels[file_idx]

        try:
            # Load audio with librosa (mono, resampled to self.sample_rate)
            waveform, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True, dtype=np.float32)  # Force float32
            total_samples = len(waveform)
            required_samples = self.total_segments * self.segment_samples
            
            # Apply augmentations if enabled (only during training)
            if self.augment and self.split == 'train':
                # Create an instance-specific RNG for augmentation
                aug_rng = np.random.RandomState(self.seed + file_idx + int(time.time()) % 10000)
                
                # Decide which augmentations to apply
                if aug_rng.random() < 0.5:
                    waveform = self._apply_time_stretch(waveform).astype(np.float32)  # Force float32
                
                if aug_rng.random() < 0.5:
                    waveform = self._apply_pitch_shift(waveform).astype(np.float32)  # Force float32
                
                if aug_rng.random() < 0.3:
                    waveform = self._apply_noise(waveform).astype(np.float32)  # Force float32
                    
                if aug_rng.random() < 0.5:
                    waveform = self._apply_random_gain(waveform).astype(np.float32)  # Force float32
                
                # Random crop or pad
                if aug_rng.random() < 0.7 and total_samples > required_samples * 1.2:
                    waveform = self._apply_random_crop_pad(waveform, required_samples).astype(np.float32)  # Force float32
            
            # Pad or trim the waveform
            if len(waveform) < required_samples:
                waveform = np.pad(waveform, (0, required_samples - len(waveform)), mode='constant')
            else:
                segment_rng = np.random.RandomState(self.seed + file_idx)
                max_start = len(waveform) - required_samples
                start = segment_rng.randint(0, max_start + 1)
                waveform = waveform[start: start + required_samples]

            # Split into segments
            segments = [waveform[i*self.segment_samples : (i+1)*self.segment_samples] 
                        for i in range(self.total_segments)]

            memory_segments = []
            query_segments = []
            
            for i, segment in enumerate(segments):
                # Compute Mel spectrogram
                mel_spec = librosa.feature.melspectrogram(y=segment, sr=self.sample_rate,
                                                          n_fft=2048, hop_length=512,
                                                          n_mels=128, power=2.0)
                # Ensure float32 for torch tensors
                mel_spec = torch.from_numpy(mel_spec.astype(np.float32)).unsqueeze(0)  # Add channel dim
                mel_spec = torch.log(mel_spec + 1e-6)
                mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-6)
                
                # Apply spectrogram augmentations for training
                if self.augment and self.split == 'train' and random.random() < 0.5:
                    if random.random() < 0.5:
                        mel_spec = self._apply_time_masking(mel_spec)
                    if random.random() < 0.5:
                        mel_spec = self._apply_freq_masking(mel_spec)
                
                if self.concat_chroma:
                    # Compute Chromagram
                    chroma = librosa.feature.chroma_stft(y=segment, sr=self.sample_rate,
                                                         n_fft=2048, hop_length=512)
                    # Ensure float32 for torch tensors
                    chroma = torch.from_numpy(chroma.astype(np.float32)).unsqueeze(0)
                    chroma = torch.log(chroma + 1e-6)
                    chroma = (chroma - chroma.mean()) / (chroma.std() + 1e-6)
                    
                    # Concatenate with Mel spectrogram
                    combined = torch.cat([mel_spec, chroma], dim=1)
                    feature = combined
                else:
                    feature = mel_spec
                
                if i < self.total_segments - 1:
                    memory_segments.append(feature)
                else:
                    query_segments.append(feature)

            memory = torch.stack(memory_segments)
            query = query_segments[0]

            if self.transform:
                memory = self.transform(memory)
                query = self.transform(query)

            return memory, query, label
            
        except Exception as e:
            logger.error(f"Error processing {audio_path}: {str(e)}")
            raise RuntimeError(f"Failed to process {audio_path}: {str(e)}")

def collate_fn(batch):
    """Collate function to handle batches with potential None values."""
    batch = [item for item in batch if item is not None]
    if not batch:
        raise RuntimeError("Entire batch had invalid samples")
    memories, queries, labels = zip(*batch)
    return torch.stack(memories), torch.stack(queries), torch.tensor(labels)



