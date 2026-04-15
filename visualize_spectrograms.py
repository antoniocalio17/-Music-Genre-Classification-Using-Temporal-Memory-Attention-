import os
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Set paths
DATA_DIR = os.path.join('Data', 'genres_original')
VISUALIZATIONS_DIR = 'visualizations'

# Create visualizations directory if it doesn't exist
os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)

# Define the genres
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop', 
          'jazz', 'metal', 'pop', 'reggae', 'rock']

def compute_average_spectrogram(genre):
    """
    Compute the average spectrogram for a genre
    
    Args:
        genre: Genre name
        
    Returns:
        Average spectrogram as a numpy array
    """
    genre_dir = os.path.join(DATA_DIR, genre)
    
    if not os.path.exists(genre_dir):
        print(f"Directory not found: {genre_dir}")
        return None
    
    # Get all wav files in the genre directory
    files = [f for f in os.listdir(genre_dir) if f.endswith('.wav')]
    
    # List to store spectrograms
    spectrograms = []
    
    # Process each file
    for file_name in tqdm(files, desc=f"Processing {genre}"):
        try:
            file_path = os.path.join(genre_dir, file_name)
            
            # Load the audio file
            y, sr = librosa.load(file_path, sr=22050, res_type='kaiser_fast')
            
            # Compute spectrogram (we'll use mel spectrogram for better visualization)
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=2048, hop_length=512, n_mels=128)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            
            # Normalize spectrogram
            normalized_spec = (mel_spec_db - np.min(mel_spec_db)) / (np.max(mel_spec_db) - np.min(mel_spec_db))
            
            # Append to list
            spectrograms.append(normalized_spec)
            
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
            continue
    
    if not spectrograms:
        return None
    
    # Stack all spectrograms
    stacked_specs = np.stack(spectrograms)
    
    # Compute average
    avg_spectrogram = np.mean(stacked_specs, axis=0)
    
    return avg_spectrogram

def visualize_spectrogram(spectrogram, genre):
    """
    Visualize a spectrogram
    
    Args:
        spectrogram: Spectrogram as a numpy array
        genre: Genre name for the title
    """
    plt.figure(figsize=(12, 8))
    plt.imshow(spectrogram, aspect='auto', origin='lower', cmap='viridis')
    plt.colorbar(format='%+2.0f dB')
    plt.title(f'Average Mel Spectrogram for {genre.capitalize()}', fontsize=16)
    plt.xlabel('Time')
    plt.ylabel('Mel Frequency')
    
    # Save figure
    output_path = os.path.join(VISUALIZATIONS_DIR, f'{genre}_average_spectrogram.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved visualization to {output_path}")

def main():
    print("Starting average spectrogram calculation and visualization...")
    
    # Process each genre
    for genre in GENRES:
        print(f"\nProcessing {genre}...")
        
        # Compute average spectrogram
        avg_spec = compute_average_spectrogram(genre)
        
        if avg_spec is not None:
            # Visualize and save
            visualize_spectrogram(avg_spec, genre)
        else:
            print(f"Could not compute average spectrogram for {genre}")
    
    print("\nAll visualizations complete!")

if __name__ == "__main__":
    main() 