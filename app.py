from mido import MidiFile, MidiTrack, Message
from audioread import exceptions
from pydub import AudioSegment
import argparse
import librosa
import numpy as np
import os


parser = argparse.ArgumentParser(description='Convert an audio file to a ' \
                                 'MIDI file.')
parser.add_argument('-i', '--input', required=True, help='The input audio ' \
                    'file.')
parser.add_argument('-o', '--output', help='The output MIDI file. If not ' \
                    'specified, will use input filename with .mid extension.')
parser.add_argument('-v', '--version', action='version', version='Audio to MIDI Converter 1.0')
parser.add_argument('--verbose', action='store_true', help='Enable verbose output for debugging.')
args = parser.parse_args()


def hz_to_midi(frequency):
    """Convert frequency in Hz to MIDI note number."""
    if frequency <= 0:
        return None
    return int(round(69 + 12 * np.log2(frequency / 440.0)))


def midi_to_note_name(midi_num):
    """Convert MIDI note number to note name with octave."""
    note_names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    octave = (midi_num // 12) - 1
    note = note_names[midi_num % 12]
    return f"{note}{octave}"


def audio_to_midi(input_file, output_file=None):
    """Convert audio file to MIDI using pitch detection."""
    print(f"Loading audio file: {input_file}")
    
    # Load audio file
    try:
        y, sr = librosa.load(input_file)
    except exceptions.NoBackendError as e:
        print(f"Error loading audio file: {e}")
        if input_file.lower().endswith('.m4a'):
            try:
                print("Converting M4A to MP3 for processing...")
                audio = AudioSegment.from_file(input_file, format="m4a")
                mp3_path = audio.export(output_file, format="mp3")
                y, sr = librosa.load(mp3_path.name)
                os.remove(mp3_path.name)
            except Exception as conv_e:
                print(f"Failed to convert M4A to MP3: {conv_e}")
                raise exceptions.NoBackendError("Unsupported audio format or file not found.") from conv_e
        raise exceptions.NoBackendError("Unsupported audio format or file not found.") from e
    
    # Perform pitch detection using piptrack
    hop_length = 512
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr, hop_length=hop_length)
    
    # Extract pitch sequence with onset detection
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop_length)
    
    # Get pitch at each time frame
    sequence = []
    frame_times = librosa.frames_to_time(np.arange(pitches.shape[1]), sr=sr, hop_length=hop_length)
    
    for i in range(pitches.shape[1]):
        # Get the pitch with highest magnitude at this frame
        index = magnitudes[:, i].argmax()
        pitch = pitches[index, i]
        
        if pitch > 0 and magnitudes[index, i] > 0.1:  # Threshold for valid pitch
            midi_note = hz_to_midi(pitch)
            if midi_note and 21 <= midi_note <= 108:  # Valid piano range
                velocity = int(min(127, magnitudes[index, i] * 500))
                sequence.append((midi_note, frame_times[i], velocity))
    
    if not sequence:
        print("No valid pitches detected in audio file.")
        return None
    
    print(f"Detected {len(sequence)} pitch events")
    
    # Create MIDI file
    ticks_per_beat = 480
    mid = MidiFile(ticks_per_beat=ticks_per_beat)
    track = MidiTrack()
    mid.tracks.append(track)
    track.append(Message('program_change', program=0, time=0))
    
    # Group consecutive same notes and calculate durations
    notes = []
    if sequence:
        current_note = sequence[0][0]
        start_time = sequence[0][1]
        current_velocity = sequence[0][2]
        
        for i in range(1, len(sequence)):
            note, time, velocity = sequence[i]
            if note != current_note or (time - start_time) > 0.5:  # New note or gap
                duration = time - start_time if i > 0 else 0.1
                notes.append((current_note, start_time, duration, current_velocity))
                current_note = note
                start_time = time
                current_velocity = velocity
        
        # Add last note
        duration = frame_times[-1] - start_time if len(frame_times) > 0 else 0.1
        notes.append((current_note, start_time, duration, current_velocity))
    
    # Convert notes to MIDI messages with proper timing
    current_time = 0
    for midi_note, start_time, duration, velocity in notes:
        # Calculate time delta in ticks
        time_delta = int((start_time - current_time) * ticks_per_beat * 2)  # Assuming 120 BPM
        duration_ticks = int(duration * ticks_per_beat * 2)
        
        track.append(Message('note_on', note=midi_note, velocity=velocity, time=time_delta))
        track.append(Message('note_off', note=midi_note, velocity=0, time=duration_ticks))
        
        current_time = start_time + duration
    
    # Determine output filename
    if output_file is None:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = f"{base_name}.mid"
    
    # Save to current directory
    output_path = os.path.join(os.getcwd(), os.path.basename(output_file))
    mid.save(output_path)
    
    print(f"MIDI file saved: {output_path}")
    return output_path


if __name__ == '__main__':
    audio_to_midi(args.input, args.output)
