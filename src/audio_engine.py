import os, math, logging
from pydub import AudioSegment
from pathlib import Path
from typing import List
import soundfile as sf

from src.project_config import ProjectPaths, load_settings

class AudioEngine:
    def __init__(self):
        self.config = load_settings().audio
        self.paths = ProjectPaths()

    def convert_to_wav_mono(self, input_file):
        print(f"Starting conversion of {input_file} to .wav ...")

        filename = os.path.splitext(input_file)[0]
        input_path = Path(self.paths.data_dir / "raw" / input_file)
        os.makedirs(os.path.dirname(input_path), exist_ok=True)
        output_path = Path(self.paths.data_dir / "temp/audio" / filename).with_suffix(".wav")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        audio = AudioSegment.from_file(input_path)
        audio = audio.set_channels(1)  # set mono channel
        audio = audio.set_frame_rate(self.config.sample_rate)
        audio.export(output_path, format="wav")

        return output_path

    def split_audio(self, wav_path):
        print(f"Splitting {wav_path} ...")

        output_path = Path(self.paths.data_dir / "temp/audio/splitted")
        os.makedirs(output_path, exist_ok=True)
        
        info = sf.info(wav_path)
        duration = info.frames / info.samplerate
        chunks = list()
        n_chunks = math.ceil(duration / self.config.chunk_seconds)

        for i in range(n_chunks):
            start = i * self.config.chunk_seconds * 1000
            end = min((i+1) * self.config.chunk_seconds * 1000, duration * 1000)
            audio = AudioSegment.from_wav(wav_path)[start:end]
            out_file = os.path.join(output_path, f"chunk_{i:03d}.wav")

            audio.export(out_file, format="wav")
            chunks.append(out_file)

        return chunks