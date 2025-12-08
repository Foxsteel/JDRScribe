from faster_whisper import WhisperModel
from src.project_config import ProjectPaths, load_settings
from typing import Dict, List
from pathlib import Path
import logging, os

class TranscriptionEngine:
    def __init__(self):
        self.config = load_settings().transcription
        self.paths = ProjectPaths()

        self.model = WhisperModel(
            self.config.model_size, 
            device=self.config.device, 
            device_index=self.config.device_index,
            compute_type=self.config.compute_type
        )

    def transcribe(self, audio_files: List):
        transcript = dict()
        
        for audio_file in audio_files:
            audio_file = Path(audio_file)
            print(f"Transcription of {audio_file.name}.")

            segments_all = list()
            segments, info = self.model.transcribe(
                audio_file,
                beam_size=self.config.beam_size,
                language=self.config.language,
                task="transcribe"
            )
            
            for segment in segments:
                segments_all.append({
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip()
                })
            
            transcript[audio_file.name] = self.clean_segments(segments_all)
            
            print(f"Transcription finished : {len(transcript[audio_file.name])} segments.")
        
        print(f"Transcription successful")

        return transcript
    
    def clean_segments(self, segments: List):
        cleaned = list()

        for segment in segments:
            text = segment.get("text", "").strip().lower()
            duration = segment.get("end", 0) - segment.get("start", 0)

            if duration < self.config.min_duration:
                continue

            if len(text) < self.config.min_text_length:
                continue

            cleaned.append(segment)
    
        return cleaned

def format_transcription(aligned_transcript: Dict):
    lines = []

    for audio_file, segments in aligned_transcript.items():
        for segment in segments:
            start_tc = format_timecode(segment["start"])
            # speaker = segment["speaker"]
            text = segment["text"].strip()
            lines.append(f"[{start_tc}] : {text}")

    return "\n".join(lines)

def format_timecode(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

def export_to_file(text: str, filename: str):
    paths=ProjectPaths()
    os.makedirs(paths.output_dir, exist_ok=True)

    with open(paths.output_dir / filename, "w", encoding="utf-8") as f:
        f.write(text)