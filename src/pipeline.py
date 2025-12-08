import os, logging, shutil, torch
from pathlib import Path

from src.audio_engine import AudioEngine
from src.transcription_engine import TranscriptionEngine, export_to_file, format_transcription
# from src.diarization_engine import DiarizationEngine
# from src.aligner import align_segments
from src.filter_engine import FilterEngine
from src.summarization_engine import SummarizationEngine
from src.project_config import ProjectPaths

class RPGScriber:
    def __init__(self):
        self.paths = ProjectPaths()
        self.audio_engine = AudioEngine()
        self.transcripter = TranscriptionEngine()
        #self.diarizer = DiarizationEngine()
        self.filter_engine = FilterEngine()
        self.summarizer = SummarizationEngine()
        
        print(torch.cuda.is_available())
        print(torch.backends.cudnn.is_available())
        print(torch.cuda.get_device_name(0))

    def clean_temp_folder(self):
            temp_dir = Path(self.paths.data_dir / "temp")
            shutil.rmtree(temp_dir)
            print(f"Temporary folder removed: {temp_dir}")

    def run(self, audio_input: str, output_name: str):
        self.clean_temp_folder()
        
        print(f"Starting RPG Scriber pipeline for {audio_input}")
        os.makedirs(self.paths.root_dir / "output", exist_ok=True)
        transcript_path = f"transcript_{output_name}.txt"
        summary_path = f"summary_{output_name}.md"

        print("Audio Processing...")
        formatted_audio = self.audio_engine.convert_to_wav_mono(audio_input)
        splitted_audio = self.audio_engine.split_audio(formatted_audio)

        print("Starting transcription...")
        transcript = self.transcripter.transcribe(splitted_audio)
        formatted_transcript = format_transcription(transcript)
        export_to_file(formatted_transcript, "full_"+transcript_path)

        # print("Starting diarization...")
        # diarized = self.diarizer.diarize(splitted_audio)

        # print("Starting transcription and diarization segments alignment...")
        # aligned_segments = align_segments(transcript, diarized)

        print("Applying filters to segments...")
        filtered_segments = self.filter_engine.filter_segments(transcript)
        formatted_transcript = format_transcription(filtered_segments)
        export_to_file(formatted_transcript, transcript_path)

        print("Starting summarization ...")
        final_summary = self.summarizer.summarize(formatted_transcript)
        export_to_file(final_summary, summary_path)

        print(f"Summarization successful! Files exported to :\n- {summary_path}\n- {transcript_path}")

        return final_summary


if __name__ == "__main__":
    pipeline = RPGScriber()
    summary = pipeline.run("test.wav", "test")