# transcribe.py
import pyaudio
import threading
import numpy as np
import queue
from faster_whisper import WhisperModel
import torch
import librosa

# === AUDIO CONSTANTS ===
CHUNK = 1024
FORMAT = pyaudio.paInt16
TARGET_RATE = 16000
RECORD_SECONDS = 3

class LiveTranscriber:
    def __init__(self, language_code=None):
        print("Initializing Faster-Whisper Transcriber...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Whisper device set to: {device}")
        
        try:
            self.model = WhisperModel("small", device=device, compute_type="int8")
            print("Faster-Whisper model loaded!")
        except Exception as e:
            print(f"Error loading Faster-Whisper: {e}")
            self.model = None

        self.language_code = language_code
        self.p = pyaudio.PyAudio()
        self.stream = None
        self.is_running = False
        self.text_queue = queue.Queue()
        self.thread = None

        # List available microphones
        print("\nAvailable microphones:")
        try:
            default_idx = self.p.get_default_input_device_info()['index']
        except:
            default_idx = -1

        for i in range(self.p.get_device_count()):
            try:
                dev = self.p.get_device_info_by_index(i)
                if dev.get('maxInputChannels', 0) > 0:
                    rate = int(dev['defaultSampleRate'])
                    name = dev['name']
                    default = "(DEFAULT)" if i == default_idx else ""
                    print(f"  [{i}] {name} | {dev['maxInputChannels']} ch, {rate} Hz {default}")
            except:
                continue
        print("")

    def start(self):
        if self.is_running or not self.model:
            return

        self.is_running = True

        # === SELECT REAL 48kHz MIC ===
        real_mic_index = None
        real_mic_info = None
        print("Scanning for real 48kHz microphone...")
        for i in range(self.p.get_device_count()):
            try:
                dev = self.p.get_device_info_by_index(i)
                if (dev.get('maxInputChannels', 0) > 0 and 
                    int(dev['defaultSampleRate']) == 48000 and
                    "High Definition" in dev['name']):
                    real_mic_index = i
                    real_mic_info = dev
                    break
            except:
                continue

        if real_mic_index is None:
            print("No 48kHz mic found. Using default...")
            try:
                real_mic_info = self.p.get_default_input_device_info()
                real_mic_index = real_mic_info['index']
            except:
                print("No input devices available.")
                self.is_running = False
                return

        self.mic_index = real_mic_index
        self.mic_rate = int(real_mic_info['defaultSampleRate'])
        self.mic_channels = real_mic_info['maxInputChannels']
        self.mic_name = real_mic_info['name']

        print(f"Using mic: [{self.mic_index}] {self.mic_name}")
        print(f"  → {self.mic_channels} ch, {self.mic_rate} Hz")

        try:
            self.stream = self.p.open(
                format=FORMAT,
                channels=self.mic_channels,
                rate=self.mic_rate,
                input=True,
                input_device_index=self.mic_index,
                frames_per_buffer=CHUNK
            )
            print(f"Microphone stream opened: {self.mic_channels}ch, {self.mic_rate}Hz")
        except Exception as e:
            print(f"MIC OPEN FAILED: {e}")
            self.is_running = False
            return

        self.thread = threading.Thread(target=self._record_loop, daemon=True)
        self.thread.start()

    def _record_loop(self):
        transcribe_options = {
            "language": self.language_code,
            "beam_size": 5,
            "vad_filter": True
        }

        chunks_per_cycle = max(1, int(self.mic_rate / CHUNK * RECORD_SECONDS))

        while self.is_running:
            frames = []
            for _ in range(chunks_per_cycle):
                if not self.is_running:
                    break
                try:
                    data = self.stream.read(CHUNK, exception_on_overflow=False)
                    frames.append(data)
                except:
                    continue

            if not frames:
                continue

            audio_bytes = b"".join(frames)
            if len(audio_bytes) < 1000:
                continue

            # === CONVERT TO FLOAT32 ===
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

            # === STEREO → MONO ===
            if self.mic_channels > 1:
                audio_np = audio_np.reshape(-1, self.mic_channels).mean(axis=1)

            # === RESAMPLE TO 16kHz ===
            if self.mic_rate != TARGET_RATE:
                try:
                    audio_np = librosa.resample(audio_np, orig_sr=self.mic_rate, target_sr=TARGET_RATE)
                except Exception as e:
                    print(f"Resample failed (using original audio): {e}")

            # === VOLUME CHECK ===
            volume = np.abs(audio_np).mean()
            if volume < 0.01:
                continue
            print(f"Audio captured! Volume: {volume:.4f}")

            # === TRANSCRIBE ===
            try:
                segments, _ = self.model.transcribe(audio_np, **transcribe_options)
                text = " ".join(seg.text for seg in segments).strip()
                if text and len(text) > 3:
                    print(f"[Heard]: {text}")
                    self.text_queue.put(text)
            except Exception as e:
                print(f"Whisper error: {e}")

    def get_text(self):
        texts = []
        while not self.text_queue.empty():
            texts.append(self.text_queue.get())
        return texts

    def stop(self):
        self.is_running = False
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass
        print("Transcriber stopped.")