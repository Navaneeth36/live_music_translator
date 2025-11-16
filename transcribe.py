import pyaudio
import threading
import numpy as np
import whisper
import queue

# Audio configuration constants
CHUNK = 1024        # Number of audio frames per buffer
FORMAT = pyaudio.paInt16 # 16-bit integer format
CHANNELS = 1        # Mono audio
RATE = 16000        # Standard sample rate for Whisper
RECORD_SECONDS = 3  # Duration of each audio chunk to process


class LiveTranscriber:
    def __init__(self):
        print("Loading Whisper model...")
        # Load the smallest, fastest model for live transcription
        self.model = whisper.load_model("tiny", download_root="models")
        print("Whisper loaded.")

        self.p = pyaudio.PyAudio()
        self.stream = None
        self.is_running = False
        # Thread-safe queue to pass transcribed text back to the main Streamlit thread
        self.text_queue = queue.Queue()

    def start(self):
        if self.is_running:
            return

        self.is_running = True

        try:
            # Open the microphone stream
            self.stream = self.p.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK
            )
            print("Microphone opened.")
        except Exception as e:
            print("Mic error: Check PortAudio installation and microphone permissions.", e)
            return

        def record_loop():
            """This function runs continuously in a separate thread."""
            while self.is_running:
                frames = []
                # Collect audio data for the specified RECORD_SECONDS
                for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
                    try:
                        # Read audio chunk; exception_on_overflow=False prevents crashes
                        data = self.stream.read(CHUNK, exception_on_overflow=False)
                        frames.append(data)
                    except:
                        # Skip this chunk if there was a problem
                        continue

                audio_bytes = b"".join(frames)
                print("Collected bytes:", len(audio_bytes))

                # Basic check: skip if the audio chunk is too small/empty
                if len(audio_bytes) < 500:
                    continue

                # Convert raw bytes to the float32 NumPy array format required by Whisper
                audio_np = (
                    np.frombuffer(audio_bytes, dtype=np.int16)
                    .astype(np.float32)
                    / 32768.0 # Normalize to [-1, 1] range
                )

                try:
                    # Run the Whisper model on the audio segment
                    result = self.model.transcribe(audio_np, fp16=False)
                    text = result["text"].strip()

                    if text:
                        print("Heard:", text)
                        # Put the result into the queue for the main Streamlit thread to pick up
                        self.text_queue.put(text)

                except Exception as e:
                    print("Whisper error:", e)

        # Start the recording and transcription loop in the background
        threading.Thread(target=record_loop, daemon=True).start()

    def get_text(self):
        """Called by the main thread to safely retrieve results from the queue."""
        output = []
        # Non-blocking pull of all items currently in the queue
        while not self.text_queue.empty():
            output.append(self.text_queue.get())
        return output

    def stop(self):
        """Stops the recording thread and cleans up resources."""
        self.is_running = False # Signal the background thread to exit its loop
        if self.stream:
            try:
                self.stream.stop_stream()
                self.stream.close()
            except:
                pass
        # Note: self.p.terminate() is sometimes removed or commented out 
        # to prevent errors if PyAudio is terminated prematurely by the main thread.