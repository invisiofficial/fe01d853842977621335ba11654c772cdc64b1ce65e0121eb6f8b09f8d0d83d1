import tkinter as tk
import threading
import pyaudio
import numpy as np
import tensorflow as tf

# --- Constants ---

# Audio recording parameters
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
RECORD_SECONDS = 1

# Model and class parameters
MODEL_PATH = 'speech_commands_model.keras'
CLASS_NAMES = ['down', 'go', 'left', 'no', 'right', 'stop', 'up', 'yes']

# --- Preprocessing functions ---

def get_spectrogram(waveform):
    spectrogram = tf.signal.stft(waveform, frame_length=255, frame_step=128)
    spectrogram = tf.abs(spectrogram)
    return spectrogram

def get_mel_spectrogram(spectrogram, sample_rate=16000, num_mel_bins=40, lower_edge_hz=20.0, upper_edge_hz=4000.0):
    num_spectrogram_bins = spectrogram.shape[-1]
    linear_to_mel_weight_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins, num_spectrogram_bins, sample_rate, lower_edge_hz, upper_edge_hz)
    
    mel_spectrogram = tf.tensordot(spectrogram, linear_to_mel_weight_matrix, 1)
    mel_spectrogram.set_shape(spectrogram.shape[:-1].concatenate(
        linear_to_mel_weight_matrix.shape[-1:]))
    
    log_mel_spectrogram = tf.math.log(mel_spectrogram + 1e-6)
    return log_mel_spectrogram

# --- Main Application Class ---

class SpeechCommandApp:
    def __init__(self, root):
        """Initializes the application GUI and loads the model."""

        self.root = root
        self.root.title("Speech Command Recognition")
        
        # UI elements
        self.status_label = tk.Label(root, text="Press 'Record' to give a command", font=("Helvetica", 14))
        self.status_label.pack(pady=20)
        
        self.record_button = tk.Button(root, text="Record", command=self.start_recording_thread, font=("Helvetica", 16), width=20, height=2)
        self.record_button.pack(pady=10)
        
        self.result_label = tk.Label(root, text="", font=("Helvetica", 20, "bold"))
        self.result_label.pack(pady=20)
        
        # Load the trained model
        try:
            self.model = tf.keras.models.load_model(MODEL_PATH)
            self.status_label.config(text="Model loaded. Ready to start.")
        except Exception as e:
            self.status_label.config(text=f"Error loading model: {e}")
            self.record_button.config(state=tk.DISABLED)

    def start_recording_thread(self):
        """Starts a new thread for recording to avoid freezing the GUI."""

        self.record_button.config(state=tk.DISABLED)
        thread = threading.Thread(target=self.record_and_predict)
        thread.daemon = True
        thread.start()

    def record_and_predict(self):
        """Handles the audio recording and prediction process."""

        self.root.after(0, self.update_status, "Recording...")
        
        p = pyaudio.PyAudio()
        stream = p.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        frames_per_buffer=CHUNK)

        # Record for the specified duration
        frames = []
        for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
            data = stream.read(CHUNK)
            frames.append(data)
            
        stream.stop_stream()
        stream.close()
        p.terminate()
        
        self.root.after(0, self.update_status, "Processing...")
        
        # Convert byte data to numpy array
        audio_data = np.frombuffer(b''.join(frames), dtype=np.int16)
        
        # Normalize to float32 in range [-1, 1]
        waveform = audio_data.astype(np.float32) / 32768.0
        
        # Ensure waveform is exactly 16000 samples
        if len(waveform) > RATE:
            waveform = waveform[:RATE]
        elif len(waveform) < RATE:
            padding = np.zeros(RATE - len(waveform), dtype=np.float32)
            waveform = np.concatenate([waveform, padding])

        # Convert to TensorFlow tensor
        waveform_tensor = tf.convert_to_tensor(waveform, dtype=tf.float32)
        
        # Get spectrogram and mel-spectrogram
        spectrogram = get_spectrogram(waveform_tensor)
        mel_spectrogram = get_mel_spectrogram(spectrogram)
        
        # Add batch and channel dimensions for model input
        input_tensor = tf.expand_dims(mel_spectrogram, axis=0)
        input_tensor = tf.expand_dims(input_tensor, axis=-1)
        
        # Make prediction
        prediction = self.model.predict(input_tensor, verbose=0)
        predicted_index = np.argmax(prediction[0])
        predicted_command = CLASS_NAMES[predicted_index]
        
        # Update the UI with the result
        self.root.after(0, self.update_result, f"Predicted command: {predicted_command.upper()}")
        self.root.after(0, self.update_status, "Press 'Record' to give a command")
        self.root.after(0, lambda: self.record_button.config(state=tk.NORMAL))

    def update_status(self, text):
        """Helper function to update status label from any thread."""

        self.status_label.config(text=text)

    def update_result(self, text):
        """Helper function to update result label from any thread."""

        self.result_label.config(text=text)

    def run(self):
        """Starts the Tkinter event loop."""

        self.root.mainloop()

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("400x300")
    app = SpeechCommandApp(root)
    app.run()