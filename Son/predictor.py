import threading
import time

import matplotlib.pyplot as plt
import numpy as np
import librosa
import librosa.display
import yaml
from keras.models import load_model
from joblib import load
import sys
import tkinter as tk
from tkinter import ttk, scrolledtext
from keras.src.losses import MeanSquaredError
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import sounddevice as sd
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

zenodoModel = "./model/model_fan_id_00_6_dB.h5"
zenodoModelClass = "./model/model_fan_id_00_6_dB_class.h5"
zenodoFolder = "./dataset/6_dB/fan/id_00/test"
masiModel = "./model/model_fan_masi_6_dB.h5"
masiModelClass = "./model/model_fan_id_00_6_dB_class.h5"
masiFolder = "./dataset/6_dB/fan/masi/test"


class WatcherHandler(FileSystemEventHandler):
    def __init__(self, param, model, clf, canvas_frame, result_label, error_label, play_button, root):
        self.param = param
        self.model = model
        self.clf = clf
        self.canvas_frame = canvas_frame
        self.result_label = result_label
        self.error_label = error_label
        self.play_button = play_button
        self.root = root
        self.current_audio = None
        self.current_sr = None

    def file_load(self, wav_name, mono=False):
        return librosa.load(wav_name, sr=None, mono=mono)

    def demux_wav(self, wav_name, channel=0):
        multi_channel_data, sr = self.file_load(wav_name)
        if multi_channel_data.ndim <= 1:
            return sr, multi_channel_data
        return sr, np.array(multi_channel_data)[channel, :]

    def file_to_vector_array(self, file_name, n_mels=64, frames=5, n_fft=1024, hop_length=512, power=2.0):
        dims = n_mels * frames
        sr, y = self.demux_wav(file_name)
        mel_spectrogram = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=power)
        log_mel_spectrogram = 20.0 / power * np.log10(mel_spectrogram + sys.float_info.epsilon)

        vectorarray_size = len(log_mel_spectrogram[0, :]) - frames + 1
        if vectorarray_size < 1:
            return np.empty((0, dims), float)

        vectorarray = np.zeros((vectorarray_size, dims), float)
        for t in range(frames):
            vectorarray[:, n_mels * t: n_mels * (t + 1)] = log_mel_spectrogram[:, t: t + vectorarray_size].T

        return vectorarray

    def plot_waveform(self, y, sr, title="Waveform"):
        fig, ax = plt.subplots(figsize=(8, 3))
        timescale = np.arange(y.shape[0]) / sr
        ax.plot(timescale, y)
        ax.set_title(title)
        ax.set_xlabel('Time [s]')
        ax.set_ylabel('Amplitude')
        plt.tight_layout()
        return fig

    def plot_spectrogram(self, y, sr, title="Spectrogram"):
        fig, ax = plt.subplots(figsize=(8, 3))
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
        img = librosa.display.specshow(D, y_axis='log', x_axis='time', ax=ax, sr=sr, cmap='magma')
        fig.colorbar(img, ax=ax, format="%+2.0f dB")
        ax.set_title(title)
        plt.tight_layout()
        return fig

    def plot_feature_vector(self, vectorarray, title='Feature Vector'):
        fig, ax = plt.subplots(figsize=(8, 3))
        cax = ax.imshow(vectorarray.T, aspect='auto', origin='lower', cmap='coolwarm')
        fig.colorbar(cax, ax=ax)
        ax.set_title(title)
        ax.set_ylabel('Feature Index')
        ax.set_xlabel('Time Frame')
        plt.tight_layout()
        return fig

    def plot_feature_vector_output(self, output_vector, title='Feature Vector Output'):
        fig, ax = plt.subplots(figsize=(8, 3))
        cax = ax.imshow(output_vector.T, aspect='auto', origin='lower', cmap='coolwarm')
        fig.colorbar(cax, ax=ax)
        ax.set_title(title)
        ax.set_ylabel('Feature Index')
        ax.set_xlabel('Time Frame')
        plt.tight_layout()
        return fig

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(".wav"):
            time.sleep(0.5)
            print(f"Nouvel élément détecté : {event.src_path}")
            data = self.file_to_vector_array(
                event.src_path,
                n_mels=self.param["feature"]["n_mels"],
                frames=self.param["feature"]["frames"],
                n_fft=self.param["feature"]["n_fft"],
                hop_length=self.param["feature"]["hop_length"],
                power=self.param["feature"]["power"]
            )

            prediction = self.model.predict(data)
            error = np.mean(np.square(data - prediction), axis=1)
            prediction_mean = np.mean(error)
            print(f"Erreur moyenne : {prediction_mean}")
            self.error_label.config(text=f"Erreur moyenne du modèle: {prediction_mean:.4f}")

            err = np.array([[prediction_mean]])
            y_pred = self.clf.predict(err)
            status = "Normal" if (y_pred == 0) else "Anormaux"
            print("Prédiction du classifieur :", status)
            self.result_label.config(text=f"Résultat de la classification: {status}")

            sr, y = self.demux_wav(event.src_path)

            waveform_fig = self.plot_waveform(y, sr, title="Waveform de " + event.src_path)
            spectrogram_fig = self.plot_spectrogram(y, sr, title="Spectrogramme de " + event.src_path)
            feature_vector_fig = self.plot_feature_vector(data, title="Vecteur de caractéristiques de " + event.src_path)
            feature_vector_output_fig = self.plot_feature_vector_output(prediction,title="Vecteur de caractéristiques (sortie)")

            for widget in self.canvas_frame.winfo_children():
                widget.destroy()

            self.add_canvas(waveform_fig)
            self.add_canvas(spectrogram_fig)
            self.add_canvas(feature_vector_fig)
            self.add_canvas(feature_vector_output_fig)

            self.root.geometry(f"{self.root.winfo_width()}x{self.root.winfo_height()}")

            self.current_audio = y
            self.current_sr = sr

    def add_canvas(self, fig):
        canvas = FigureCanvasTkAgg(fig, self.canvas_frame)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=10)
        canvas.draw()

    def play_audio(self):
        try:
            if self.current_audio is not None and self.current_sr is not None:
                sd.stop()  # Stop any currently playing audio
                sd.play(self.current_audio, self.current_sr)
            else:
                print("Aucun audio chargé.")
        except Exception as e:
            print(f"Erreur lors de la lecture audio : {e}")


def start_folder_monitor(folder_to_watch, param, model, clf, canvas_frame, error_label,result_label, play_button, root):
    event_handler = WatcherHandler(param, model, clf, canvas_frame, error_label , result_label, play_button, root)
    play_button.config(command=event_handler.play_audio)
    observer = Observer()
    observer.schedule(event_handler, folder_to_watch, recursive=False)
    observer.start()

    observer.join()


def create_gui():
    root = tk.Tk()
    root.title("Surveillance de fichiers audio")

    main_frame = ttk.Frame(root)
    main_frame.pack(fill=tk.BOTH, expand=True)

    canvas = tk.Canvas(main_frame)
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    scrollbar = ttk.Scrollbar(main_frame, orient=tk.VERTICAL, command=canvas.yview)
    scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    canvas.configure(yscrollcommand=scrollbar.set)

    scrollable_frame = ttk.Frame(canvas)
    scrollable_window = canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")

    def on_frame_configure(event):
        canvas.configure(scrollregion=canvas.bbox("all"))

    scrollable_frame.bind("<Configure>", on_frame_configure)

    result_label = ttk.Label(root, text="Résultat de la classification: Aucun fichier détecté")
    result_label.pack(pady=10)

    error_label = ttk.Label(root, text="Erreur moyenne du modèle: Non calculée")
    error_label.pack(pady=5)

    play_button = ttk.Button(root, text="Lire l'audio")
    play_button.pack(pady=10)
    with open("baseline.yaml", "r") as stream:
        param = yaml.safe_load(stream)

    model = load_model(masiModel, custom_objects={"mse": MeanSquaredError()})
    clf = load(masiModelClass)
    folder_to_watch = masiFolder
    monitor_thread = threading.Thread(
        target=start_folder_monitor,
        args=(folder_to_watch, param, model, clf, scrollable_frame,error_label,result_label, play_button, root),
        daemon=True
    )
    monitor_thread.start()

    root.mainloop()


if __name__ == "__main__":
    create_gui()
