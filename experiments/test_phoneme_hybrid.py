from dataset_utils import parse_filename, require_project_root, new_output_dir
require_project_root()
import os
import librosa
import torch

# Вказуємо Python, де лежить бібліотека eSpeak (після її встановлення)
# Set PHONEMIZER_ESPEAK_LIBRARY externally if your installation requires it.
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import warnings
print("Завантаження спеціалізованої фонемної моделі...")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-xlsr-53-espeak-cv-ft")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-xlsr-53-espeak-cv-ft")

def recognize_phonemes(file_path):
    # Завантажуємо аудіо
    speech, rate = librosa.load(file_path, sr=16000)
    speech_trimmed, _ = librosa.effects.trim(speech, top_db=20)
    speech = librosa.util.normalize(speech_trimmed)
    
    # Пропускаємо через фонемну модель
    inputs = processor(speech, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    
    # Декодуємо результат у фонеми (IPA)
    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = processor.batch_decode(predicted_ids)[0]
    return transcription

# ==========================================
# ТЕСТУВАННЯ
# ==========================================
DATA_DIR = "dataset_augmented"
DEMO_SAMPLE_COUNT = 10
test_files = [f for f in sorted(os.listdir(DATA_DIR)) if f.endswith(".wav")][:DEMO_SAMPLE_COUNT] # Qualitative example, not an accuracy benchmark

print("\n--- РЕЗУЛЬТАТИ РОЗПІЗНАВАННЯ ФОНЕМ ---")
for file in test_files:
    file_path = os.path.join(DATA_DIR, file)
    speaker_id, label, augmentation, category = parse_filename(file)
    
    try:
        phonemes = recognize_phonemes(file_path)
        print(f"Файл: {file:25} | Очікували: {label:5} | Модель почула фонеми: [{phonemes}]")
    except Exception as e:
        raise RuntimeError(f"Audio processing failed: {e}") from e