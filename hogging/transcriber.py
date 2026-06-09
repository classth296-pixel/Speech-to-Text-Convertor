# transcriber.py — Wav2Vec2 logic extracted from your notebook

import torch
import librosa
import numpy as np
from transformers import Wav2Vec2ForCTC, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor

MODEL_NAME = "facebook/wav2vec2-base-960h"

_tokenizer = None
_feature_extractor = None
_model = None

def load_model():
    global _tokenizer, _feature_extractor, _model
    if _model is None:
        _tokenizer = Wav2Vec2CTCTokenizer.from_pretrained(MODEL_NAME)
        _feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
        _model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)
        _model.eval()
    return _tokenizer, _feature_extractor, _model

def transcribe_audio(audio_path: str) -> str:
   
    tokenizer, feature_extractor, model = load_model()

  
    audio, sampling_rate = librosa.load(audio_path, sr=16000)

  
    input_values = feature_extractor(
        audio,
        sampling_rate=sampling_rate,
        return_tensors="pt"
    ).input_values


    with torch.no_grad():
        logits = model(input_values).logits


    predicted_ids = torch.argmax(logits, dim=-1)
    transcription = tokenizer.batch_decode(predicted_ids)
    return transcription[0]
