import torchaudio as ta
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS
from chatterbox.tts import ChatterboxTTS
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

import os
from dotenv import load_dotenv
from huggingface_hub import login

load_dotenv()
login(token=os.getenv("HF_TOKEN"))

# Turbo

# model = ChatterboxTurboTTS.from_pretrained(device="cuda")
# text = "Businesses won't be competitive if they don't lean into Artificial Intelligence says Hemant Taneja."
# wav = model.generate(text, audio_prompt_path="data/shweta_english.wav")
# ta.save("output/english-clip3.wav", wav, model.sr)

# Original

# model = ChatterboxTTS.from_pretrained(device="cuda")
# text = "Thank you for calling CareLine Medical. If this is a life-threatening emergency, please hang up and dial 911 immediately. For scheduling or changing an appointment, press 1. For medication questions or refill requests, press 2. For lab results and medical records, press 3. To speak with a nurse for clinical guidance, press 4. For insurance or billing assistance, press 5"
# wav = model.generate(text,audio_prompt_path="data/preeti.wav")
# ta.save("output/test-original-preeti.wav", wav, model.sr)

# Multilingual

multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
hindi_text = "मर्जर की खबर के बाद शेयर में आई तूफानी तेजी, 20% चढ़ा ये स्‍टॉक."
wav_hindi = multilingual_model.generate(hindi_text, language_id="hi", audio_prompt_path="data/shweta_singh.wav")
ta.save("output/hindi3-clip1.wav", wav_hindi, multilingual_model.sr)