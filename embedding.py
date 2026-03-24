import torch
import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
from pathlib import Path

class ChatterboxWithVoiceCache(ChatterboxTTS):

    def save_voice(self, audio_prompt_path: str, save_path: str):
        """One-time: compute and save voice conditionals from an audio clip."""
        self.prepare_conditionals(audio_prompt_path, exaggeration=0.5)
        torch.save(self.conds, save_path)
        print(f"Saved voice to {save_path}")

    def load_voice(self, save_path: str):
        """Load cached voice conditionals. Call once after model load."""
        self.conds = torch.load(save_path, map_location=self.device)
        print(f"Loaded voice from {save_path}")

    def speak(self, text: str, **kwargs):
        """Generate speech using loaded voice. No audio file needed."""
        assert self.conds is not None, "Call load_voice() first"
        return self.generate(text, **kwargs)  # no audio_prompt_path


# --- Usage ---
model = ChatterboxWithVoiceCache.from_pretrained(device="cuda")

# One time only:
model.save_voice("my_clip.wav", "my_voice.pt")

# Every time after (just load + speak):
model.load_voice("my_voice.pt")

wav = model.speak("This is fast — no audio file processing at inference.", exaggeration=0.5)
ta.save("output.wav", wav, model.sr)