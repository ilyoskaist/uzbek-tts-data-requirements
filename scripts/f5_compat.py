"""torchaudio >= 2.9 audio o'qish uchun torchcodec talab qiladi. U yo'q yoki buzilgan bo'lsa,
torchaudio.load ni soundfile asosidagi o'quvchi bilan almashtiradi (WAV/FLAC/OGG uchun yetarli).

  from scripts.f5_compat import ensure_audio_loading
  ensure_audio_loading()          # f5_tts import qilinishidan OLDIN chaqiring
"""
from __future__ import annotations


def _soundfile_load(uri, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, *args, **kwargs):
    import soundfile as sf
    import torch
    data, sr = sf.read(uri, start=frame_offset, frames=num_frames, dtype="float32", always_2d=True)  # (kadr, kanal)
    arr = data.T.copy() if channels_first else data
    return torch.from_numpy(arr), sr


def ensure_audio_loading(verbose: bool = True) -> str:
    """'torchcodec' (o'zgarishsiz) yoki 'soundfile' (almashtirildi) qaytaradi."""
    import torchaudio
    try:
        import torchcodec  # noqa: F401
        from torchcodec.decoders import AudioDecoder  # noqa: F401  — kutubxonalar haqiqatan yuklanishini tekshirish
        return "torchcodec"
    except Exception as e:  # ImportError, OSError (FFmpeg .so topilmadi), RuntimeError
        torchaudio.load = _soundfile_load
        if verbose:
            print(f"[f5_compat] torchcodec ishlamadi ({type(e).__name__}: {str(e)[:120]}) — soundfile ishlatiladi")
        return "soundfile"
