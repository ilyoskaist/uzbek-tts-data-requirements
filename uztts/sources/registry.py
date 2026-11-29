"""Ma'lum (seed) manbalar ro'yxati va manba modeli.

Agent shu ro'yxatdan boshlaydi, keyin internetdan yangi manbalar topib qo'shadi.
`verify=True` bo'lgan yozuvlardagi raqamlar/litsenziya ishga tushirishdan oldin
qayta tekshirilishi kerak — ular qidiruv natijalaridan olingan, rasmiy emas.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class SourceType(str, Enum):
    HF_DATASET = "hf_dataset"          # HuggingFace datasets repo
    COMMON_VOICE = "common_voice"      # Mozilla Common Voice tarball/tsv
    GDRIVE = "gdrive"                  # Google Drive papka (uzbekvoice.ai)
    YOUTUBE = "youtube"                # video / playlist / kanal
    AUDIO_URL = "audio_url"            # to'g'ridan-to'g'ri mp3/wav havola
    TEXT_URL = "text_url"              # kitob matni (html/txt/epub)
    LOCAL = "local"                    # foydalanuvchi bergan papka


@dataclass
class Source:
    id: str
    type: SourceType
    url: str
    title: str = ""
    license: str = "unknown"
    single_speaker: bool | None = None
    est_hours: float | None = None
    has_transcript: bool | None = None
    text_url: str | None = None        # audio uchun mos matn (audiokitob -> kitob)
    sample_rate: int | None = None
    language_script: str = "latin"     # latin | cyrillic | both
    notes: str = ""
    verify: bool = False
    priority: int = 5                  # 1 = eng yuqori
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = self.type.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Source":
        d = dict(d)
        d["type"] = SourceType(d["type"])
        return cls(**d)


SEED_SOURCES: list[Source] = [
    Source(
        id="feruzaspeech",
        type=SourceType.HF_DATASET,
        url="https://huggingface.co/datasets/k2speech/FeruzaSpeech_44100_Hz_tts",
        title="FeruzaSpeech — 60 soat, bitta ayol diktor (Toshkent shevasi), lotin+kirill matn",
        license="other (karta shartlarini o'qing; tijorat uchun ruxsat so'rang)",
        single_speaker=True, est_hours=60, has_transcript=True, sample_rate=44100,
        language_script="both", priority=1, verify=True,
        notes="30 soatlik bitta diktor talabiga eng yaqin tayyor manba. arXiv:2410.00035",
    ),
    Source(
        id="common_voice_uz",
        type=SourceType.COMMON_VOICE,
        url="https://datacollective.mozillafoundation.org/datasets/cmn29fa4y0150o1073fqww73p",
        title="Mozilla Common Voice Scripted Speech 25.0 — Uzbek (~101 soat tasdiqlangan, 2299 kishi)",
        license="CC0-1.0 (qayta tarqatish taqiqlangan)",
        single_speaker=False, est_hours=101, has_transcript=True, sample_rate=48000,
        priority=2, verify=True,
        notes="client_id bo'yicha eng ko'p yozgan 1-3 kishini ajratib olish mumkin (speaker-stats buyrug'i).",
    ),
    Source(
        id="uzbekvoice_ai",
        type=SourceType.GDRIVE,
        url="https://uzbekvoice.ai",
        title="Uzbekvoice.ai — ~1400 soat crowd-source audio+matn (Google Drive)",
        license="ochiq (sayt shartlarini tekshiring)",
        single_speaker=False, est_hours=1400, has_transcript=True,
        priority=2, verify=True,
        notes="Ko'p ovozli; har bir ishtirokchi bo'yicha soatlarni hisoblab, eng ko'p yozganlarini olish.",
    ),
    Source(
        id="usc_issai",
        type=SourceType.HF_DATASET,
        url="https://huggingface.co/datasets/issai/uzbek_speech_corpus",
        title="USC — Uzbek Speech Corpus (105 soat, 958 kishi)",
        license="CC-BY-4.0", single_speaker=False, est_hours=105, has_transcript=True,
        priority=3, verify=True, notes="ASR uchun; ko'p ovozli, TTS uchun speaker filtri kerak.",
    ),
    Source(
        id="fleurs_uz",
        type=SourceType.HF_DATASET,
        url="https://huggingface.co/datasets/google/fleurs",
        title="FLEURS uz_uz (~10 soat, ko'p ovozli)",
        license="CC-BY-4.0", single_speaker=False, est_hours=10, has_transcript=True,
        priority=4, extra={"config": "uz_uz"},
    ),
    Source(
        id="uzbek_tts_toza",
        type=SourceType.HF_DATASET,
        url="https://huggingface.co/datasets/hostbot77/uzbek-tts-toza",
        title="uzbek-tts-toza — ~2000 klip, LJSpeech uslubidagi CSV",
        license="unknown", single_speaker=None, est_hours=None, has_transcript=True,
        priority=4, verify=True,
    ),
    Source(
        id="uz_speech_sidon",
        type=SourceType.HF_DATASET,
        url="https://huggingface.co/datasets/solnax/uz-speech-sidon-24k",
        title="uz-speech-sidon-24k", license="unknown", priority=5, verify=True,
    ),
    Source(
        id="ziyouz_library",
        type=SourceType.TEXT_URL,
        url="https://ziyouz.uz/",
        title="Ziyouz kutubxonasi — klassik o'zbek adabiyoti matnlari (audiokitob matni uchun)",
        license="matnlar: muallif vafotidan 50+ yil o'tgan asarlar jamoat mulki",
        priority=3,
        notes="Audiokitobni matn bilan tekislash (forced alignment) uchun matn manbai.",
    ),
    Source(
        id="youtube_audiobooks_search",
        type=SourceType.YOUTUBE,
        url="ytsearch50:o'zbek audiokitob to'liq",
        title="YouTube: o'zbek audiokitoblar (kanal/diktor qidiruvi)",
        license="mualliflik huquqi — faqat ruxsat etilgan yoki jamoat mulki asarlar",
        single_speaker=True, priority=3,
        notes="Agent bitta diktor o'qigan uzun audiokitoblar kanalini topadi; matnni ziyouz'dan oladi.",
    ),
]

YOUTUBE_QUERIES = [
    "o'zbek audiokitob to'liq",
    "audio kitob o'zbek tilida",
    "аудиокитоб ўзбек тилида",
    "o'zbek audio kitoblar roman",
    "Abdulla Qodiriy audiokitob",
    "Oybek Navoiy audiokitob",
    "Cho'lpon kecha va kunduz audiokitob",
    "G'afur G'ulom audiokitob",
    "o'zbek ertaklari audio",
    "O'zbekiston radiosi badiiy o'qish",
]

HF_QUERIES = ["uzbek", "uzbek speech", "uzbek tts", "uzbek asr", "o'zbek", "uz_uz", "uzbekvoice"]
