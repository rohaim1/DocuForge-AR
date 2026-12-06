# DocuForge-AR

نظام شخصي مستقل لإنتاج فيديوهات وثائقية عربية طويلة بجودة سينمائية، بأدوات مجانية فقط،
ويعمل على Linux وWindows وGitHub Actions بدون GPU.

**الحالة:** المرحلة الأولى — محرك الصوت (Audio Engine). لا يوجد محرك بصري بعد.

---

## ماذا يفعل محرك الصوت؟

```
script.json (مشاهد)
   │
   ├─ 1. TTS لكل مشهد على حدة (edge-tts · ar-EG-ShakirNeural) ── checkpoint بعد كل مشهد
   ├─ 2. قص الصمت + تجميع المشاهد مع وقفات درامية بدقة العينة الواحدة
   ├─ 3. توقيت الكلمات: faster-whisper (CPU, int8) ← حدود كلمات TTS ← تقدير نسبي
   ├─ 4. موسيقى + مؤثرات (ملفاتك أو بدائل مُولَّدة محليًا عبر FFmpeg)
   ├─ 5. Auto-Ducking تدريجي باستباق + Premix بدقة 32-bit float
   ├─ 6. Mastering: تطبيع جهارة EBU R128 + Limiter بعيّنات مضاعفة ×4 (منع الـclipping)
   └─ 7. فحص الجودة  →  master_audio.wav  +  timestamps.json  +  report.json
```

## التثبيت

المتطلبات: Python 3.10+ و FFmpeg (يتضمن ffprobe) بإصدار 5.1 أو أحدث.

```bash
# Linux
sudo apt install ffmpeg
pip install -r requirements.txt
```

```powershell
# Windows
winget install Gyan.FFmpeg
pip install -r requirements.txt
```

إذا لم يكن FFmpeg على PATH: عيّن `DOCUFORGE_FFMPEG` و `DOCUFORGE_FFPROBE` لمسار الملفين.

## التشغيل

```bash
python -m docuforge audio build examples/demo_script.json
```

النتيجة في `projects/demo_script/output/`. أوامر أخرى:

```bash
python -m docuforge audio build my_script.json --project ep01 --whisper-model medium
python -m docuforge audio build my_script.json --project ep01 --force-scene s07   # إعادة مشهد واحد
python -m docuforge audio assets          # توليد مكتبة الموسيقى/المؤثرات التجريبية
python -m docuforge audio check FILE.wav  # فحص أي ملف صوتي (المدة، الذروة، الجهارة)
python -m docuforge audio providers       # مزودو TTS المسجلون
```

خيارات `build` المهمة: `--config FILE.json`، `--voice`، `--rate`، `--no-whisper`، `--music NAME`،
`--no-music`، `--no-sfx`، `--workers N`، `--force`. التشغيل نفسه مرة أخرى **يستأنف** ولا يعيد إلا ما تغيّر.

## صيغة السكريبت

```json
{
  "title": "عنوان الحلقة",
  "audio": { "intro_padding": 1.5 },
  "scenes": [
    {
      "id": "s01",
      "text": "النص المقروء…",
      "mood": "mysterious",
      "pause_after": 1.2,
      "sfx": ["whoosh", {"name": "impact", "at": "end", "offset": 0.15, "gain_db": -6}]
    }
  ]
}
```

| الحقل | الوصف |
|---|---|
| `id` | معرّف فريد (حروف لاتينية/أرقام/`_`/`-`)، يُستخدم كاسم لملفات المشهد |
| `text` | النص العربي للمشهد |
| `mood` | يضبط الإلقاء والموسيقى: `neutral, informative, calm, mysterious, dramatic, tense, epic, sad, hopeful, inspiring` |
| `pause_after` | الوقفة بالثواني **من آخر عينة مسموعة في المشهد حتى أول عينة مسموعة في المشهد التالي** (0–30) |
| `sfx` | `null` أو اسم أو كائن أو قائمة. `at`: `start` / `end` / `pause_mid` / رقم ثوانٍ من بداية الكلام. `offset` و`gain_db` اختياريان |

يمكن أن يكون الملف قائمة مشاهد فقط. حقل `audio` اختياري ويطبّق إعدادات خاصة بالحلقة.

### أثر الـ mood

| mood | السرعة | الطبقة | الموسيقى في الوقفة التالية |
|---|---|---|---|
| mysterious | ‎-8% | ‎-3Hz | ‎+2 dB |
| dramatic | ‎-6% | ‎-2Hz | ‎+3 dB |
| epic | ‎-3% | ‎-2Hz | ‎+4 dB |
| hopeful | ‎-2% | ‎+2Hz | ‎+2 dB |
| sad | ‎-10% | ‎-3Hz | ‎+1 dB |

(تُضاف إلى السرعة الأساسية ‎-4%. القائمة الكاملة في `docuforge/audio/config.py`.)

## المخرجات

```
projects/<name>/
├── script.json            نسخة السكريبت المستخدم
├── state.json             الـ checkpoint (بصمة كل مشهد + توقيتاته)
├── scenes/                s01.tts.mp3 (خام) · s01.wav (مقصوص، 48kHz mono)
├── work/                  voice_track.wav · premix.wav · premix_filtergraph.txt · ducking_envelope.json
├── output/
│   ├── master_audio.wav   48kHz · 24-bit · stereo · ‎-16 LUFS · سقف ‎-1 dBFS
│   ├── timestamps.json    توقيت كل مشهد وكل كلمة (بالثواني على master)
│   └── report.json        الفحوص، الجهارة، مصدر التوقيت، أي تدهور حدث
└── logs/                  engine.log (كل شيء) · errors.log (التحذيرات والأخطاء)
```

كل مشهد في `timestamps.json` يحتوي: `segment_start/segment_end` (تغطي البرنامج كاملًا بلا فجوات —
جاهزة للمحرك البصري)، `speech_start/speech_end`، `pause_end`، `timing_source`، `match_ratio`،
`sfx`، و`words` (كلمات السكريبت نفسها بإملائها الأصلي، لكل كلمة `start/end/source/confidence`).

## الاعتمادية

- **Checkpointing:** كل مشهد يُحفظ فور نجاحه مع بصمة (النص + الصوت + الإعدادات). عند الاستئناف لا يُعاد
  توليد مشهد إلا إذا تغيّرت بصمته أو فشل فحص سلامة ملفه (طول الـheader + SHA-256).
  كل الكتابة ذرية (ملف مؤقت ثم إعادة تسمية)، فانقطاع الكهرباء لا يترك ملفًا نصف مكتوب يُعتبر جاهزًا.
- **Graceful fallback:**
  - فشل Whisper ← حدود كلمات edge-tts ← تقدير نسبي بطول الكلمات. الصوت لا يتأثر أبدًا.
  - مؤثر مفقود/تالف ← يُتخطى. موسيقى تالفة ← تُلغى. فشل المكساج ← `without_music` ← `without_sfx` ← `voice_only`.
  - فشل TTS لمشهد ← تُكمَل باقي المشاهد وتُحفظ، ويتوقف التشغيل برسالة واضحة. أعد التشغيل للاستئناف.
  - كل تدهور يُسجَّل في `report.json` و`logs/errors.log`.
- **QA:** المدة الفعلية = المدة المخططة (±50ms)، الصيغة، عدم الصمت، لا clipping، السقف، الجهارة.

## إضافة مزود TTS (مثل Gemini)

المحرك لا يعرف إلا الواجهة `TTSProvider`:

```python
from docuforge.audio.tts import TTSProvider, TTSResult, register_provider

@register_provider
class GeminiTTSProvider(TTSProvider):
    name = "gemini"
    audio_extension = ".wav"

    def synthesize(self, text, voice, output_path):
        ...  # استدعاء الخدمة وكتابة الملف إلى output_path
        return TTSResult(output_path, words=[])  # حدود الكلمات اختيارية

    def identity(self):
        return {"provider": self.name, "model": "..."}  # تغييرها يعيد توليد المشاهد
```

ثم `"voice": {"provider": "gemini", "voice": "..."}` في الإعدادات. لا تعديل في المحرك.

## الاختبارات

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

الاختبارات تعمل بدون إنترنت (مزود TTS وهمي يولّد نغمات)، وتغطي: صيغة السكريبت، دقة الوقفات،
منحنى الـducking مقاسًا من خرج FFmpeg الفعلي، دقة تموضع المؤثرات بالعينة، الـlimiter، الاستئناف،
اكتشاف الملفات التالفة، وكل مسارات الـfallback. تعمل تلقائيًا على GitHub Actions (Ubuntu + Windows).
تشغيل `workflow_dispatch` يولّد العرض الحقيقي ويرفعه كـartifact.

## ملاحظات معمارية (مراجعة MoneyPrinterTurbo)

ما أخذناه: تحويل كل مقطع إلى PCM بمعدل عينات موحّد وحساب الإزاحات من عدد العينات الفعلي (لا من مدة
MP3)، صمت بعدد عينات دقيق للوقفات، ترميز نهائي واحد، مهلة لـ edge-tts، والاستفادة من `WordBoundary`.

ما تجنبناه: سلسلة `if/elif` ضخمة لاختيار المزود حسب بادئة اسم الصوت (استبدلناها بواجهة + سجل)،
وموسيقى بمستوى ثابت بلا ducking ولا limiter، وعدم وجود checkpoint لكل مشهد.
