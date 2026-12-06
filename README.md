# DocuForge-AR

نظام شخصي مستقل لإنتاج فيديوهات وثائقية عربية طويلة بجودة سينمائية، بأدوات مجانية فقط،
ويعمل على Linux وWindows وGitHub Actions بدون GPU.

**الحالة:** المرحلة الأولى (محرك الصوت) + المرحلة الثانية (محرك الصورة والحركة) + المرحلة 2.5 (صور مولّدة
بالذكاء الاصطناعي لكل مشهد، خطوط Cairo/Alexandria، تصميم صوتي سينمائي). لا توجد واجهة ويب بعد.

---

## ماذا يفعل محرك الصوت؟

```
script.json (مشاهد)
   │
   ├─ 1. TTS لكل مشهد على حدة (edge-tts · ar-EG-ShakirNeural) ── checkpoint بعد كل مشهد
   ├─ 2. قص الصمت + تجميع المشاهد مع وقفات درامية بدقة العينة الواحدة
   ├─ 3. توقيت الكلمات: faster-whisper (CPU, int8) ← حدود كلمات TTS ← تقدير نسبي
   ├─ 4. موسيقى + مؤثرات (ملفاتك أو تصميم صوتي يُركَّب محليًا: whoosh، boom، riser، tension…)
   ├─ 5. Auto-Ducking تدريجي باستباق للموسيقى والمؤثرات + Premix بدقة 32-bit float
   ├─ 6. Mastering: تطبيع جهارة EBU R128 + Limiter بعيّنات مضاعفة ×4 (منع الـclipping)
   └─ 7. فحص الجودة  →  master_audio.wav  +  timestamps.json  +  report.json
```

## التثبيت

المتطلبات: Python 3.10+ و FFmpeg (يتضمن ffprobe) بإصدار 5.1 أو أحدث، مبني مع libx264 و libass
(نسخ Ubuntu/Debian و gyan.dev لويندوز تحتويهما).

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

النتيجة في `projects/demo_script/output/`. أو المرحلتان معًا (صوت ثم فيديو) بأمر واحد:

```bash
python -m docuforge build examples/demo_script.json --project demo --vertical
```

أوامر الصوت الأخرى:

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
      "sfx": ["whoosh", {"name": "impact", "at": "end", "offset": 0.15, "gain_db": -6}],
      "visual_prompt": "The ancient Library of Alexandria at dawn, scholars among papyrus scrolls"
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
| `sfx` | `null` أو اسم أو كائن أو قائمة. `at`: `start` / `end` / `pause_mid` / رقم ثوانٍ من بداية الكلام. `offset` و`gain_db` و`duck` اختيارية |
| `visual_prompt` | اختياري: وصف إنجليزي للصورة المطلوبة للمشهد (نص أو قائمة نصوص، صورة لكل وصف) — انظر «صور الذكاء الاصطناعي» |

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

## التصميم الصوتي

بدون ملفاتك، تُركَّب المؤثرات والموسيقى محليًا بـ numpy (طبقات: sub-bass، ضوضاء بمرشح متحرك، تشبّع،
صدى مكاني ستيريو)، بلا إنترنت وبنتيجة ثابتة في كل تشغيل، وتُحفظ في `assets/generated/` (CC0، انظر
`LICENSE.txt` هناك). ملف بنفس الاسم في `assets/sfx/` أو `assets/music/` يحل محلها.

| الاسم | الصوت | الموضع الافتراضي | المستوى | تحت الراوي |
|---|---|---|---|---|
| `whoosh` | مرور هوائي يمين←يسار مع sub، ذروته عند 1.0 ث | تبلغ ذروته 0.2 ث قبل أول كلمة | ‎-5 | يُخفَّض |
| `impact` / `boom` | ضربة سينمائية عميقة: هبوط 100←30Hz، ضربة، صدى قاعة مظلم | بعد آخر كلمة بـ 0.12 ث | ‎-2 | يُخفَّض |
| `riser` | تصاعد توتر 3 ث (ضوضاء صاعدة، نغمة صاعدة، صنج معكوس) | ينتهي عند موضعه | ‎-7 | يُخفَّض |
| `tension` | طبقة غموض 10 ث (sub، تنافر نصف تون، نبض) | قبل الكلام بـ 1.5 ث | ‎-13 | لا |
| `heartbeat` | ثلاث نبضات قلب | بداية الكلام | ‎-5 | لا |
| `shimmer` | جرس متلألئ في قاعة واسعة، للكشف والأمل | قبل الكلام بـ 0.3 ث | ‎-9 | يُخفَّض |
| `doc_drone` (موسيقى) | pad وثائقي Dm–Bb–F–C + sub + أوستيناتو بيانو، حلقة 64 ث بلا فاصل | — | — | — |

المستويات بالـ dB نسبةً للراوي. **الموسيقى:** ‎-7 LU في الوقفات و‎-17 LU تحت الكلام (`ducking.music_db` /
`ducking.ducked_db`). **المؤثرات:** بكامل قوتها في الوقفات (حيث تقع الانتقالات والضربات)، وتنخفض ‎-8 dB تحت
الكلام بمنحنى استباقي 0.15 ث (`ducking.sfx_ducked_db`، و0 لإلغائه)، فلا يغطي whoosh أو riser كلمة أبدًا.
`"duck": false` في المؤثر (أو افتراضيًا في `tension` و`heartbeat`) يبقيه كما هو.
في العرض المرفق، داخل نطاق وضوح الكلام (300–4000Hz) يعلو صوت الراوي على الموسيقى والمؤثرات بوسيط +24.9 dB.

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

---

# المرحلة الثانية: محرك الصورة والحركة (Visual & Motion Engine)

```
projects/<name>/output/timestamps.json + master_audio.wav + script.json (حقل visual لكل مشهد)
   │
   ├─ 1. Timeline: حدود كل مشهد بالإطار (frame) من segment_start، وعدد الإطارات الكلي من عدد عينات الصوت
   ├─ 2. المرئيات لكل مشهد: ملفاتك المحلية ← صور AI من visual_prompt + لقطات Pexels ← خلفية إجرائية (أخيرًا)
   ├─ 3. Ken Burns بدقة أقل من البكسل + تلاشٍ متقاطع (أو dip/cut) ينتهي لحظة بدء كلام المشهد التالي
   ├─ 4. طبقة ASS واحدة: ترجمة عربية متزامنة بالكلمة + بطاقات (عنوان/تاريخ/مكان/اقتباس) + HUD متحرك
   ├─ 5. تدريج لوني موحّد (RGB) + vignette + حبيبات فيلم → BT.709 → H.264 — مقطع لكل مشهد (checkpoint)
   ├─ 6. دمج المقاطع بلا إعادة ترميز + الصوت AAC → final_video.mp4 (+ final_video_vertical.mp4)
   └─ 7. فحص ffprobe: الترميز، الأبعاد، 30fps، عدد الإطارات، تطابق المدة مع master_audio.wav، فك ترميز كامل
```

## التشغيل

```bash
python -m docuforge video build projects/demo                       # 1920x1080 / 30fps
python -m docuforge video build projects/demo --vertical            # + نسخة Shorts 1080x1920
python -m docuforge video build projects/demo --visuals D:/my_shots # مجلد صور/فيديوهات إضافي
python -m docuforge video check projects/demo/output/final_video.mp4
python -m docuforge video providers                                  # حالة مزودي المرئيات
```

خيارات مفيدة: `--captions phrase|word|off`، `--no-highlight`، `--no-hud`، `--no-cards`، `--grade NAME`،
`--transition dissolve|dip|cut`، `--preset`، `--crf`، `--workers N`، `--no-ai`، `--no-pexels`، `--no-preview`،
`--config video.json`، `--script FILE` (لتجربة مرئيات مختلفة دون إعادة الصوت)، `--force-video`.
إعادة التشغيل **تستأنف**: لا يُعاد ترميز إلا مقطع المشهد الذي تغيّر شيء يخصه (صورة، بطاقة، ترجمة، إعدادات).

## مصادر المرئيات

ترتيب البحث لكل مشهد (`providers.order`):

1. **ملف صريح في السكريبت:** `"visual": {"file": "shots/harbor.jpg"}` (أو `files` لعدة لقطات).
2. **مجلدات المشهد:** `<id>.jpg`، `<id>_2.mp4`، `<id>-3.png`… وكل ما داخل مجلد `<id>/`، بالبحث في:
   `--visuals` ← `projects/<name>/visuals/` ← `assets/visuals/`.
   الصور: `jpg png webp bmp tif` — الفيديو: `mp4 mov m4v mkv webm avi gif`.
   كل ملف يُفحص قبل الاستخدام؛ الملف التالف يُتخطّى ويُسجَّل، ولا يوقف التشغيل. ملفاتك تُستخدم وحدها دائمًا.
3. **صور الذكاء الاصطناعي (مجانية):** لكل مشهد له `visual_prompt` تُولَّد صورة سينمائية لكل وصف (ويُضاف
   كادر ثانٍ قريب للمشهد الطويل ذي الوصف الواحد)، ثم تتحرك بـ Ken Burns. يُلحق بالوصف أسلوب موحّد
   (`providers.ai.style`: لقطة فيلم وثائقي، إضاءة طبيعية درامية، تدريج teal/amber، بلا نصوص).
   - بلا أي مفتاح: الطبقة المجانية المجهولة من **Pollinations.ai** (صورة 1024x576 تقريبًا عليها شعار الخدمة
     الصغير، وصورة كل ~15 ث تقريبًا).
   - `HF_TOKEN` في `.env`: **Hugging Face Inference** المجاني (FLUX.1-schnell بدقة 1920x1088، بلا شعار).
   - `POLLINATIONS_API_KEY` (مجاني من enter.pollinations.ai): Flux بدقة Full HD بلا شعار.
   الصور تُخزَّن في `projects/<name>/cache/ai/` (فإعادة التشغيل لا تحتاج شبكة وتعطي الصورة نفسها، فالبذرة
   ثابتة لكل وصف)، وتُوثَّق في `output/visual_credits.json` مع الوصف والبذرة والنموذج. الإطار المرسوم الذي
   تضيفه النماذج أحيانًا (حافة صورة مطبوعة، أشرطة سوداء) يُقص تلقائيًا، دون المساس بشعار الخدمة أبدًا.
   أثناء ظهور أي صورة مولّدة تظهر في الركن السفلي ملاحظة صغيرة «صورة مولّدة بالذكاء الاصطناعي · pollinations.ai»
   (`providers.ai.label`، و`""` لإخفائها): المشاهد يعرف أنها تصور وليست صورة تاريخية، والخدمة تبقى منسوبة
   حتى حين يقص الإطار العمودي شعارها. أي فشل (بلا إنترنت، ازدحام HTTP 402/429/5xx يُعاد بعده الطلب، رفض
   401/403 يوقف المزود لبقية التشغيل) يعني فقط «لا صورة» والانتقال للمصدر التالي.
4. **Pexels (اختياري):** يعمل فقط إذا وُجد `PEXELS_API_KEY` في البيئة أو في `.env` (انسخ `.env.example`)،
   وللمشهد `"query"` (كلمات إنجليزية). يفضّل لقطات الفيديو ثم الصور، لا يكرر نفس اللقطة في مشهدين،
   ويخزّن البحث والتنزيلات في `projects/<name>/cache/pexels/` فإعادة التشغيل لا تحتاج شبكة. كل لقطة
   مستخدمة تُوثَّق في `output/visual_credits.json`.
   صور AI ولقطات Pexels **تتقاسم** المشهد: لقطة لكل ~4.5 ث (`providers.shot_seconds`) بحد أقصى 3
   (`providers.max_shots`)، ويحتفظ Pexels بلقطة واحدة على الأقل إن كان للمشهد `query`، فيبدأ المشهد
   بالصورة المولّدة ثم يقطع إلى لقطة حقيقية.
5. **إجرائي (الملاذ الأخير، دائمًا متاح):** خلفيات داكنة `#062C29` بعناصر ليمونية/ذهبية `#C9E94D`، ثلاثة أنماط:
   `grid` (شبكة تقنية + عُقد بيانات)، `contour` (خطوط كنتورية طبوغرافية)، `radar` (رادار بمسح دوّار).
   تتحرك الكاميرا ببطء فوقها، وتُضاف حركة HUD: خط مسح، نبضات، دوران الرادار. يُختار النمط حسب `mood`
   أو يُحدد بـ `"style"`. تُستخدم فقط إذا لم يعطِ أي مصدر سابق شيئًا (مثلًا بلا إنترنت).

**الصور الثابتة:** Ken Burns تلقائي متنوّع (`zoom_in`، `pan_left`، `zoom_out`، `pan_right`…)، والصورة العريضة
في الإطار العمودي تُمسح أفقيًا. **الفيديو:** يُقص ليملأ الإطار، يُحوَّل إلى 30fps، يُكرَّر إذا كان أقصر من
المشهد، مع دفع بطيء للأمام (push-in). المشهد الطويل ذو اللقطات المتعددة يُقسَّم عند فواصل الكلام.

## حقل `visual` في السكريبت (كله اختياري)

```json
"visual": {
  "file": "shots/harbor.jpg",
  "query": "ancient harbor ships",
  "style": "contour",
  "motion": "pan_left",
  "focus": [0.5, 0.4],
  "transition": "dip",
  "start": 2.0,
  "card": {"type": "date", "text": "48 ق.م", "subtitle": "حريق الإسكندرية", "at": 0.5, "duration": 4}
}
```

| الحقل | الوصف |
|---|---|
| `file` / `files` | صورة/فيديو أو قائمة لقطات |
| `query` / `queries` | كلمات بحث Pexels (إنجليزية) |
| `prompt` / `prompts` | مثل `visual_prompt` على مستوى المشهد: أوصاف إنجليزية لصور AI |
| `provider` | فرض مصدر واحد للمشهد: `local` · `ai` · `pexels` · `procedural` |
| `style` | `auto` · `grid` · `contour` · `radar` للخلفية الإجرائية |
| `motion` | `auto` · `zoom_in` · `zoom_out` · `pan_left` · `pan_right` · `pan_up` · `pan_down` · `static` |
| `focus` | مركز القص/الحركة `[x, y]` من 0 إلى 1 (مهم للنسخة العمودية) |
| `transition` | الانتقال **إلى** هذا المشهد: `dissolve` · `dip` (عبر الأسود) · `cut` |
| `start` | ثوانٍ تُتخطّى من بداية ملفات الفيديو |
| `card` / `cards` | `title` (عنوان فصل) · `date` (تاريخ بأرقام عربية) · `label` · `location` · `quote`؛ `at` بالثواني من بداية المشهد |

يمكن أيضًا إضافة `"subtitle"` بجانب `"title"` في أعلى السكريبت ليظهر تحت عنوان الافتتاح، وقسم `"video"`
بأي إعدادات من `docuforge/video/config.py` (مثل `{"grade": {"preset": "warm_archive"}}`).

## الترجمة العربية (ASS)

- تُقطَّع الجمل من توقيت الكلمات في `timestamps.json`: عند علامات الترقيم والوقفات الطبيعية، بحد أقصى
  سطرين (~38 حرفًا للسطر أفقيًا، ~19 عموديًا) و6 ثوانٍ، مع موازنة طول السطرين.
- `phrase` (الافتراضي): الجملة كاملة والكلمة المنطوقة الآن بلون `#C9E94D`. `word`: كلمة واحدة في كل مرة
  (مناسب للـ Shorts). `off`: بلا ترجمة.
- الخطوط (رخصة OFL، مضمّنة في `assets/fonts`): **Cairo Bold** للترجمة السفلية بحجم 6.5% من ارتفاع الإطار
  (70px في 1080p، و90px في النسخة العمودية) مع حد خارجي 4px وظل 3px لوضوح القراءة على الهاتف،
  و**Alexandria** للعناوين والبطاقات. التحكم: `captions.size`، `captions.outline`، `captions.shadow`.
  التشكيل والربط عبر HarfBuzz واتجاه RTL عبر FriBidi داخل libass (`shaping=complex`)، مع علامة RLM
  في بداية كل سطر و`Encoding -1` حتى تقع علامات الترقيم والأرقام في مكانها الصحيح.
- فوق الصور والفيديو يُضاف تدرّج داكن ناعم (scrim) أسفل الإطار يضمن وضوح الترجمة دون صندوق صلب
  (`captions.scrim`، الافتراضي 0.45، و0 لإلغائه)؛ الخلفيات الإجرائية لا تحتاجه. أو `captions.box: true` لصندوق.
- يُصدَّر أيضًا `captions.srt` (لرفعه كترجمة على YouTube) و`captions.ass`.

## الصورة النهائية

- **تدريج لوني موحّد** لكل المشاهد قبل الترجمة: `documentary` (الافتراضي: ظلال مائلة للأزرق المخضر،
  إضاءات دافئة، منحنى S بأسود مرفوع قليلًا، تشبّع 88%)، `warm_archive`، `cold_mystery`، `neutral`، `none`،
  ويمكن إضافة ملف LUT بصيغة `.cube` (`grade.lut`). ثم vignette وحبيبات فيلم خفيفة.
- **الانتقالات:** تلاشٍ 0.8 ث بين المشاهد ينتهي بالضبط عند أول كلمة في المشهد الجديد، 0.6 ث بين اللقطات،
  ظهور من الأسود 1 ث واختفاء إليه 2 ث (مع تلاشي الموسيقى).
- **الترميز:** H.264 High (CRF 18، preset medium) + AAC-LC 192k 48kHz، `yuv420p`، وسوم BT.709،
  `+faststart`. التحويل من RGB إلى YUV يتم بمصفوفة BT.709 المطابقة للوسوم (لا انزياح في الألوان).
- **تطابق المدة:** محرك الصوت يطيل الخاتمة حتى عدد صحيح من الإطارات (`frame_align_fps`، أقل من 1/30 ث)،
  فيصبح طول الفيديو = طول `master_audio.wav` بالعينة: مثال العرض 2,068,800 عينة = 1293 إطارًا = 43.100000 ث.
  ويُكتب ملف MP4 بمقياس زمني (`movie_timescale`) يقسم العينة والإطار معًا، لأن المقياس الافتراضي (1/1000 ث)
  يقتطع مسار AAC عندما لا تكون المدة عددًا صحيحًا من الملّي ثانية. النتيجة: `duration_ts` لمسار AAC في
  `final_video.mp4` والمعاينة = 2,068,800 = عدد عينات `master_audio.wav` تمامًا.

## مخرجات المرحلة الثانية

```
projects/<name>/
├── output/
│   ├── final_video.mp4            1920x1080 · 30fps · H.264 + AAC
│   ├── final_video_vertical.mp4   1080x1920 (مع --vertical)
│   ├── preview.mp4                معاينة مضغوطة 960x540
│   ├── captions.srt / captions.ass
│   ├── visual_credits.json        مصدر كل صورة AI (الوصف، البذرة، النموذج) وكل لقطة Pexels
│   └── video_report.json          كل فحص، مصدر كل لقطة، السرعة، أي تدهور حدث
├── work/video/                    plates/ (خلفيات مخزنة) · <format>/overlay.ass · <format>/segments/seg_0000.mp4
├── video_state.json               checkpoint لكل مقطع مشهد (بصمة كل ما يؤثر فيه)
└── cache/                         ai/ (الصور المولّدة + وصفها) · pexels/ (نتائج البحث والتنزيلات)
```

## الاعتمادية في المرحلة الثانية

- **Checkpoint لكل مشهد:** بصمة المقطع تشمل الصورة (SHA-256)، الحركة، الانتقالات، أحداث الترجمة/البطاقات
  الواقعة في زمنه فقط، التدريج والترميز. مقطع تالف أو ناقص الإطارات يُكتشف ويُعاد.
- **Fallback:** ملف تالف ← يُتخطى؛ فشل فك ترميز فيديو أثناء الرندر ← خلفية إجرائية للمشهد؛ خدمة الصور أو
  Pexels معطّلة ← المصدر التالي ثم الإجرائي؛ غياب libass ← فيديو بلا طبقات مع تسجيل ذلك؛ غياب libx264 ← libopenh264؛ فشل الدمج بلا ترميز في
  الفحص ← دمج بإعادة ترميز. كل ذلك في `video_report.json` و`logs/errors.log`.
- **التوازي:** المشاهد مستقلة فتُرندر بالتوازي (`workers`)، وكل مقطع يبدأ بإطار مفتاحي فيُدمج بلا إعادة ترميز.

## لماذا Ken Burns بـ Pillow وليس zoompan؟

فلتر `zoompan` في FFmpeg يقرّب نافذة القص إلى بكسلات صحيحة، فتظهر رجفة واضحة في الحركة البطيئة (الحل
المعتاد هو تكبير الصورة 4–8 مرات قبله، وهو بطيء جدًا على CPU). هنا تُحسب الكاميرا بإحداثيات عشرية ويُعاد
تشكيل كل إطار (affine) من صورة عمل محضّرة مرة واحدة بالدقة اللازمة، ثم تُمرَّر الإطارات إلى FFmpeg الذي
يتولى التدريج والترجمة والترميز والدمج.

## المثال المرفق

`examples/demo_script.json` (مكتبة الإسكندرية، 4 مشاهد) يحتوي لكل مشهد وصفين إنجليزيين في `visual_prompt`:
مدينة الإسكندرية القديمة وقاعة المكتبة، الميناء والسفن ونسّاخ المخطوطات، السفن المحترقة عام 48 ق.م والمكتبة
المشتعلة، ومكتبة الإسكندرية الحديثة وقاعة قراءتها. الصور تُولَّد عند أول تشغيل (8 صور، ~3 دقائق على
الطبقة المجانية) ثم تُقرأ من الكاش. المعاينة: `examples/demo_output/demo_video_preview.mp4`، ومصادر
الصور في `examples/demo_output/visual_credits.json`.

## الاختبارات

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

الاختبارات تعمل بدون إنترنت (مزود TTS وهمي يولّد نغمات)، وتغطي:

- **الصوت:** صيغة السكريبت، دقة الوقفات، منحنى الـducking مقاسًا من خرج FFmpeg الفعلي، دقة تموضع المؤثرات
  بالعينة، الـlimiter، محاذاة الطول لعدد صحيح من الإطارات، الاستئناف، الملفات التالفة، ومسارات الـfallback.
- **الصورة (`tests/test_video_units.py`):** تقطيع الترجمة وموازنة السطور وعدم تداخلها، ألوان ASS وRTL، بقاء
  كاميرا Ken Burns داخل الصورة (72 حالة)، تغطية كل إطار بطبقة أو طبقتين بالضبط، توقيت الانتقالات، ترتيب
  ملفات المشهد، `.env`، رفض أخطاء الإعدادات.
- **الصورة من طرف لطرف (`tests/test_video_engine.py`، على إطار صغير 320x180):** تطابق عدد الإطارات ومدة
  AAC مع `master_audio.wav` بالعينة وH.264/AAC والأبعاد (أفقي وعمودي)، الاستئناف (تعديل بطاقة يعيد مقطعًا
  واحدًا فقط، ومقطع تالف يُعاد)، الصور/الفيديو المحلية والملفات التالفة، فشل فك ترميز فيديو أثناء الرندر،
  وPexels عبر خادم وهمي محلي (تنزيل، تخزين مؤقت، توثيق المصدر، ثم HTTP 500/401 دون توقف الرندر).
- **المرحلة 2.5 (`tests/test_phase25.py`):** مزود صور AI مقابل خدمة وهمية محلية (مسار Pollinations المجهول
  والمفتاح، Hugging Face بالتوكن، الكاش والتوثيق، إعادة المحاولة بعد 402/503، تعطيل المزود بعد 401)،
  رفض الصور التالفة/الفارغة، قص الإطار المرسوم مع بقاء كل بكسل من الشعار، تقاسم المشهد بين AI وPexels،
  ملاحظة المصدر على الشاشة، `visual_prompt` و`duck` في السكريبت، خفض المؤثرات تحت الكلام مقاسًا من خرج
  FFmpeg، شكل كل مؤثر (ذروة الـwhoosh، تصاعد الـriser، عمق الـboom)، والخطوط.

على GitHub Actions تعمل الاختبارات (Ubuntu + Windows) فقط عند تغيّر الكود (`docuforge/`، `tests/`، الخطوط،
المتطلبات)، لا عند تعديل التوثيق أو الأمثلة، ويُلغى التشغيل الأقدم عند دفع جديد لتوفير الدقائق. ومن تبويب
Actions ← `ci` ← **Run workflow** يمكن تشغيلها يدويًا مع خيار رندر العرض الحقيقي كاملًا (صوت + صورة،
أفقي/عمودي) ورفعه كـartifact، وتُستخدم `HF_TOKEN` و`POLLINATIONS_API_KEY` و`PEXELS_API_KEY` من أسرار
المستودع إن وُجدت (وبدونها تُستخدم طبقة Pollinations المجانية).

## ملاحظات معمارية (مراجعة MoneyPrinterTurbo)

ما أخذناه: تحويل كل مقطع إلى PCM بمعدل عينات موحّد وحساب الإزاحات من عدد العينات الفعلي (لا من مدة
MP3)، صمت بعدد عينات دقيق للوقفات، ترميز نهائي واحد، مهلة لـ edge-tts، والاستفادة من `WordBoundary`.

ما تجنبناه: سلسلة `if/elif` ضخمة لاختيار المزود حسب بادئة اسم الصوت (استبدلناها بواجهة + سجل)،
وموسيقى بمستوى ثابت بلا ducking ولا limiter، وعدم وجود checkpoint لكل مشهد.
