# مكتبة الموسيقى والمؤثرات الصوتية

| المجلد | المحتوى |
|---|---|
| `assets/music/` | ملفات الموسيقى (تُرفع على Git): الموسيقى الحقيقية المرفقة أو ملفاتك |
| `assets/sfx/` | ملفات المؤثرات (تُرفع على Git): المؤثرات الحقيقية المرفقة أو ملفاتك |
| `assets/ambience/` | حلقات الأجواء (بحر، غابة، نهر، رياح، نار، كهف…) التي يختارها مصمم الصوت حسب المشهد |
| `assets/generated/` | بدائل يولّدها المحرك محليًا عند غياب الملف (غير مرفوعة على Git) |

## الملفات المرفقة (CC0)

| الملف | الاسم في السكريبت | المحتوى |
|---|---|---|
| `music/doc_drone.ogg` | `doc_drone` (الموسيقى الافتراضية) | "Unsolved Investigation"، حلقة 45.5 ث بلا فاصل |
| `sfx/whoosh.ogg` | `whoosh` | موجة هواء عابرة، ذروتها عند 1.0 ث |
| `sfx/boom.ogg` | `boom` و`impact` | انفجار بعيد مكتوم + ضربة + شظايا |
| `sfx/tension.ogg` | `tension` | جو قاتم متصاعد 11 ث |
| `sfx/footsteps.ogg` | `footsteps` | خطوات على رمل وحجر |
| `sfx/fire.ogg` | `fire` | طقطقة نار |
| `music/music_epic.ogg` | `music_epic` | موسيقى أوركسترالية للذروة فقط (يختارها مشرف الموسيقى) |
| `ambience/amb_ocean.ogg` | `amb_ocean` | أمواج حقيقية على شاطئ، حلقة 32 ث |
| `ambience/amb_forest.ogg` | `amb_forest` | غابة وطيور، 30 ث |
| `ambience/amb_river.ogg` | `amb_river` | نهر جارٍ، 30 ث |
| `ambience/amb_wind.ogg` | `amb_wind` | رياح، 30 ث |
| `ambience/amb_fire.ogg` | `amb_fire` | نار مشتعلة، 26.8 ث |
| `ambience/amb_cave.ogg` | `amb_cave` | قطرات ماء في مكان مغلق، 17.6 ث |

كلها تسجيلات حقيقية بترخيص CC0 (ملكية عامة) من OpenGameArt.org: المؤلفون والروابط وطريقة المعالجة في
[`AUDIO_CREDITS.md`](AUDIO_CREDITS.md).

## الاستبدال والإضافة
ضع ملفًا بنفس الاسم في المجلد المناسب وسيُستخدم دون أي تعديل في الكود:

```
assets/music/doc_drone.mp3   ← يحل محل الموسيقى المرفقة (احذف doc_drone.ogg أو استخدم اسمًا جديدًا مع --music)
assets/sfx/riser.wav         ← يحل محل riser المولّد
assets/sfx/door_creak.flac   ← مؤثر جديد، يُستدعى في السكريبت بـ "sfx": ["door_creak"]
```

الامتدادات المدعومة: `wav, flac, mp3, ogg, m4a, aac, opus`. ترتيب البحث: الاسم نفسه ثم مرادفه
(`impact` ↔ `boom`) ثم البديل المولّد.

## البدائل المولّدة (Fallback)

إذا لم يوجد ملف لاسم معروف، يُركَّب الصوت محليًا بـ numpy (`docuforge/audio/synth.py`) دون إنترنت، فلا يتوقف
التشغيل أبدًا: `doc_drone`، `whoosh`، `impact`/`boom`، `riser`، `tension`، `heartbeat`، `shimmer`، وطبقات
مصمم الصوت السينمائي: `sub_drop`، `rumble`، `reverse_impact`، `sweep`، `whoosh_fast`، `whoosh_soft`، `falling`،
`hit_precise`، `swell`، `debris`، `water_drip`، `door`، `machine`، والطبقات الممتدة `drone_low`، `pulse`، `metallic`،
`pad`، `piano`، والموسيقى `music_emotional`، والأجواء `amb_space`، `amb_deep`، `amb_industrial`، `amb_lab`.
ما ليس له ملف مرفق يُولَّد دائمًا. لإعادة توليدها:
`python -m docuforge audio assets --force`.

لضبط مستوى الموسيقى: المحرك يقيس جهارة ملف الموسيقى ويطابقها مع جهارة التعليق تلقائيًا،
فلا داعي لتطبيع ملفاتك يدويًا. المؤثرات تُستخدم بمستواها في الملف (ذروة نحو ‎-3 dBFS مناسبة).
