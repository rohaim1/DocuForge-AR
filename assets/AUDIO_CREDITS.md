# Audio credits / مصادر الصوتيات

Every recording shipped in `assets/music`, `assets/sfx` and `assets/ambience` comes from OpenGameArt.org and is
released under **CC0 1.0 (public domain)**: no attribution is required and the files may be
redistributed, edited and used commercially. The CC0 licence was checked on each source page.
Credit is given anyway, with thanks to the authors.

جميع الملفات أدناه من OpenGameArt.org بترخيص **CC0 1.0** (ملكية عامة): يجوز استخدامها وتعديلها
وإعادة توزيعها تجاريًا دون شرط نسب. نذكر المؤلفين شكرًا لهم.

| File | Source (title, author) | Processing |
|---|---|---|
| `sfx/whoosh.ogg` | [Air whoosh](https://opengameart.org/content/air-whoosh) by pyranostudios | one swell (0.75–1.90 s of `whoosh2_0.wav`), 70 Hz high-pass, fades; padded so the peak lands at 1.0 s; loudness-matched to the built-in whoosh (-17.3 LUFS) |
| `sfx/boom.ogg` (also used for `impact`) | [Muffled Distant Explosion](https://opengameart.org/content/muffled-distant-explosion) by NenadSimic + [Synthesized explosion](https://opengameart.org/content/synthesized-explosion) by qubodup + [Explosion](https://opengameart.org/content/explosion-0) by TinyWorlds | three layers aligned on their onsets (body 0 dB, punch -4 dB, crack -9 dB) so the hit is audible on phone speakers, 4 s with a 1.2 s fade, peak -3 dBFS |
| `sfx/tension.ogg` | [Horror Atmosphere](https://opengameart.org/content/horror-atmosphere) ("Post Apocalyptic Wastelands", Juhani Junkala / SubspaceAudio) + [Space Winds](https://opengameart.org/content/space-winds) by aquinn | 115–126 s excerpt with wind at -12 dB, 2 s fade-in / 3 s fade-out; loudness-matched to the built-in tension bed (-16.9 LUFS) |
| `music/doc_drone.ogg` | [Unsolved Investigation](https://opengameart.org/content/unsolved-investigation) by isaiah658 | made seamless: the last 2.5 s are cross-faded (equal power) into the start, 45.5 s loop, peak -1 dBFS |
| `music/music_epic.ogg` (climax cue) | [Laments of the War](https://opengameart.org/content/laments-of-the-war) by Cethiel | the 62–102 s build of the preview, made seamless (3 s equal-power cross-fade), 37 s loop |
| `ambience/amb_ocean.ogg` | [Beach Ocean Waves](https://opengameart.org/content/beach-ocean-waves) (qubodup, recordings by jasinski) | the two wave recordings laid on a 32 s circular timeline with random spacing and stereo balance, plus a soft synthesised surf wash; seamless |
| `ambience/amb_forest.ogg` | [Park Ambiences](https://opengameart.org/content/park-ambiences) by Thimras ("birds") | steadiest 33 s stretch, 40 Hz high-pass, made seamless (30 s) |
| `ambience/amb_river.ogg` | [Park Ambiences](https://opengameart.org/content/park-ambiences) by Thimras ("river") | steadiest 33 s stretch, 40 Hz high-pass, made seamless (30 s) |
| `ambience/amb_wind.ogg` | [Windy Ambient Noise](https://opengameart.org/content/windy-ambient-noise) by Some Weirdo | steadiest 33 s stretch, 40 Hz high-pass, made seamless (30 s) |
| `ambience/amb_fire.ogg` | [Fireplace Sound Loop](https://opengameart.org/content/fireplace-sound-loop) by PagDev | 40 Hz high-pass, made seamless (26.8 s) |
| `ambience/amb_cave.ogg` | [Dripping water loop](https://opengameart.org/content/dripping-water-loop) by qubodup | made seamless (17.6 s) |
| `sfx/footsteps.ogg` | [Fantozzi's Footsteps (Grass/Sand & Stone)](https://opengameart.org/content/fantozzis-footsteps-grasssand-stone) by Fantozzi / qubodup | 60 Hz high-pass, peak -3 dBFS |
| `sfx/fire.ogg` | [Fire Crackling](https://opengameart.org/content/fire-crackling) by AntumDeluge | 0.4 s fade-out, peak -3 dBFS |

All files: 48 kHz stereo, Ogg Vorbis. The engine matches music and ambience loudness to the narration
automatically; SFX keep the levels above (same as the synthesised placeholders they replace).
Ambience loops are 30 s or longer and seamless, so the sound designer can loop them under any scene.

## Fallback / البديل

If a file is deleted or missing, the engine synthesises the sound locally instead
(`docuforge/audio/synth.py`, cached in `assets/generated/`), so a run never stops for a missing
sound. `riser`, `heartbeat`, `shimmer`, the cinematic layers of the sound designer (sub drop,
reverse impact, sweeps, falling, swell, drones, pulse, pad, piano...), `music_emotional` and the
ambiences without a recording (`amb_space`, `amb_deep`, `amb_industrial`, `amb_lab`) are synthesised.

Mixkit was considered and not used: its licence allows use in projects but not redistributing
the sound files themselves, which a public repository would do.
