"""AudioEngine: script JSON in, ``master_audio.wav`` + ``timestamps.json`` out.

Pipeline (each stage logs to ``<project>/logs``):

1. TTS per scene (parallel, checkpointed)        -> scenes/<id>.wav
   or, with ``voiceover`` (``--voiceover FILE``), a ready-made narration file is transcribed
   once by Whisper, aligned to the script and cut into the same per-scene stems (external.py)
2. Timeline with exact pauses + narration track  -> work/voice_track.wav
3. Word timings (Whisper -> TTS boundaries -> estimate, checkpointed)
4. Sound design (sound_design.py): scene profiles, pacing beats, ambience, beds, transitions,
   impacts, micro effects and music cues -> work/sound_design.json; narration polish (voice FX)
5. Premix + mastering, degrading gracefully      -> output/master_audio.wav
6. QA of every output                            -> output/timestamps.json, output/report.json

Only stage 1 can stop a run (a scene with no voice cannot be faked); everything after it
degrades instead of failing, and every degradation is recorded in the report.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path

from docuforge import __version__
from docuforge.core.ffmpeg import (
    FFmpegError, ffmpeg_bin, ffmpeg_version, ffprobe_bin, measure_loudness, probe_audio, run_ffmpeg,
)
from docuforge.core.fsutil import atomic_write_json, read_json, sha256_json, temp_path_for
from docuforge.core.logging_setup import attach_project_logs, detach_handlers

from .alignment import (
    WhisperAligner, align_to_script, estimate_words, tokenize_script, tts_words_as_recognized,
)
from .assets import AssetLibrary
from .config import AudioConfig, mood_preset
from .ducking import SpeechRegion, build_envelope, build_sfx_envelope, duck_points
from .external import ExternalVoiceoverError, build_external_timeline, split_voiceover
from .mixer import LoopCue, MixPlan, SfxEvent, master, render_premix
from .sound_design import SoundDesign, Span, design as design_sound
from .qa import check_master, check_scene_stem
from .script import Scene, Script
from .state import StateStore, utc_now
from .tts import TTSProvider, create_provider
from .voiceover import SceneAudio, SceneRenderer, Timeline, build_timeline, video_rate, write_voice_track

log = logging.getLogger(__name__)

REFERENCE_VOICE_LUFS = -18.0   # SFX gains are defined against narration at this loudness
TIMESTAMPS_VERSION = 2
VOICE_FX = "highpass=f=70,acompressor=threshold=0.1:ratio=2.5:attack=8:release=140:makeup=1,equalizer=f=3200:t=q:w=1.2:g=1.5"


class EngineError(RuntimeError):
    pass


@dataclass
class EngineResult:
    project_dir: Path
    master_path: Path
    timestamps_path: Path
    report_path: Path
    duration: float
    degradations: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)


@dataclass
class SceneTiming:
    words: list[dict]          # stem-relative seconds
    source: str                # whisper | tts | estimated
    match_ratio: float
    transcript: str = ""


class AudioEngine:
    def __init__(
        self,
        project_dir: Path,
        cfg: AudioConfig,
        provider: TTSProvider | None = None,
        assets: AssetLibrary | None = None,
    ):
        self.project_dir = Path(project_dir)
        self.cfg = cfg
        self._provider = provider
        self.assets = assets or AssetLibrary()
        self.scenes_dir = self.project_dir / "scenes"
        self.work_dir = self.project_dir / "work"
        self.output_dir = self.project_dir / "output"
        self.logs_dir = self.project_dir / "logs"

    # ------------------------------------------------------------------ public API
    def run(self, script: Script, *, force: bool = False, force_scenes: tuple[str, ...] = ()) -> EngineResult:
        for d in (self.scenes_dir, self.work_dir, self.output_dir, self.logs_dir):
            d.mkdir(parents=True, exist_ok=True)
        handlers = attach_project_logs(self.logs_dir)
        provider: TTSProvider | None = None
        started = time.monotonic()
        stages: dict[str, float] = {}
        degradations: list[str] = []
        state = StateStore(self.project_dir / "state.json")
        try:
            log.info("=" * 70)
            log.info("DocuForge-AR %s | audio engine | project '%s' | %d scenes",
                     __version__, self.project_dir.name, len(script.scenes))
            self._preflight()
            atomic_write_json(self.project_dir / "script.json", script.to_dict())
            aligner = WhisperAligner(self.cfg.whisper) if self.cfg.whisper.enabled else None
            narration: dict = {"source": "tts", "provider": self.cfg.voice.provider}

            t = time.monotonic()
            if self.cfg.voiceover:
                try:
                    split = split_voiceover(Path(self.cfg.voiceover), script.scenes, self.cfg, self.scenes_dir,
                                            self.work_dir, state, aligner, degradations)
                except ExternalVoiceoverError as exc:
                    raise EngineError(str(exc)) from exc
                audios, narration = split.audios, split.info
                timings = {sid: SceneTiming(x.words, x.source, x.match_ratio, x.transcript)
                           for sid, x in split.timings.items()}
                stages["voiceover"] = time.monotonic() - t
                timeline = build_external_timeline(script.scenes, audios, self.cfg)
            else:
                provider = self._provider or create_provider(self.cfg.voice.provider, **self.cfg.voice.options)
                audios = self._render_scenes(script.scenes, provider, state, force, force_scenes)
                stages["tts"] = time.monotonic() - t
                timeline = build_timeline(script.scenes, audios, self.cfg)

            t = time.monotonic()
            voice_path = self.work_dir / "voice_track.wav"
            write_voice_track(timeline, audios, voice_path)
            log.info("Narration track: %.3fs (%d samples @ %d Hz)",
                     timeline.duration, timeline.total_samples, timeline.sample_rate)
            stages["assemble"] = time.monotonic() - t

            if not self.cfg.voiceover:
                t = time.monotonic()
                timings = self._align(script.scenes, audios, state, aligner, degradations)
                stages["alignment"] = time.monotonic() - t

            t = time.monotonic()
            mix_voice = self._voice_fx(voice_path, timeline, degradations)
            voice_loudness = measure_loudness(mix_voice)
            if voice_loudness.integrated_lufs <= -70.0:
                raise EngineError("Narration track is silent; refusing to master it")
            plan, music_info, design = self._plan_mix(script.scenes, timeline, mix_voice,
                                                      voice_loudness.integrated_lufs, degradations)
            stages["plan"] = time.monotonic() - t

            t = time.monotonic()
            master_path = self.output_dir / "master_audio.wav"
            mix_label, master_result, plan = self._mix_with_fallbacks(plan, master_path, degradations)
            stages["mix_master"] = time.monotonic() - t

            t = time.monotonic()
            checks, master_stats = check_master(master_path, timeline.duration, self.cfg)
            stem_checks = [check_scene_stem(audios[s.id].wav_path, audios[s.id].samples, timeline.sample_rate)
                           for s in script.scenes]
            stages["qa"] = time.monotonic() - t

            design_report = self._design_report(script.scenes, design, plan, mix_label)
            atomic_write_json(self.work_dir / "sound_design.json", design_report)
            timestamps = self._timestamps(script, timeline, audios, timings, plan, music_info,
                                          master_stats, aligner, narration, design_report)
            timestamps_path = self.output_dir / "timestamps.json"
            atomic_write_json(timestamps_path, timestamps)

            fatal = [c for c in checks + stem_checks if not c.ok and c.fatal]
            warnings = [c for c in checks + stem_checks if not c.ok and not c.fatal]
            for c in warnings:
                log.warning("QA warning: %s - %s", c.name, c.detail)
            report = {
                "status": "ok" if not fatal else "failed_validation",
                "docuforge_version": __version__,
                "finished_at": utc_now(),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                "stage_seconds": {k: round(v, 2) for k, v in stages.items()},
                "ffmpeg": {"path": ffmpeg_bin(), "version": ffmpeg_version()},
                "master": {"path": str(master_path), "planned_duration": round(timeline.duration, 4),
                           "mix": mix_label, "limiter": master_result.limiter,
                           "gain_db": round(master_result.gain_db, 2), **master_stats},
                "loudness": {"voice_track": voice_loudness.to_dict(), "premix": master_result.premix.to_dict()},
                "narration": narration,
                "scenes": {
                    "total": len(script.scenes),
                    "rendered": sum(1 for a in audios.values() if not a.cached),
                    "from_checkpoint": sum(1 for a in audios.values() if a.cached),
                    "timing_sources": {s.id: timings[s.id].source for s in script.scenes},
                },
                "whisper": None if aligner is None else {
                    "model": aligner.label, "available": aligner.available, "error": aligner.load_error,
                    "load_seconds": round(aligner.load_seconds, 2)},
                "music": music_info,
                "voice_fx": mix_voice != voice_path,
                "sfx": [e.to_dict() for e in plan.sfx if e.category == "script"],
                "sound_design": {k: v for k, v in design_report.items() if k != "scenes"},
                "checks": [c.to_dict() for c in checks + stem_checks],
                "degradations": degradations,
                "config": self.cfg.to_dict(),
            }
            report_path = self.output_dir / "report.json"
            atomic_write_json(report_path, report)
            state.add_run({"at": utc_now(), "status": report["status"], "duration": round(timeline.duration, 3),
                           "rendered": report["scenes"]["rendered"], "degradations": len(degradations)})

            for c in checks:
                log.info("QA %-12s %s  %s", c.name, "PASS" if c.ok else ("FAIL" if c.fatal else "WARN"), c.detail)
            if fatal:
                raise EngineError("Master failed validation: " + "; ".join(f"{c.name}: {c.detail}" for c in fatal))
            log.info("Done in %.1fs -> %s (%.2fs)", time.monotonic() - started, master_path, timeline.duration)
            if degradations:
                log.warning("Finished with %d degradation(s); see report.json", len(degradations))
            return EngineResult(self.project_dir, master_path, timestamps_path, report_path,
                                timeline.duration, degradations, report)
        except Exception:
            log.exception("Audio engine run failed")
            raise
        finally:
            if provider is not None:
                provider.close()
            detach_handlers(handlers)

    # ------------------------------------------------------------------ stages
    def _preflight(self) -> None:
        try:
            ffmpeg_bin()
            ffprobe_bin()
        except FFmpegError as exc:
            raise EngineError(str(exc)) from exc
        # A hard kill (power loss, kill -9) can leave half-written temp files behind. They were
        # never renamed into place, so they are never mistaken for finished work; just tidy up.
        for folder in (self.scenes_dir, self.work_dir, self.output_dir):
            for orphan in [*folder.glob("*.tmp[0-9]*"), *folder.glob("*.part")]:
                try:
                    orphan.unlink()
                    log.info("Removed orphaned temp file from an interrupted run: %s", orphan.name)
                except OSError:
                    pass
        version = ffmpeg_version()
        log.info("FFmpeg %s at %s", ".".join(map(str, version)) if version else "(git build)", ffmpeg_bin())

    def _render_scenes(self, scenes: list[Scene], provider: TTSProvider, state: StateStore,
                       force: bool, force_scenes: tuple[str, ...]) -> dict[str, SceneAudio]:
        renderer = SceneRenderer(provider, self.cfg, self.scenes_dir, state)
        wanted = set(force_scenes)
        unknown = wanted - {s.id for s in scenes}
        if unknown:
            log.warning("--force-scene ids not in script: %s", ", ".join(sorted(unknown)))
        audios: dict[str, SceneAudio] = {}
        failures: dict[str, str] = {}
        with ThreadPoolExecutor(max_workers=self.cfg.tts_workers, thread_name_prefix="tts") as pool:
            futures = {pool.submit(renderer.render, s, force or s.id in wanted): s for s in scenes}
            for future in as_completed(futures):
                scene = futures[future]
                try:
                    audios[scene.id] = future.result()
                except Exception as exc:
                    failures[scene.id] = f"{type(exc).__name__}: {exc}"
                    log.error("[%s] TTS failed: %s", scene.id, failures[scene.id])
        done = len(audios)
        log.info("TTS: %d/%d scenes ready (%d from checkpoint)", done, len(scenes),
                 sum(1 for a in audios.values() if a.cached))
        if failures:
            state.add_run({"at": utc_now(), "status": "tts_failed", "failed": failures})
            raise EngineError(
                f"{len(failures)} scene(s) failed TTS: {', '.join(failures)}. "
                f"{done} finished scene(s) are checkpointed; re-run the same command to resume."
            )
        return audios

    def _align(self, scenes: list[Scene], audios: dict[str, SceneAudio], state: StateStore,
               aligner: WhisperAligner | None, degradations: list[str]) -> dict[str, SceneTiming]:
        timings: dict[str, SceneTiming] = {}
        whisper_failed_noted = False
        for scene in scenes:
            audio = audios[scene.id]
            sr = audio.sample_rate
            span = (audio.lead / sr, (audio.samples - audio.trail) / sr)
            tokens = tokenize_script(scene.text)
            fingerprint = sha256_json({"wav": audio.sha256, "text": scene.text,
                                       "whisper": aligner.fingerprint_part() if aligner else None})
            cached = state.get("alignment", scene.id)
            whisper_usable = aligner is not None and aligner.available
            if cached and cached.get("fingerprint") == fingerprint and (
                cached.get("source") == "whisper" or not whisper_usable
            ):
                timings[scene.id] = SceneTiming(cached["words"], cached["source"],
                                                cached.get("match_ratio", 0.0), cached.get("transcript", ""))
                log.info("[%s] word timings from checkpoint (%s)", scene.id, cached["source"])
                continue

            timing: SceneTiming | None = None
            if aligner is not None and aligner.available:
                try:
                    t = time.monotonic()
                    recognised, transcript = aligner.transcribe(audio.wav_path, scene.text)
                    words, ratio = align_to_script(tokens, recognised, *span)
                    timing = SceneTiming([w.to_dict() for w in words], "whisper", ratio, transcript)
                    log.info("[%s] whisper: %d words, %.0f%% exact matches (%.1fs)",
                             scene.id, len(words), ratio * 100, time.monotonic() - t)
                    if ratio < 0.5:
                        log.warning("[%s] low whisper/script agreement (%.0f%%): check pronunciation. "
                                    "Heard: %s", scene.id, ratio * 100, transcript)
                except Exception as exc:
                    if not aligner.available and not whisper_failed_noted:
                        degradations.append(f"Whisper unavailable ({aligner.load_error}); used fallback timings")
                        whisper_failed_noted = True
                    elif aligner.available:
                        degradations.append(f"[{scene.id}] whisper failed ({type(exc).__name__}: {exc}); "
                                            "used fallback timings")
                        log.warning("[%s] whisper failed: %s", scene.id, exc)
            if timing is None and audio.tts_words:
                words, ratio = align_to_script(tokens, tts_words_as_recognized(audio.tts_words), *span)
                timing = SceneTiming([w.to_dict() for w in words], "tts", ratio)
                log.info("[%s] word timings from TTS boundaries (%.0f%% matched)", scene.id, ratio * 100)
            if timing is None:
                words = estimate_words(tokens, *span)
                timing = SceneTiming([w.to_dict() for w in words], "estimated", 0.0)
                log.warning("[%s] word timings estimated from text length", scene.id)
                if aligner is not None:  # Whisper was wanted, so this is a degradation
                    degradations.append(f"[{scene.id}] word timings estimated (no Whisper, no TTS boundaries)")
            timings[scene.id] = timing
            state.put("alignment", scene.id, {
                "fingerprint": fingerprint, "source": timing.source, "match_ratio": round(timing.match_ratio, 4),
                "transcript": timing.transcript, "words": timing.words,
            })
        return timings

    def _voice_fx(self, voice_path: Path, timeline: Timeline, degradations: list[str]) -> Path:
        """Narration polish: 70 Hz high-pass, gentle 2.5:1 compression, a touch of presence.
        Sample-exact (no latency); any failure keeps the untouched narration."""
        if not (self.cfg.sound_design.enabled and self.cfg.sound_design.voice_fx):
            return voice_path
        out = self.work_dir / "voice_fx.wav"
        tmp = temp_path_for(out)
        try:
            run_ffmpeg(["-i", str(voice_path), "-af", VOICE_FX, "-c:a", "pcm_f32le", str(tmp)], desc="voice fx")
            if abs(probe_audio(tmp).duration - timeline.duration) > 0.01:
                raise FFmpegError("voice FX changed the narration length")
            tmp.replace(out)
            return out
        except (FFmpegError, OSError) as exc:
            degradations.append(f"voice FX skipped: {str(exc).splitlines()[0]}")
            log.warning("Voice FX failed, using the plain narration: %s", exc)
            return voice_path
        finally:
            if tmp.exists():
                tmp.unlink()

    def _loudness(self, path: Path) -> float:
        """Integrated loudness of an asset file, cached by path, size and time."""
        cache_path = self.work_dir / "asset_loudness.json"
        if not hasattr(self, "_lufs_cache"):
            try:
                self._lufs_cache = read_json(cache_path) if cache_path.is_file() else {}
            except (OSError, ValueError):
                self._lufs_cache = {}
        st = path.stat()
        key = f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}"
        if key not in self._lufs_cache:
            self._lufs_cache[key] = measure_loudness(path).integrated_lufs
            atomic_write_json(cache_path, self._lufs_cache)
        return self._lufs_cache[key]

    def _plan_mix(self, scenes: list[Scene], timeline: Timeline, voice_path: Path, voice_lufs: float,
                  degradations: list[str]) -> tuple[MixPlan, dict, SoundDesign | None]:
        sr = timeline.sample_rate
        plan = MixPlan(voice_path=voice_path, duration=timeline.duration)
        music_info: dict = {"enabled": bool(self.cfg.music)}
        sd = self.cfg.sound_design
        design: SoundDesign | None = None
        if sd.enabled:
            try:
                spans = [Span(x.speech_start / sr, x.speech_end / sr, x.pause_end / sr) for x in timeline.slots]
                design = design_sound(scenes, spans, timeline.duration, self.cfg)
            except Exception as exc:   # the designer must never stop a run
                degradations.append(f"sound design skipped: {type(exc).__name__}: {exc}")
                log.exception("Sound design failed; mixing the script's own cues only")
        regions = design.regions if design else [
            SpeechRegion(slot.speech_start / sr, slot.speech_end / sr, mood_preset(slot.mood).music_swell_db)
            for slot in timeline.slots]

        if self.cfg.music:
            try:
                path, origin = self.assets.resolve("music", self.cfg.music)
                if path is None:
                    raise FileNotFoundError(f"no music named '{self.cfg.music}' in {self.assets.user_dir('music')}")
                info = probe_audio(path)
                if info.duration < 1.0:
                    raise ValueError(f"music file too short ({info.duration:.2f}s)")
                music_lufs = self._loudness(path)
                plan.music_path = path
                plan.music_gain_db = voice_lufs - music_lufs
                plan.envelope = build_envelope(regions, timeline.duration, self.cfg.ducking)
                atomic_write_json(self.work_dir / "ducking_envelope.json",
                                  [{"t": round(t, 4), "db": round(db, 2)} for t, db in plan.envelope])
                music_info.update({"name": self.cfg.music, "file": str(path), "source": origin,
                                   "file_lufs": round(music_lufs, 2), "gain_db": round(plan.music_gain_db, 2),
                                   "level_db": self.cfg.ducking.music_db, "ducked_db": self.cfg.ducking.ducked_db,
                                   "envelope_points": len(plan.envelope), "looped": info.duration < timeline.duration})
                if design:
                    plan.music_cues = self._music_cues(design, (path, origin, info.duration, music_lufs),
                                                       voice_lufs, degradations)
                    music_info["cues"] = [c.to_dict() for c in plan.music_cues]
                log.info("Music '%s' (%s): %.1f LUFS, gain %+.1f dB, %d envelope points, %d cue(s)",
                         self.cfg.music, origin, music_lufs, plan.music_gain_db, len(plan.envelope),
                         len(plan.music_cues) or 1)
            except Exception as exc:
                degradations.append(f"music disabled: {type(exc).__name__}: {str(exc).splitlines()[0]}")
                log.error("Music unavailable, continuing without it: %s", exc)
                plan.music_path = None
                plan.music_cues = []

        if design:
            plan.ambience = self._ambience_cues(design, voice_lufs, timeline.duration, degradations)
            if plan.ambience:
                speech = [SpeechRegion(x.speech_start / sr, x.speech_end / sr) for x in timeline.slots]
                d = self.cfg.ducking
                plan.ambience_envelope = duck_points(
                    speech, timeline.duration, open_db=0.0, ducked_db=sd.ambience_ducked_db - sd.ambience_db,
                    attack=0.8, release=1.6, min_gap=d.min_gap, swell=False)

        if self.cfg.sfx_enabled:
            slots = {slot.scene_id: slot for slot in timeline.slots}
            for scene in scenes:
                for cue in scene.sfx:
                    event = self._sfx_event(scene, cue, slots[scene.id], sr, timeline.duration,
                                            voice_lufs, degradations)
                    if event:
                        plan.sfx.append(event)
            if design:
                plan.sfx += self._designed_sfx(design, voice_lufs, timeline.duration, degradations)
            if self.cfg.ducking.sfx_ducked_db < 0 and any(e.duck for e in plan.sfx):
                regions = [SpeechRegion(slot.speech_start / sr, slot.speech_end / sr) for slot in timeline.slots]
                plan.sfx_envelope = build_sfx_envelope(regions, timeline.duration, self.cfg.ducking)
            log.info("SFX: %d cue(s) placed (%d lowered %.0f dB under narration)", len(plan.sfx),
                     sum(e.duck for e in plan.sfx) if plan.sfx_envelope else 0, self.cfg.ducking.sfx_ducked_db)
        if design:
            log.info("Sound design: %d ambience/bed loop(s), %d designed effect(s), music cues: %s",
                     len(plan.ambience), sum(e.category != "script" for e in plan.sfx),
                     ", ".join(c.name for c in plan.music_cues) or "single bed")
        return plan, music_info, design

    def _asset(self, kind: str, name: str) -> tuple[Path, str, float]:
        path, origin = self.assets.resolve(kind, name)
        if path is None:
            raise FileNotFoundError(f"no {kind} named '{name}'")
        info = probe_audio(path)
        if info.duration <= 0.05:
            raise ValueError(f"{kind} '{name}' is empty")
        return path, origin, info.duration

    def _music_cues(self, design: SoundDesign, primary, voice_lufs, degradations) -> list[LoopCue]:
        cues = []
        for e in (x for x in design.events if x.kind == "music"):
            path, origin, length, lufs = primary
            if e.name != self.cfg.music:
                try:
                    path, origin, length = self._asset("music", e.name)
                    lufs = self._loudness(path)
                except Exception as exc:
                    degradations.append(f"music cue '{e.name}' unavailable ({str(exc).splitlines()[0]}); "
                                        f"kept '{self.cfg.music}'")
                    path, origin, length, lufs = primary
            offset = e.start % length if e.offset is None else e.offset
            cues.append(LoopCue(e.name, path, e.start, e.end, voice_lufs - lufs + e.gain_db, e.fade_in, e.fade_out,
                                offset, e.scene_id, origin, "music", e.reason))
        return cues

    def _ambience_cues(self, design: SoundDesign, voice_lufs, total, degradations) -> list[LoopCue]:
        sd = self.cfg.sound_design
        cues = []
        for e in (x for x in design.events if x.kind in ("ambience", "bed")):
            try:
                path, origin, length = self._asset("ambience" if e.kind == "ambience" else "sfx", e.name)
                if e.kind == "ambience":
                    gain = voice_lufs - self._loudness(path) + sd.ambience_db + e.gain_db
                else:
                    gain = e.gain_db + (voice_lufs - REFERENCE_VOICE_LUFS)
            except Exception as exc:
                degradations.append(f"[{e.scene_id}] {e.kind} '{e.name}' skipped: {str(exc).splitlines()[0]}")
                continue
            end, fade_out = e.end, e.fade_out
            defaults = self.assets.sfx_defaults(e.name)
            if e.kind == "bed" and not defaults.loop and end - e.start > length:   # one pass of a non-loop bed
                end = e.start + length
                fade_out = min(fade_out, length / 3)
            offset = e.start % length if e.offset is None else e.offset
            cues.append(LoopCue(e.name, path, e.start, min(end, total), gain, e.fade_in, fade_out, offset,
                                e.scene_id, origin, "ambience" if e.kind == "ambience" else "bed", e.reason))
        return cues

    def _designed_sfx(self, design: SoundDesign, voice_lufs, total, degradations) -> list[SfxEvent]:
        events = []
        for e in (x for x in design.events if x.kind == "sfx"):
            try:
                path, origin, length = self._asset("sfx", e.name)
            except Exception as exc:
                degradations.append(f"[{e.scene_id}] designed sfx '{e.name}' skipped: {str(exc).splitlines()[0]}")
                continue
            if e.start >= total or e.start + length <= 0:
                continue
            events.append(SfxEvent(e.name, path, e.start, e.gain_db + (voice_lufs - REFERENCE_VOICE_LUFS), length,
                                   e.scene_id, origin, e.duck, e.category, e.reason))
        return events

    def _design_report(self, scenes: list[Scene], design: SoundDesign | None, plan: MixPlan, mix_label: str) -> dict:
        """What the listener hears, per scene: the plan as actually mixed (after any fallback)."""
        if design is None:
            return {"enabled": False, "mix": mix_label, "scenes": {}}
        layers: dict[str, list[dict]] = {}
        for item in [*plan.music_cues, *plan.ambience, *plan.sfx]:
            layers.setdefault(item.scene_id, []).append(item.to_dict())
        out = {}
        for scene, info in zip(scenes, design.scenes):
            out[scene.id] = {**info, "events": sorted(layers.get(scene.id, []), key=lambda x: x["start"])}
        return {"enabled": True, "mix": mix_label, "music_supervised": design.music_supervised,
                "music_tracks": design.music_tracks, "ambience_cues": len(plan.ambience),
                "designed_effects": sum(e.category != "script" for e in plan.sfx), "scenes": out}

    def _sfx_event(self, scene, cue, slot, sr, total, voice_lufs, degradations) -> SfxEvent | None:
        try:
            path, origin = self.assets.resolve("sfx", cue.name)
            if path is None:
                raise FileNotFoundError(f"no sfx named '{cue.name}' in {self.assets.user_dir('sfx')}")
            info = probe_audio(path)
            if info.duration <= 0.01:
                raise ValueError("empty sfx file")
        except Exception as exc:
            degradations.append(f"[{scene.id}] sfx '{cue.name}' skipped: {str(exc).splitlines()[0]}")
            log.warning("[%s] sfx '%s' skipped: %s", scene.id, cue.name, exc)
            return None
        defaults = self.assets.sfx_defaults(cue.name)
        at = cue.at if cue.at is not None else defaults.at
        offset = cue.offset if cue.offset is not None else defaults.offset
        gain = (cue.gain_db if cue.gain_db is not None else defaults.gain_db) + (voice_lufs - REFERENCE_VOICE_LUFS)
        if at == "start":
            anchor = slot.speech_start / sr
        elif at == "end":
            anchor = slot.speech_end / sr
        elif at == "pause_mid":
            anchor = (slot.speech_end + slot.pause_end) / 2 / sr
        else:
            anchor = slot.speech_start / sr + float(at)
        when = anchor + offset
        if when >= total or when + info.duration <= 0:
            degradations.append(f"[{scene.id}] sfx '{cue.name}' falls outside the programme; skipped")
            return None
        duck = cue.duck if cue.duck is not None else defaults.duck
        return SfxEvent(cue.name, path, when, gain, info.duration, scene.id, origin, duck)

    def _mix_with_fallbacks(self, plan: MixPlan, master_path: Path, degradations: list[str]):
        attempts: list[tuple[str, MixPlan]] = [("full", plan)]
        script_sfx = [e for e in plan.sfx if e.category == "script"]
        if plan.ambience or plan.music_cues or len(script_sfx) != len(plan.sfx):
            attempts.append(("without_sound_design", replace(plan, ambience=[], music_cues=[], sfx=script_sfx)))
        if plan.music_path and plan.sfx:
            attempts += [("without_music", replace(plan, music_path=None, music_cues=[], ambience=[], sfx=script_sfx)),
                         ("without_sfx", replace(plan, sfx=[], ambience=[], music_cues=[]))]
        if plan.music_path or plan.sfx or plan.ambience:
            attempts.append(("voice_only", replace(plan, music_path=None, music_cues=[], ambience=[], sfx=[])))
        premix_path = self.work_dir / "premix.wav"
        for label, candidate in attempts:
            try:
                log.info("Mixing (%s): music=%s (%d cue(s)), %d ambience/bed loop(s), %d sfx", label,
                         bool(candidate.music_path), len(candidate.music_cues), len(candidate.ambience),
                         len(candidate.sfx))
                render_premix(candidate, self.cfg, premix_path, self.work_dir)
                result = master(premix_path, self.cfg, master_path, duration=candidate.duration)
                if label != "full":
                    degradations.append(f"master produced with fallback mix '{label}'")
                return label, result, candidate
            except PermissionError as exc:  # Windows: the file is open in a media player
                raise EngineError(f"Cannot write {master_path} ({exc}). Close any program "
                                  "that has it open and run again; finished work is checkpointed.") from exc
            except (FFmpegError, OSError) as exc:
                degradations.append(f"mix '{label}' failed: {str(exc).splitlines()[0]}")
                log.error("Mix '%s' failed: %s", label, exc)
        raise EngineError("Could not produce the master audio, even narration-only; see logs/errors.log")

    # ------------------------------------------------------------------ outputs
    def _timestamps(self, script: Script, timeline: Timeline, audios, timings, plan: MixPlan,
                    music_info: dict, master_stats: dict, aligner, narration: dict | None = None,
                    design_report: dict | None = None) -> dict:
        sr = timeline.sample_rate
        sfx_by_scene: dict[str, list[dict]] = {}
        for event in plan.sfx:
            sfx_by_scene.setdefault(event.scene_id, []).append(event.to_dict())
        scenes_out = []
        for i, (scene, slot) in enumerate(zip(script.scenes, timeline.slots)):
            offset = slot.clip_start / sr
            timing = timings[scene.id]
            words = [{**w, "start": round(w["start"] + offset, 3), "end": round(w["end"] + offset, 3)}
                     for w in timing.words]
            segment_start = 0.0 if i == 0 else slot.speech_start / sr
            segment_end = (timeline.slots[i + 1].speech_start / sr) if i + 1 < len(timeline.slots) else timeline.duration
            scenes_out.append({
                "id": scene.id,
                "index": i,
                "mood": scene.mood,
                "text": scene.text,
                "segment_start": round(segment_start, 6),
                "segment_end": round(segment_end, 6),
                "speech_start": round(slot.speech_start / sr, 3),
                "speech_end": round(slot.speech_end / sr, 3),
                "pause_after": slot.pause_after,   # the speaker's real pause with an external voiceover
                "pause_end": round(slot.pause_end / sr, 3),
                "timing_source": timing.source,
                "match_ratio": round(timing.match_ratio, 3),
                "transcript": timing.transcript,
                "voice": audios[scene.id].voice,
                "sfx": sfx_by_scene.get(scene.id, []),
                "sound_design": (design_report or {}).get("scenes", {}).get(scene.id),
                "words": words,
            })
        probe = master_stats.get("probe", {})
        fps = self.cfg.frame_align_fps
        video_frames = round(timeline.duration * float(video_rate(fps))) if fps else None
        return {
            "version": TIMESTAMPS_VERSION,
            "project": self.project_dir.name,
            "title": script.title,
            "generated_at": utc_now(),
            "audio": {
                "file": "master_audio.wav",
                "duration": round(timeline.duration, 6),
                "measured_duration": round(probe.get("duration", timeline.duration), 6),
                "samples": timeline.total_samples,
                "sample_rate": probe.get("sample_rate", self.cfg.master.sample_rate),
                "channels": probe.get("channels", self.cfg.master.channels),
                "frame_rate": self.cfg.frame_align_fps or None,
                "video_frames": video_frames,
            },
            "timing_engine": aligner.label if aligner else None,
            "narration": {k: (narration or {}).get(k) for k in ("source", "provider", "file", "scene_split")
                          if (narration or {}).get(k) is not None} or None,
            "music": {k: music_info.get(k) for k in ("name", "source") if k in music_info} or None,
            "scenes": scenes_out,
        }
