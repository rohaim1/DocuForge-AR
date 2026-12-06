from docuforge.audio.alignment import (
    RecognizedWord, align_to_script, estimate_words, normalize_token, tokenize_script,
)


def test_normalize_arabic():
    assert normalize_token("وُلِدَ") == "ولد"
    assert normalize_token("أَسطورة.") == normalize_token("اسطوره")
    assert normalize_token("الإسكندرية،") == "الاسكندريه"
    assert normalize_token("٢٠٢٤") == "2024"
    assert normalize_token("…") == ""


def test_tokenize_glues_punctuation():
    assert tokenize_script("لكنّ الحريق جاء … والتهمت") == ["لكنّ", "الحريق", "جاء …", "والتهمت"]


def _rec(words, start=0.0, step=0.5):
    return [RecognizedWord(w, start + i * step, start + i * step + 0.4, 0.9) for i, w in enumerate(words)]


def test_exact_match_uses_whisper_times():
    tokens = ["قبل", "أكثر", "من", "ألفي", "عام"]
    words, ratio = align_to_script(tokens, _rec(["قبل", "اكثر", "من", "الفي", "عام"]), 0.0, 3.0)
    assert ratio == 1.0
    assert [w.source for w in words] == ["matched"] * 5
    assert words[1].start == 0.5 and words[1].word == "أكثر"   # script spelling is kept


def test_missed_first_word_is_interpolated():
    tokens = ["لكنّ", "الحرائق", "والحروب", "توالت"]
    rec = _rec(["الحرائق", "والحروب", "توالت"], start=0.6)
    words, ratio = align_to_script(tokens, rec, 0.05, 2.2)
    assert words[0].source == "interpolated"
    assert 0.05 <= words[0].start < words[0].end <= words[1].start + 1e-9
    assert ratio == 0.75


def test_different_segmentation_is_distributed():
    tokens = ["مكتبة", "الإسكندرية", "الجديدة"]
    rec = [RecognizedWord("مكتبةالإسكندرية", 0.0, 1.0), RecognizedWord("الجديدة", 1.1, 1.6)]
    words, _ = align_to_script(tokens, rec, 0.0, 2.0)
    assert words[0].source == words[1].source == "distributed"
    assert words[2].source == "matched"
    assert words[0].end <= words[1].start + 1e-9


def test_starts_are_monotonic_and_clamped():
    tokens = ["a1", "b2", "c3"]
    rec = [RecognizedWord("a1", 0.5, 0.9), RecognizedWord("b2", 0.4, 0.8), RecognizedWord("c3", 5.0, 6.0)]
    words, _ = align_to_script(tokens, rec, 0.0, 2.0)
    starts = [w.start for w in words]
    assert starts == sorted(starts)
    assert all(0.0 <= w.start <= w.end <= 2.0 for w in words)


def test_estimate_covers_span_proportionally():
    words = estimate_words(["ab", "abcd"], 1.0, 4.0)
    assert words[0].start == 1.0 and abs(words[-1].end - 4.0) < 1e-9
    assert abs((words[1].end - words[1].start) - 2 * (words[0].end - words[0].start)) < 1e-9
    assert align_to_script(["x"], [], 0.0, 1.0)[0][0].source == "estimated"
