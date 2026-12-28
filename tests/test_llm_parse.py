import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from studio import config, dimensions  # noqa: E402
from studio.llm import parse  # noqa: E402


class DimensionTests(unittest.TestCase):
    def test_normalize_sums_to_100(self):
        for weights in ({"outburst": 44, "angry": 26, "amused": 2}, {"calm": 1}, {"angry": 33.3, "annoyed": 33.3, "disdain": 33.3},
                        {"angry": -5, "calm": 10}, {}):
            out = dimensions.normalize_100(weights)
            self.assertEqual(sum(out.values()), 100)
            self.assertTrue(all(isinstance(v, int) and v >= 0 for v in out.values()))
            self.assertEqual(set(out), set(dimensions.DIM_IDS))

    def test_all_zero_falls_back_to_calm(self):
        self.assertEqual(dimensions.normalize_100({})["calm"], 100)

    def test_aliases_map_labels(self):
        self.assertEqual(dimensions.ALIASES["嫌弃"], "disdain")
        self.assertEqual(dimensions.ALIASES["Outburst".lower()], "outburst")
        self.assertEqual(dimensions.ALIASES["恐惧"], "fear")
        self.assertEqual(dimensions.ALIASES["惊喜"], "delight")
        self.assertEqual(dimensions.ALIASES["难过"], "sad")
        self.assertEqual(dimensions.ALIASES["紧张"], "tense")
        self.assertEqual(dimensions.ALIASES["好笑"], "amused")
        self.assertEqual(dimensions.ALIASES["玩味"], "amused")
        self.assertEqual(dimensions.ALIASES["爆发"], "outburst")
        self.assertEqual(dimensions.ALIASES["暴怒"], "outburst")
        self.assertEqual(dimensions.ALIASES["燃爆"], "hype")
        self.assertEqual(dimensions.ALIASES["佩服"], "admire")
        self.assertEqual(dimensions.ALIASES["得意"], "proud")
        self.assertEqual(dimensions.ALIASES["感动"], "moved")
        self.assertEqual(dimensions.ALIASES["尴尬"], "embarrassed")
        self.assertEqual(dimensions.ALIASES["释然"], "relieved")
        self.assertEqual(len(dimensions.DIMENSIONS), 22)
        self.assertGreater(dimensions.DIM_MAP["hype"]["valence"], 0.7)
        self.assertLess(dimensions.DIM_MAP["outburst"]["valence"], -0.7)

    def test_group_labels_come_from_groups(self):
        self.assertTrue(all(d["groupLabel"] == next(g["label"] for g in dimensions.GROUPS if g["id"] == d["group"]) for d in dimensions.DIMENSIONS))
        self.assertEqual(next(d for d in dimensions.DIMENSIONS if d["id"] == "skeptical")["groupLabel"], "紧张")
        self.assertEqual(next(d for d in dimensions.DIMENSIONS if d["id"] == "fear")["groupLabel"], "紧张")
        self.assertEqual(next(d for d in dimensions.DIMENSIONS if d["id"] == "delight")["groupLabel"], "惊讶")


class ExtractJsonTests(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(parse.extract_json('{"a": 1}'), {"a": 1})

    def test_fenced(self):
        self.assertEqual(parse.extract_json('```json\n{"a": [1, 2]}\n```'), {"a": [1, 2]})

    def test_prose_around(self):
        self.assertEqual(parse.extract_json('好的，结果如下：\n{"a": {"b": "c"}}\n希望有帮助'), {"a": {"b": "c"}})

    def test_trailing_commas(self):
        self.assertEqual(parse.extract_json('{"a": 1, "b": [1, 2,],}'), {"a": 1, "b": [1, 2]})

    def test_garbage(self):
        self.assertIsNone(parse.extract_json("no json here"))
        self.assertIsNone(parse.extract_json(""))
        self.assertIsNone(parse.extract_json(None))


class WeightsTests(unittest.TestCase):
    def test_dict_by_id_and_label(self):
        w = parse.weights_from({"outburst": 40, "爆发": 10, "bogus": 30, "calm": -5})
        self.assertEqual(w, {"outburst": 50.0})

    def test_list_form(self):
        w = parse.weights_from([{"label": "嫌弃", "weight": 60}, {"id": "calm", "value": 40}])
        self.assertEqual(w, {"disdain": 60.0, "calm": 40.0})

    def test_parse_keyframe_normalises(self):
        kf = parse.parse_keyframe({"quote": "水太多了", "weights": {"annoyed": 60, "angry": "40"}, "drama": 250, "comment": "x" * 200})
        self.assertEqual(sum(kf["scores"].values()), 100)
        self.assertEqual(kf["drama"], 100)
        self.assertLessEqual(len(kf["comment"]), 60)
        self.assertEqual(kf["quote"], "水太多了")

    def test_parse_keyframe_defaults_and_none(self):
        kf = parse.parse_keyframe({"weights": {"calm": 100}})
        self.assertEqual(kf["quote"], "（无台词）")
        self.assertEqual(kf["face"], "—")
        self.assertIsNone(parse.parse_keyframe({"weights": {}}))
        self.assertIsNone(parse.parse_keyframe("not a dict"))


class GlobalTests(unittest.TestCase):
    def test_chapters_validated(self):
        faces = {"duration": 40.0, "outro_start": 36.0}
        g = parse.parse_global({"title": "标题", "chapters": [
            {"t": 5, "label": "中段"}, {"t": 99, "label": "超界"}, {"t": 5.3, "label": "太近"}, {"t": "x", "label": "坏"},
            {"t": 12, "label": ""}]}, faces)
        self.assertEqual([c["label"] for c in g["chapters"]], ["中段", "超界"])
        self.assertEqual(g["chapters"][0]["t"], 0.0)
        self.assertEqual(g["chapters"][1]["t"], 36.0)
        self.assertEqual(g["stage_labels"]["cut"], "切镜转场")
        self.assertEqual(g["title"], "标题")

    def test_placeholders_stripped(self):
        faces = {"duration": 40.0, "outro_start": 36.0}
        g = parse.parse_global(
            {"title": "T", "author": "未知", "stage_labels": {"cut": "无", "freeze": "N/A", "outro": "暂无"}},
            faces,
        )
        self.assertEqual(g["author"], "")
        self.assertEqual(g["stage_labels"]["cut"], "切镜转场")
        self.assertEqual(g["stage_labels"]["freeze"], "画面定格")
        self.assertEqual(g["stage_labels"]["outro"], "片尾页 · 已暂停采样")

    def test_asr_hallucination_filter(self):
        from studio import asr
        segs = [
            {"start": 0.0, "end": 2.0, "text": "请不吝点赞订阅转发打赏打赏", "words": [{"prob": 0.01}, {"prob": 0.5}], "no_speech_prob": 0.1},
            {"start": 2.0, "end": 4.0, "text": "你好世界", "words": [{"prob": 0.9}, {"prob": 0.95}], "no_speech_prob": 0.05},
            {"start": 4.0, "end": 6.0, "text": "胡言乱语测试", "words": [{"prob": 0.1}, {"prob": 0.15}, {"prob": 0.2}], "no_speech_prob": 0.4},
        ]
        kept = asr.filter_hallucinations(segs)
        self.assertEqual([s["text"] for s in kept], ["你好世界"])

    def test_percent_string_weights(self):
        out = parse.weights_from({"恐惧": "40%", "惊喜": "60%"})
        self.assertEqual(out, {"fear": 40.0, "delight": 60.0})

    def test_none_input(self):
        g = parse.parse_global(None, {"duration": 10, "outro_start": 10})
        self.assertEqual(g["chapters"], [])


class SmoothTests(unittest.TestCase):
    def test_smooth_keeps_sum_and_edges(self):
        a = dimensions.normalize_100({"angry": 80, "calm": 20})
        b = dimensions.normalize_100({"calm": 80, "angry": 20})
        c = dimensions.normalize_100({"shock": 100})
        out = parse.smooth_scores([a, b, c], 1)
        self.assertEqual(out[0], a)
        self.assertEqual(out[2], c)
        self.assertEqual(sum(out[1].values()), 100)
        self.assertGreater(out[1]["angry"], b["angry"] - 5)
        self.assertEqual(parse.smooth_scores([a, None, c], 1)[1], None)

    def test_smooth_respects_cuts_gaps_and_mask(self):
        tense = dimensions.normalize_100({"tense": 65, "focused": 35})
        amused = dimensions.normalize_100({"amused": 60, "delight": 40})
        calm = dimensions.normalize_100({"calm": 100})
        # Cut right after index 1: must NOT smear calm/tense into amused highlight.
        out = parse.smooth_scores([tense, amused, tense], 1, times=[1.0, 2.0, 3.0], cuts=[2.5])
        self.assertEqual(out[1], amused)
        # Gap > max_gap: must NOT smooth.
        out_gap = parse.smooth_scores([tense, amused, calm], 1, times=[1.0, 2.0, 12.0], cuts=[])
        self.assertEqual(out_gap[1], amused)
        # Masked low-confidence/outro neighbour: must NOT drag highlight down.
        out_mask = parse.smooth_scores([amused, amused, calm], 1, times=[1.0, 2.0, 3.0], cuts=[], mask=[True, True, False])
        self.assertEqual(out_mask[1], amused)
        # Same shot, close, all valid: smooths gently.
        out_ok = parse.smooth_scores([calm, amused, calm], 1, times=[1.0, 2.0, 3.0], cuts=[])
        self.assertGreater(out_ok[1]["calm"], 0)
        self.assertEqual(sum(out_ok[1].values()), 100)


class EmotionDataTests(unittest.TestCase):
    def test_benchmark_file_still_valid(self):
        """The hand-authored reference must keep satisfying the deck's contract."""
        path = config.ROOT / "work" / "emotion_data.json"
        if not path.exists():
            self.skipTest("reference file not present")
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(len(data["dimensions"]), 12)
        for kf in data["keyframes"]:
            self.assertEqual(sum(kf["scores"].values()), 100, kf["t"])
        self.assertEqual(data["chapters"][0]["t"], 0.0)


if __name__ == "__main__":
    unittest.main()
