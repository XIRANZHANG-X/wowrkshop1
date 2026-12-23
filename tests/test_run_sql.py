import unittest

from src.run_sql import split_queries


class SplitQueriesTest(unittest.TestCase):
    def test_title_is_the_comment_line_marked_with_hash(self):
        text = "-- # 每天的曝光\nSELECT 1;\n-- # 分页面\nSELECT 2;\n"
        self.assertEqual([title for title, _ in split_queries(text)], ["每天的曝光", "分页面"])

    def test_ordinary_comments_stay_with_their_query(self):
        text = "-- # 标题\n-- 说明：只看随机曝光\nSELECT 1;"
        (_, sql), = split_queries(text)
        self.assertIn("SELECT 1", sql)
        self.assertIn("说明", sql)

    def test_a_block_without_sql_is_skipped(self):
        text = "-- # 还没写的练习\n-- 在这里写你的 SQL\n"
        self.assertEqual(split_queries(text), [])

    def test_semicolon_inside_a_comment_does_not_cut_the_query(self):
        text = "-- # 标题\nSELECT 1 -- 注意; 这里有分号\nFROM events;"
        (_, sql), = split_queries(text)
        self.assertIn("FROM events", sql)


if __name__ == "__main__":
    unittest.main()
