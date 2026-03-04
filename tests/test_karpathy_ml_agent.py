import unittest

from karpathy_ml_agent import KarpathyMLAgent, format_posts

SAMPLE_XML = """<?xml version=\"1.0\" encoding=\"UTF-8\"?>
<rss version=\"2.0\">
  <channel>
    <item>
      <title>Building a tiny LLM from scratch</title>
      <link>https://twitter.com/karpathy/status/111</link>
      <pubDate>Mon, 04 Mar 2024 10:20:00 +0000</pubDate>
      <description>Discussing model training and transformer internals</description>
    </item>
    <item>
      <title>Weekend hike photos</title>
      <link>https://twitter.com/karpathy/status/112</link>
      <pubDate>Sun, 03 Mar 2024 10:20:00 +0000</pubDate>
      <description>Nature is beautiful</description>
    </item>
  </channel>
</rss>
"""


class KarpathyMLAgentTests(unittest.TestCase):
    def test_parse_and_filter_ml_posts(self):
        agent = KarpathyMLAgent()
        posts = agent.parse_posts(SAMPLE_XML)
        self.assertEqual(len(posts), 2)

        ml_posts = agent.filter_ml_posts(posts)
        self.assertEqual(len(ml_posts), 1)
        self.assertIn("LLM", ml_posts[0].title)

    def test_format_posts(self):
        agent = KarpathyMLAgent()
        ml_posts = agent.filter_ml_posts(agent.parse_posts(SAMPLE_XML))
        output = format_posts(ml_posts, limit=5)

        self.assertIn("1. Building a tiny LLM from scratch", output)
        self.assertIn("Link:", output)


if __name__ == "__main__":
    unittest.main()
