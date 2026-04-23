import unittest

from dora_book.providers import parse_xhsd_html


SAMPLE_HTML = """
<html>
  <head>
    <meta name="description" content="新华书店为您提供《测试书名》在线选购。">
  </head>
  <body>
    <div
      class="item-title"
      data-item="{&quot;name&quot;:&quot;测试书名&quot;,&quot;standardName&quot;:&quot;测试书名&quot;,&quot;extra&quot;:{&quot;author&quot;:&quot;某作者&quot;,&quot;publisherName&quot;:&quot;人民文学出版社&quot;,&quot;outer_category_name&quot;:&quot;中国现当代文学&quot;},&quot;otherAttributes&quot;:[{&quot;group&quot;:&quot;BASIC&quot;,&quot;otherAttributes&quot;:[{&quot;attrKey&quot;:&quot;作者&quot;,&quot;attrVal&quot;:&quot;某作者&quot;},{&quot;attrKey&quot;:&quot;出版社&quot;,&quot;attrVal&quot;:&quot;人民文学出版社&quot;},{&quot;attrKey&quot;:&quot;出版时间&quot;,&quot;attrVal&quot;:&quot;2026-01-01&quot;}]}]}">
    </div>
    <div class="spu-tab-item-detail" data-directory="null" data-detail="[{&quot;title&quot;:&quot;内容简介&quot;,&quot;content&quot;:&quot;&lt;p&gt;这是一本文学研究与小说写作相关的成人图书。&lt;/p&gt;&quot;}]"></div>
    <table class="attribute-tab">
      <tr>
        <td class="main-parameter">中图分类号</td>
        <td class="parameter-espercial">I247.5</td>
      </tr>
      <tr>
        <td class="main-parameter">CIP核字</td>
        <td class="parameter-espercial">2026ABC123</td>
      </tr>
    </table>
  </body>
</html>
"""


class ParseXhsdHtmlTest(unittest.TestCase):
    def test_parse_embedded_metadata(self) -> None:
        evidence = parse_xhsd_html(SAMPLE_HTML, "https://item.xhsd.com/items/1")
        self.assertEqual(evidence.title, "测试书名")
        self.assertEqual(evidence.authors, ["某作者"])
        self.assertEqual(evidence.publisher, "人民文学出版社")
        self.assertEqual(evidence.categories, ["中国现当代文学"])
        self.assertEqual(evidence.ctc_code, "I247.5")
        self.assertEqual(evidence.cip_code, "2026ABC123")
        self.assertIn("成人图书", evidence.summary or "")


if __name__ == "__main__":
    unittest.main()
