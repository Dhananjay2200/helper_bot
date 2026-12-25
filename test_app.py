import unittest

from streamlit.testing.v1 import AppTest


class AppTests(unittest.TestCase):
    def test_loads_and_answers(self):
        app = AppTest.from_file("app.py", default_timeout=30).run()
        self.assertFalse(app.exception)
        app.text_input[0].input("How much is the 300 Mbps plan?")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("899" in m.value for m in app.markdown))


if __name__ == "__main__":
    unittest.main()
