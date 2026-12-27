import unittest
from textaugment.eda import EDA


class OutputTestCase(unittest.TestCase):

    def setUp(self):
        self.t = EDA()

    def test_random_insertion_only_stopwords(self):
        for sentence in ["the", "i am", "it is what it is"]:
            with self.subTest(sentence=sentence):
                self.assertEqual(self.t.random_insertion(sentence, n=2), sentence)

    def test_random_insertion(self):
        sentence = "John is going to town"
        self.assertGreater(len(self.t.random_insertion(sentence).split()), len(sentence.split()))


if __name__ == '__main__':
    unittest.main()
