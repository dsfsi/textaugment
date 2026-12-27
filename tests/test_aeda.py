import unittest
from textaugment.aeda import AEDA


class OutputTestCase(unittest.TestCase):

    def setUp(self):
        self.t = AEDA()

    def test_short_sentences(self):
        for sentence in ["Hello", "Great product"]:
            with self.subTest(sentence=sentence):
                output = self.t.punct_insertion(sentence).split()
                inserted = [word for word in output if word in self.t.punctuations]
                self.assertEqual(len(inserted), 1)
                self.assertEqual([word for word in output if word not in self.t.punctuations], sentence.split())

    def test_number_of_punctuations(self):
        sentence = "John is going to town with Mary and Peter"
        for _ in range(50):
            output = self.t.punct_insertion(sentence).split()
            inserted = [word for word in output if word in self.t.punctuations]
            self.assertTrue(1 <= len(inserted) <= 3)


if __name__ == '__main__':
    unittest.main()
