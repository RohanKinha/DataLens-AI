import unittest
from io import BytesIO

import pandas as pd

from modules.data_profiler import full_profile, load_dataset, profile_to_text


class UploadTests(unittest.TestCase):
    def load(self, name, content):
        stream = BytesIO(content)
        stream.name = name
        df = load_dataset(stream)
        self.assertEqual(stream.tell(), 0)
        profile = full_profile(df)
        self.assertTrue(profile_to_text(profile, df))
        return df

    def test_csv(self):
        df = self.load("sample.csv", b" name ,n\n Caf\xe9 ,1\nTea,2")
        self.assertEqual(df.name.iloc[0], "Caf\xe9")

    def test_excel(self):
        stream = BytesIO()
        with pd.ExcelWriter(stream, engine="openpyxl") as writer:
            pd.DataFrame({2024: [1, " Tea "]}).to_excel(writer, index=False)
            pd.DataFrame({"other": [5]}).to_excel(writer, sheet_name="Other", index=False)
        df = self.load("sample.XLSX", stream.getvalue())
        self.assertEqual(df["2024"].tolist(), [1, "Tea"])

    def test_records(self):
        df = self.load("sample.json", b'[{" name ":" Tea ","tags":["a"]},{" name ":"Tea","tags":["a"]}]')
        self.assertEqual(df.duplicated().sum(), 1)

    def test_columns(self):
        df = self.load("sample.json", b'{"n":[1,2],"name":[" A ","B"]}')
        self.assertEqual(df.name.tolist(), ["A", "B"])

    def test_invalid_uploads(self):
        for name, content in [("x.json", b"["), ("x.json", b"[]"), ("x.xlsx", b"bad"),
                              ("x.csv", b"name\n"), ("x.txt", b"abc")]:
            with self.subTest(name=name, content=content), self.assertRaises(ValueError):
                self.load(name, content)
