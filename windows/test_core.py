"""Offline checks for the model-independent parts of BioVision."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageOps
import torch

import animal_broad
import animal_species
import desktop_ui
import prepare_assets
import smoke_test
import plant_views
import species_catalog
import sqlite3


class CoreTests(unittest.TestCase):
    def test_project_artwork(self):
        from PIL import Image
        root = Path(__file__).parent
        with Image.open(root / "BioVision_logo.png") as source:
            self.assertEqual(source.mode, "RGBA")
            self.assertEqual(source.size, (1254, 1254))
        with Image.open(root / "BioVision.ico") as ico:
            sizes = {(n, n) for n in (16, 24, 32, 48, 64, 128, 256)}
            self.assertEqual(ico.ico.sizes(), sizes)
            for dim in sizes:
                frame = ico.ico.getimage(dim).convert("RGBA")
                far = dim[0] - 1
                for pt in ((0, 0), (0, far), (far, 0), (far, far)):
                    self.assertEqual(frame.getpixel(pt)[3], 0)

    def test_canvas_normalizes_both_polarities(self):
        normal = desktop_ui.normalize_imported_ink(smoke_test.seven())
        inverse = desktop_ui.normalize_imported_ink(ImageOps.invert(smoke_test.seven()))
        self.assertEqual(normal.size, (64, 64))
        self.assertEqual(normal.tobytes(), inverse.tobytes())
        self.assertIsNotNone(normal.getbbox())

    def test_windows_modes(self):
        self.assertEqual(
            [entry[0] for entry in desktop_ui.MODES],
            ["species", "plant", "broad", "plant_broad", "sketch"],
        )
        self.assertEqual(set(desktop_ui.PHOTO_MODES), {"species", "plant", "broad", "plant_broad"})

    def test_plant_uses_unfiltered_probabilities(self):
        entries = [
            {"group": "Plant", "scientific": "A b", "chinese": "", "common": "flower"},
            {"group": "Bird"}, {"group": "Fungus"},
        ]
        with patch.object(animal_species, "categories", return_value=entries):
            label, value = animal_species.classify_plant(torch.tensor([0.55, 0.30, 0.15]))
            self.assertIn("A b", label)
            self.assertAlmostEqual(value, 0.55)
            for row in ([0.4, 0.6, 0], [0.1, 0.1, 0.8]):
                label, _ = animal_species.classify_plant(torch.tensor(row))
                self.assertIn("暂未", label)

    def test_plant_respects_original_eva_indices(self):
        # The in-memory fixture also runs in a checkout without downloaded assets.
        positions = (231, 6824, 5728, 5802)
        names = ("Leptura quadrifasciata", "Helianthus annuus",
                 "Tremella mesenterica", "Monstera deliciosa")
        groups = ("Insect", "Plant", "Fungus", "Plant")
        entries = [{"group": "unused"}] * 10000
        for i, name, group in zip(positions, names, groups, strict=True):
            entries[i] = dict(index=i, scientific=name, group=group, common=name, chinese="")
        if animal_species.CONFIG.is_file():
            entries = animal_species.categories()
            self.assertEqual(animal_species.plant_count(), 4271)
            self.assertEqual(animal_species.original_animal_count(), 5388)
            self.assertEqual(sum(x["group"] == "Fungus" for x in entries), 341)
            for i, name, group in zip(positions, names, groups, strict=True):
                self.assertEqual((entries[i]["index"], entries[i]["scientific"], entries[i]["group"]),
                                 (i, name, group))
        with patch.object(animal_species, "categories", return_value=entries):
            p = torch.zeros(10000)
            for row in ((.91, .04, .03, .02), (.03, .04, .91, .02)):
                p[list(positions)] = torch.tensor(row)
                label, confidence = animal_species.classify_plant(p)
                self.assertIn("暂未", label)
                self.assertEqual(confidence, 0.0)
            p[list(positions)] = torch.tensor([.04, .91, .03, .02])
            self.assertEqual(p.argmax().item(), 6824)
            label, confidence = animal_species.classify_plant(p)
            self.assertEqual(label, animal_species.display_label(entries[6824]))
            self.assertIn("Helianthus annuus", label)
            self.assertAlmostEqual(confidence, .91)

    def test_extra_views_only_when_needed(self):
        original = torch.tensor([[0.95, 0.05], [0.60, 0.40]])
        with patch.object(animal_species, "predict_batch", return_value=torch.tensor([[0.3, 0.7]])) as predict:
            images = [smoke_test.seven(), smoke_test.seven()]
            result = plant_views.combine_views(images, original, ("full", "zoom"))
            self.assertEqual(predict.call_count, 2)
            self.assertTrue(all(len(call.args[0]) == 1 for call in predict.call_args_list))
            torch.testing.assert_close(result, torch.tensor([[0.95, 0.05], [0.40, 0.60]]))
            torch.testing.assert_close(original[1], torch.tensor([0.60, 0.40]))

    def test_cross_kingdom_homonyms(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "catalog.sqlite"
            con = sqlite3.connect(path)
            con.executescript("""
                PRAGMA user_version=2;
                CREATE TABLE entries(scientific,english,chinese,taxonomy,modes,search_text);
                INSERT INTO entries VALUES ('Chloris chloris','Greenfinch','','Bird',3,'chloris chloris');
                INSERT INTO entries VALUES ('Chloris chloris','','','Plant',32,'chloris chloris');
            """)
            con.close()
            catalog = species_catalog.Catalog(path)
            try:
                _, _, rows = catalog.search("CHLORIS", kingdom=species_catalog.KINGDOMS["植物"])
                self.assertEqual([row[3] for row in rows], ["Plant"])
                count, _, _ = catalog.search(
                    "chloris", mode=species_catalog.FILTERS["精细分类"],
                    kingdom=species_catalog.KINGDOMS["植物"],
                )
                self.assertEqual(count, 0)
            finally:
                catalog.close()

    def test_network_guard(self):
        from BioVision import offline_only
        for event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
            with self.assertRaises(PermissionError):
                offline_only(event, ())

    def test_base_model_without_supplement(self):
        with TemporaryDirectory() as folder, patch.object(animal_broad, "DATA", Path(folder)):
            self.assertEqual(animal_broad.extra_names(), [])
            expected = ("sample", 0.74)
            with patch.object(animal_species, "predict_legacy_species", return_value=expected):
                self.assertEqual(animal_species.predict_species(smoke_test.seven()), expected)

    def test_filter_preserves_source_indices(self):
        def record(kingdom, name):
            return [[kingdom, "", "", "", "", "Genus", name], ""]

        data = [
            record("Plantae", "one"), record("Animalia", "sp"), record("Animalia", "two"),
            record("Animalia", "two"), record("Animalia", "three"),
        ]
        actual = [(i, row[0]) for i, row in prepare_assets.animal_rows(data)]
        self.assertEqual(actual, [(2, "Genus two"), (4, "Genus three")])

    def test_chunked_retrieval_returns_cosines(self):
        # The best candidate falls outside the first 16,384-row chunk.
        index = np.zeros((16386, 2), dtype=np.float32)
        index[:, 0] = -1
        index[20] = (0.6, 0.8)
        index[16385] = (1, 0)
        with patch.object(animal_broad, "_index", return_value=index), patch.object(
            torch.cuda, "is_available", return_value=False
        ):
            ids, values = animal_broad.score(torch.tensor([[1.0, 0.0]]), topk=3)
        self.assertEqual(ids[0, :2].tolist(), [16385, 20])
        torch.testing.assert_close(values[0], torch.tensor([1.0, 0.6, -1.0]))

    def test_verification_never_overwrites_unknown_weights(self):
        with TemporaryDirectory() as folder, patch.object(prepare_assets.requests, "get") as request:
            target = Path(folder) / "fixture.bin"
            target.write_bytes(b"local")
            with self.assertRaises(ValueError):
                prepare_assets.fetch("unused", target, "0" * 64)
            self.assertEqual(target.read_bytes(), b"local")
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
