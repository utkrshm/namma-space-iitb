import importlib.util
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("export_object_pois.py")
spec = importlib.util.spec_from_file_location("export_object_pois", SCRIPT)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)


class ExportContractTests(unittest.TestCase):
    def test_matching_site_frame_is_accepted(self):
        transform = {"rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "origin": [1, 2, 3],
                     "metres_per_unit": 0.5364570745203922}
        module.assert_matching_frame(
            {"world_to_floor": transform, "metres_per_unit": transform["metres_per_unit"]},
            {"transforms": {"world_to_floor": transform}},
        )

    def test_rejects_3_39_scale_mismatch(self):
        site_transform = {"rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "origin": [1, 2, 3],
                          "metres_per_unit": 0.5364570745203922}
        grid = {"world_to_floor": site_transform, "metres_per_unit": 3.39}
        with self.assertRaisesRegex(ValueError, "scale does not match"):
            module.assert_matching_frame(grid, {"transforms": {"world_to_floor": site_transform}})

    def test_rejects_origin_mismatch(self):
        site_transform = {"rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "origin": [1, 2, 3],
                          "metres_per_unit": 0.5}
        grid_transform = {**site_transform, "origin": [1, 2, 3.01]}
        with self.assertRaisesRegex(ValueError, "origin does not match"):
            module.assert_matching_frame(
                {"world_to_floor": grid_transform, "metres_per_unit": 0.5},
                {"transforms": {"world_to_floor": site_transform}},
            )

    def test_site_room_id_is_preserved_when_polygon_matches_target_geometry(self):
        site_export = {"scene": "vyas-room-r2", "rooms": self.site_rooms()}
        target = {"rooms": [{"id": "room-x+0y+0", "polygon_m": self.site_rooms()[0]["polygon_m"]}]}
        self.assertEqual(module.assert_site_rooms_match_target(site_export, target)[0]["id"], "Room A")

    def test_rejects_site_room_polygon_from_another_geometry(self):
        site_rooms = self.site_rooms()
        target = {"rooms": [{"id": "room-x+0y+0", "polygon_m": [[20, 20], [21, 20], [21, 21]]}]}
        with self.assertRaisesRegex(ValueError, "polygon differs"):
            module.assert_site_rooms_match_target({"scene": "vyas-room-r2", "rooms": site_rooms}, target)

    def setUp(self):
        self.bundle = {
            "pois": [{
                "id": "object-1", "kind": "object", "label": "chair", "confidence": 0.9, "room": "room-x+0y+0",
                "centre_m": [1.0, 2.0, 0.5], "box": {"centre_m": [1.0, 2.0, 0.5], "size_m": [1, 1, 1]},
                "view": {"position_m": [1, 1, 1], "position_world": [9, 9, 9], "look_at_m": [1, 2, 0.5]},
                "thumbnail": "thumbs/chair.jpg", "route_from_start": {"found": True},
            }],
            "rooms": [{"id": "room-1", "label": "Room", "aliases": [], "confidence": 0.8,
                       "polygon_m": [[0, 0], [1, 0], [1, 1]], "area_m2": 0.5, "centre_m": [0.5, 0.5],
                       "standing_point": {"xy_m": [0.5, 0.5], "distance_m": 0, "source": "grid"},
                       "route_from_start": {"found": True}, "pois": []}],
            "search": {"docs": []},
            "frame": {"world_to_floor": {"rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                                               "origin": [1, 2, 3]}, "metres_per_unit": 0.5},
            "provenance": {"source": "generated"},
        }

    def test_preserves_real_objects_and_exports_site_fields(self):
        site_rooms = self.site_rooms()
        result = module.export_contract(self.bundle, site_rooms)
        self.assertEqual(result["version"], 1)
        self.assertEqual(result["exported_by"], "gausswalk")
        self.assertEqual(result["scene"], "vyas-room-r2")
        poi = result["pois"][0]
        self.assertEqual(set(poi), {"id", "label", "category", "aliases", "hints", "kind", "confidence",
                                    "room", "centre_m", "box", "standing_point", "view", "thumbnail", "route_from_start"})
        self.assertEqual(poi["thumbnail"], "thumbs/chair.jpg")
        self.assertEqual(poi["view"], {"position_m": [1, 1, 1], "look_at_m": [1, 2, 0.5]})
        self.assertEqual(poi["room"], "Room A")
        self.assertEqual(result["rooms"][0]["id"], "Room A")
        self.assertEqual(result["rooms"][0]["pois"], ["object-1"])
        self.assertEqual(result["rooms"][0]["standing_point"], {"xy_m": [0.5, 0.5]})
        self.assertEqual(result["frame"]["world_to_floor"], self.bundle["frame"]["world_to_floor"])
        self.assertEqual(result["frame"]["scale"], 0.5)
        self.assertEqual(result["manual"], {"version": 1, "rename": [], "delete": [], "add": [], "rooms": []})

    def test_object_outside_target_rooms_has_null_room(self):
        self.bundle["pois"][0]["centre_m"] = [4.0, 4.0, 0.5]
        result = module.export_contract(self.bundle, self.site_rooms())
        self.assertIsNone(result["pois"][0]["room"])
        self.assertEqual(result["rooms"][0]["pois"], [])

    def test_rejects_stale_room_lists_or_search_associations(self):
        result = module.export_contract(self.bundle, self.site_rooms())
        result["rooms"][0]["pois"] = []
        result["search"]["docs"] = [
            {"id": "object-1", "type": "poi", "room": "room-x+0y+0"},
            {"id": "Room A", "type": "room", "room": "Room A"},
        ]
        with self.assertRaisesRegex(ValueError, "POI list"):
            module.assert_consistent_export(result)

        result = module.export_contract(self.bundle, self.site_rooms())
        result["search"]["docs"] = [
            {"id": "object-1", "type": "poi", "room": "room-x+0y+0"},
            {"id": "Room A", "type": "room", "room": "Room A"},
        ]
        with self.assertRaisesRegex(ValueError, "stale room association"):
            module.assert_consistent_export(result)

    def site_rooms(self):
        return [{"id": "Room A", "label": "Room A", "aliases": [], "confidence": 0.8,
                 "polygon_m": [[0, 0], [2, 0], [2, 3], [0, 3]], "area_m2": 6.0,
                 "centre_m": [1, 1.5], "standing_point": {"xy_m": [0.5, 0.5]},
                 "route_from_start": {"found": True}, "pois": []}]

    def test_rejects_empty_object_output(self):
        self.bundle["pois"] = []
        with self.assertRaisesRegex(ValueError, "no object POIs"):
            module.export_contract(self.bundle, self.site_rooms())

    def test_rejects_non_object_records(self):
        self.bundle["pois"][0]["kind"] = "manual"
        with self.assertRaisesRegex(ValueError, "non-object"):
            module.export_contract(self.bundle, self.site_rooms())

    def test_rejects_missing_transform(self):
        del self.bundle["frame"]
        with self.assertRaisesRegex(ValueError, "world_to_floor"):
            module.export_contract(self.bundle, self.site_rooms())


if __name__ == "__main__":
    unittest.main()
