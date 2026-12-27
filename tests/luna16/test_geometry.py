import unittest

from luna16.geometry import VolumeGeometry


class VolumeGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.geometry = VolumeGeometry(
            dimensions=(5, 6, 7),
            spacing=(2.0, 3.0, 4.0),
            origin=(10.0, 20.0, 30.0),
            direction=(
                (0.0, -1.0, 0.0),
                (1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0),
            ),
        )

    def test_world_and_continuous_index_round_trip_with_full_transform(self) -> None:
        world = self.geometry.index_to_world((1.0, 2.0, 3.0))

        self.assertEqual(world, (4.0, 22.0, 42.0))
        recovered = self.geometry.world_to_continuous_index(world)
        for actual, expected in zip(recovered, (1.0, 2.0, 3.0)):
            self.assertAlmostEqual(actual, expected)

    def test_bounds_include_voxel_centres_at_last_index(self) -> None:
        self.assertTrue(self.geometry.contains_continuous_index((0.0, 0.0, 0.0)))
        self.assertTrue(self.geometry.contains_continuous_index((4.0, 5.0, 6.0)))
        self.assertFalse(self.geometry.contains_continuous_index((4.01, 5.0, 6.0)))
        self.assertFalse(self.geometry.contains_continuous_index((-0.01, 0.0, 0.0)))

    def test_singular_direction_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "invertible"):
            VolumeGeometry(
                dimensions=(1, 1, 1),
                spacing=(1.0, 1.0, 1.0),
                origin=(0.0, 0.0, 0.0),
                direction=(
                    (1.0, 0.0, 0.0),
                    (0.0, 0.0, 0.0),
                    (0.0, 0.0, 1.0),
                ),
            )


if __name__ == "__main__":
    unittest.main()
