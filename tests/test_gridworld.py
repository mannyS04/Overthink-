import unittest

from gridworld import Environment, Feature, SIZE, START, Terrain, generate_map, neighbours


def survey(world):
    """Drive through every cell. Check overlap as well as every cell's contents."""
    while world.position != (0, 0):
        r, c = world.position
        world.move((r - 1, c) if r else (0, c - 1))
    memory = {}
    for r in range(SIZE):
        columns = range(SIZE) if r % 2 == 0 else reversed(range(SIZE))
        for c in columns:
            if world.position != (r, c):
                world.move((r, c))
            reading = world.camera()
            for cell, feature in reading.items():
                if memory.setdefault(cell, feature) != feature:
                    raise AssertionError("Camera changed a cell's original contents")
    return memory


class GeneratorTests(unittest.TestCase):
    def test_reproducible_complete_maps_and_traversal(self):
        signatures = []
        for seed in (0, 1, 2):
            first, second = generate_map(seed), generate_map(seed)
            self.assertEqual(first.terrain, second.terrain)
            observed = survey(first)
            self.assertEqual(observed, survey(second))
            self.assertEqual(len(observed), 625)
            self.assertNotEqual(observed[START], Feature.HAZARD)
            self.assertEqual(set(observed.values()), set(Feature))
            signatures.append((first.terrain, observed))
        self.assertNotEqual(signatures[0], signatures[1])

    def test_four_contiguous_regions(self):
        for seed in range(15):
            terrain = generate_map(seed).terrain
            self.assertEqual(len(terrain), 25)
            self.assertTrue(all(len(row) == 25 for row in terrain))
            for kind in Terrain:
                region = {(r, c) for r, row in enumerate(terrain)
                          for c, value in enumerate(row) if value == kind}
                self.assertTrue(region)
                found = {next(iter(region))}
                pending = list(found)
                while pending:
                    for other in neighbours(pending.pop()):
                        if other in region and other not in found:
                            found.add(other)
                            pending.append(other)
                self.assertEqual(found, region)

    def test_generated_samples_and_hazards_are_disjoint(self):
        # Inspect the generator's two placement sets at the simulator boundary.
        from unittest.mock import patch
        with patch("gridworld.Environment") as factory:
            for seed in range(15):
                generate_map(seed)
                terrain, hazards, samples = factory.call_args.args
                self.assertTrue(hazards.isdisjoint(samples))
                self.assertNotIn(START, hazards)

    def test_camera_is_local_and_exact(self):
        terrain = generate_map(1).terrain
        a = Environment(terrain, frozenset(), frozenset())
        b = Environment(terrain, frozenset({(12, 15)}), frozenset({(13, 14)}))
        initial = b.camera()
        footprint = {(r, c) for r in range(SIZE) for c in range(SIZE)
                     if abs(r - 12) + abs(c - 12) <= 2}
        self.assertEqual(set(initial), footprint)
        self.assertEqual(len(initial), 13)
        self.assertEqual(a.camera(), initial)
        for world in (a, b):
            world.move((12, 13))
        reading = b.camera()
        self.assertEqual(len(reading.keys() - initial.keys()), 5)
        self.assertEqual(reading[12, 15], Feature.HAZARD)
        self.assertEqual(reading[13, 14], Feature.SAMPLE)
        self.assertNotEqual(a.camera(), reading)

    def test_corner_footprint_and_illegal_moves(self):
        world = generate_map(9)
        survey(world)
        self.assertEqual(world.position, (24, 24))
        self.assertEqual(set(world.camera()), {(24, 24), (24, 23), (23, 24),
                                               (24, 22), (22, 24), (23, 23)})
        for invalid in ((24, 24), (25, 24), (23, 23)):
            with self.assertRaises(ValueError):
                world.move(invalid)
