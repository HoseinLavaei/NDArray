"""
Unit tests for the NDArray class.

Run from the project root with:
    pytest -v
"""

import unittest

from ndarray import NDArray


class TestConstruction(unittest.TestCase):

    def test_shape_ndim_and_size(self):
        arr = NDArray((2, 3, 4))
        self.assertEqual(arr.shape, (2, 3, 4))
        self.assertEqual(arr.ndim, 3)
        self.assertEqual(arr.size, 24)

    def test_list_shape_is_accepted(self):
        arr = NDArray([3, 5])
        self.assertEqual(arr.shape, (3, 5))

    def test_default_fill_value_is_zero(self):
        arr = NDArray((2, 2))
        for i in range(2):
            for j in range(2):
                self.assertEqual(arr.read((i, j)), 0)

    def test_custom_fill_value(self):
        arr = NDArray((2, 2), fill_value="x")
        self.assertEqual(arr.read((1, 1)), "x")

    def test_row_major_strides(self):
        self.assertEqual(NDArray((2, 3, 4)).strides, (12, 4, 1))
        self.assertEqual(NDArray((3, 5)).strides, (5, 1))
        self.assertEqual(NDArray((7,)).strides, (1,))

    def test_invalid_shape_type(self):
        for bad in (5, "23", None, 3.0, {2: 3}):
            with self.subTest(shape=bad):
                with self.assertRaises(TypeError):
                    NDArray(bad)

    def test_empty_shape_raises_value_error(self):
        with self.assertRaises(ValueError):
            NDArray(())
        with self.assertRaises(ValueError):
            NDArray([])

    def test_non_positive_dimension_raises_value_error(self):
        for bad in ((0, 3), (3, -1), (-2,)):
            with self.subTest(shape=bad):
                with self.assertRaises(ValueError):
                    NDArray(bad)

    def test_non_int_dimension_raises_type_error(self):
        for bad in ((2.0, 3), ("2", 3), (True, 3), (None,)):
            with self.subTest(shape=bad):
                with self.assertRaises(TypeError):
                    NDArray(bad)


class TestOffsetCalculation(unittest.TestCase):

    def test_offset_1d(self):
        arr = NDArray((10,))
        self.assertEqual(arr.get_offset((0,)), 0)
        self.assertEqual(arr.get_offset((7,)), 7)
        self.assertEqual(arr.get_offset(7), 7)   # bare int shorthand

    def test_offset_2d(self):
        arr = NDArray((3, 4))
        self.assertEqual(arr.get_offset((0, 0)), 0)
        self.assertEqual(arr.get_offset((0, 3)), 3)
        self.assertEqual(arr.get_offset((1, 0)), 4)
        self.assertEqual(arr.get_offset((1, 2)), 6)   # 1*4 + 2*1
        self.assertEqual(arr.get_offset((2, 3)), 11)  # last element

    def test_offset_3d(self):
        arr = NDArray((2, 3, 4))
        self.assertEqual(arr.get_offset((1, 2, 3)), 23)  # 1*12 + 2*4 + 3*1
        self.assertEqual(arr.get_offset((0, 1, 0)), 4)
        self.assertEqual(arr.get_offset((1, 0, 0)), 12)

    def test_offsets_cover_every_slot_exactly_once(self):
        shape = (2, 3, 4)
        arr = NDArray(shape)
        seen = set()
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    seen.add(arr.get_offset((i, j, k)))
        self.assertEqual(seen, set(range(arr.size)))

    def test_address_of(self):
        arr = NDArray((2, 3, 4))
        # offset 23, element size 4, base 1000 -> 1000 + 23*4 = 1092
        self.assertEqual(
            arr.address_of((1, 2, 3), base_address=1000, element_size=4), 1092
        )

    def test_address_defaults(self):
        arr = NDArray((5,))
        self.assertEqual(arr.address_of((3,)), 3)

    def test_address_of_invalid_parameters(self):
        arr = NDArray((5,))
        with self.assertRaises(TypeError):
            arr.address_of((1,), base_address="0")
        with self.assertRaises(ValueError):
            arr.address_of((1,), base_address=-1)
        with self.assertRaises(TypeError):
            arr.address_of((1,), element_size=2.5)
        with self.assertRaises(ValueError):
            arr.address_of((1,), element_size=0)


class TestAssignAndRead(unittest.TestCase):

    def test_assign_then_read_1d(self):
        arr = NDArray((4,))
        arr.assign((2,), "hello")
        self.assertEqual(arr.read((2,)), "hello")

    def test_assign_then_read_2d(self):
        arr = NDArray((3, 3))
        arr.assign((1, 1), 42)
        self.assertEqual(arr.read((1, 1)), 42)

    def test_assign_then_read_3d(self):
        arr = NDArray((2, 3, 4))
        arr.assign((1, 2, 3), 99)
        self.assertEqual(arr.read((1, 2, 3)), 99)

    def test_write_every_element_and_read_back(self):
        shape = (2, 3, 4)
        arr = NDArray(shape)
        expected = {}
        counter = 0
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    arr.assign((i, j, k), counter)
                    expected[(i, j, k)] = counter
                    counter += 1
        for idx, value in expected.items():
            with self.subTest(index=idx):
                self.assertEqual(arr.read(idx), value)

    def test_assign_does_not_affect_other_elements(self):
        arr = NDArray((3, 3), fill_value=0)
        arr.assign((1, 1), 5)
        for i in range(3):
            for j in range(3):
                if (i, j) != (1, 1):
                    self.assertEqual(arr.read((i, j)), 0)

    def test_overwrite_value(self):
        arr = NDArray((2, 2))
        arr.assign((0, 1), 1)
        arr.assign((0, 1), 2)
        self.assertEqual(arr.read((0, 1)), 2)

    def test_values_are_stored_at_computed_offset(self):
        """The flat list must hold the value at exactly get_offset(index)."""
        arr = NDArray((2, 3, 4))
        arr.assign((1, 2, 3), "target")
        self.assertEqual(arr._data[arr.get_offset((1, 2, 3))], "target")

    def test_read_with_bare_int_on_1d(self):
        arr = NDArray((5,))
        arr.assign(3, 7)
        self.assertEqual(arr.read(3), 7)
        self.assertEqual(arr.read((3,)), 7)


class TestIndexValidation(unittest.TestCase):

    def test_wrong_number_of_indices(self):
        arr = NDArray((2, 3, 4))
        for bad in ((0,), (0, 0), (0, 0, 0, 0)):
            with self.subTest(index=bad):
                with self.assertRaises(IndexError):
                    arr.read(bad)
                with self.assertRaises(IndexError):
                    arr.assign(bad, 1)

    def test_bare_int_on_multidimensional_array(self):
        arr = NDArray((2, 3, 4))
        with self.assertRaises(IndexError):
            arr.read(1)

    def test_index_out_of_bounds(self):
        arr = NDArray((2, 3, 4))
        for bad in ((2, 0, 0), (0, 3, 0), (0, 0, 4)):
            with self.subTest(index=bad):
                with self.assertRaises(IndexError):
                    arr.read(bad)
                with self.assertRaises(IndexError):
                    arr.assign(bad, 1)

    def test_negative_index_rejected(self):
        arr = NDArray((2, 3, 4))
        with self.assertRaises(IndexError):
            arr.read((-1, 0, 0))
        with self.assertRaises(IndexError):
            arr.assign((0, -1, 0), 1)

    def test_non_int_index_rejected(self):
        arr = NDArray((2, 3, 4))
        for bad in ((1.0, 0, 0), ("1", 0, 0), (None, 0, 0), ([0], 0, 0)):
            with self.subTest(index=bad):
                with self.assertRaises(TypeError):
                    arr.read(bad)

    def test_bool_index_rejected(self):
        arr = NDArray((2, 3, 4))
        with self.assertRaises(TypeError):
            arr.read((True, 0, 0))

    def test_indices_must_be_tuple_or_int(self):
        arr = NDArray((2, 3, 4))
        for bad in ([0, 0, 0], "000", None, 1.5):
            with self.subTest(index=bad):
                with self.assertRaises(TypeError):
                    arr.read(bad)

    def test_failed_assign_does_not_modify_array(self):
        arr = NDArray((2, 3, 4))
        arr.assign((0, 0, 0), "safe")
        with self.assertRaises(IndexError):
            arr.assign((5, 0, 0), "bad")
        self.assertEqual(arr.read((0, 0, 0)), "safe")


if __name__ == "__main__":
    unittest.main()