import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from spacegen.splat import transform_gaussian_vertices


@pytest.fixture
def vertices():
    names = 'x y z scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3 opacity f_dc_0'
    return np.array(
        [(1, 2, 3, -1, -2, -4, 2, 0, 0, 0, -3, 0.5), (0, 1, 0, -2, -1, -3, 1, 1, 0, 0, 2, 1)],
        dtype=[(name, 'f4') for name in names.split()],
    )


@pytest.mark.parametrize('scale', [0.385291820781789, 2.0])
def test_similarity_transforms_means_radii_and_wxyz(vertices, scale):
    before = vertices.copy()
    rotation = Rotation.from_euler('z', 90, degrees=True).as_matrix()
    out, xyz = transform_gaussian_vertices(
        vertices, scale, rotation, [1, 2, 3], convention='log_wxyz'
    )

    expected = scale * np.array([[-2, 1, 3], [-1, 0, 0]]) + [1, 2, 3]
    np.testing.assert_allclose(xyz, expected)
    np.testing.assert_allclose(np.column_stack([out[k] for k in 'xyz']), expected, atol=1e-6)
    for i in range(3):
        key = f'scale_{i}'
        np.testing.assert_allclose(np.exp(out[key]), scale * np.exp(before[key]), rtol=1e-6)

    q = np.column_stack([out[f'rot_{i}'] for i in range(4)])
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, rtol=1e-6)
    axes = Rotation.from_quat(q, scalar_first=True).apply([0, 1, 0])
    np.testing.assert_allclose(axes, [[-1, 0, 0], [0, 0, 1]], atol=1e-6)
    for field in ('opacity', 'f_dc_0'):
        np.testing.assert_array_equal(out[field], before[field])
    np.testing.assert_array_equal(vertices, before)


@pytest.mark.parametrize('convention', ['linear_wxyz', 'log_xyzw', 'unknown'])
def test_refuse_unknown_convention(vertices, convention):
    with pytest.raises(ValueError, match='log_wxyz'):
        transform_gaussian_vertices(vertices, 1, np.eye(3), np.zeros(3), convention=convention)


@pytest.mark.parametrize('missing', ['scale_2', 'rot_3'])
def test_refuse_incomplete_schema(vertices, missing):
    partial = vertices[[k for k in vertices.dtype.names if k != missing]]
    with pytest.raises(ValueError, match='log_wxyz'):
        transform_gaussian_vertices(partial, 1, np.eye(3), np.zeros(3), convention='log_wxyz')


@pytest.mark.parametrize('scale', [0, -1, np.nan, np.inf])
def test_refuse_bad_scale(vertices, scale):
    with pytest.raises(ValueError, match='scale'):
        transform_gaussian_vertices(vertices, scale, np.eye(3), np.zeros(3), convention='log_wxyz')
