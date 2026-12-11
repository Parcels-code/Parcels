import numpy as np

from parcels._core.mesh import BaseMesh

__all__ = []


def phi2D_lin(eta: np.ndarray, xsi: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            (1 - xsi) * (1 - eta),
            xsi * (1 - eta),
            xsi * eta,
            (1 - xsi) * eta,
        ]
    )


def _geodetic_distance(
    lat1: float, lat2: float, lon1: float, lon2: float, mesh: BaseMesh, lat: float, deg2m: float = 1852 * 60.0
) -> float:
    if mesh.is_spherical():
        rad = np.pi / 180.0
        return np.sqrt(((lon2 - lon1) * deg2m * np.cos(rad * lat)) ** 2 + ((lat2 - lat1) * deg2m) ** 2)
    else:
        return np.sqrt((lon2 - lon1) ** 2 + (lat2 - lat1) ** 2)


def _compute_jacobian_determinant(py: np.ndarray, px: np.ndarray, eta: np.ndarray, xsi: np.ndarray) -> np.ndarray:
    dphidxsi = np.column_stack([eta - 1, 1 - eta, eta, -eta])
    dphideta = np.column_stack([xsi - 1, -xsi, xsi, 1 - xsi])

    dxdxsi_diag = np.einsum("ij,ji->i", dphidxsi, px)
    dxdeta_diag = np.einsum("ij,ji->i", dphideta, px)
    dydxsi_diag = np.einsum("ij,ji->i", dphidxsi, py)
    dydeta_diag = np.einsum("ij,ji->i", dphideta, py)

    jac_diag = dxdxsi_diag * dydeta_diag - dxdeta_diag * dydxsi_diag
    return jac_diag
