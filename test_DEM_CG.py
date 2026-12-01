#!python3
import os, logging, bz2, pickle
import typing as T
from pathlib import Path
from itertools import product
from time import perf_counter

import numpy as np

try:
    import importlib.util
    _f = Path(__file__).parent
    DEM_CG_spec = importlib.util.spec_from_file_location("DEM_CG", _f/"DEM_CG_mono.py")
    DEM_CG = importlib.util.module_from_spec(DEM_CG_spec)
    DEM_CG_spec.loader.exec_module(DEM_CG)
    CG_mono_3D = DEM_CG.CG_mono_3D
except:
    raise Exception("`DEM_CG_mono.py` not found")


NUMBER = T.Union[float, int]
logging.basicConfig(level=logging.INFO)

# ================================== #
### Parameters of silo's particles ###
# ================================== #
# Particle diameter [m]
d_p = 0.001
# Particle density [kg/m^3]
rho_p = 2650

# ============================= #
### Numpy dtype to store data ###
# ============================= #
CG_datatype = np.dtype([
    ("rho", np.float64),
    ("U", (np.float64, 3)),
    ("sigma", (np.float64, (3, 3))),
])


def generate_CG_mesh(
        xlim: T.Union[NUMBER, T.Tuple[NUMBER, NUMBER]],
        ylim: T.Union[NUMBER, T.Tuple[NUMBER, NUMBER]],
        zlim: T.Union[NUMBER, T.Tuple[NUMBER, NUMBER]],
        delta: T.Tuple[NUMBER, NUMBER, NUMBER]
    ):
    """Generate CG mesh nodes.
    
    Parameters
    ----
    xlim: float | int | (float, float)
        Bound of x-coordinate.
    ylim: float | int | (float, float)
        Bound of y-coordinate.
    zlim: float | int | (float, float)
        Bound of z-coordinate.
    delta: (float, float, float)
        Step size along each coordinate.
    """
    assert len(delta) == 3

    dx, dy, dz = delta

    if isinstance(xlim, tuple):
        x = np.arange(*xlim, dx, dtype=float)
    elif isinstance(xlim, NUMBER) and dx==0:
        x = np.array([xlim])
    else:
        raise ValueError("Unknown type `xlim`.")

    if isinstance(ylim, tuple):
        y = np.arange(*ylim, dy, dtype=float)
    elif isinstance(ylim, NUMBER) and dy==0:
        y = np.array([ylim])
    else:
        raise ValueError("Unknown type `ylim`.")

    if isinstance(zlim, tuple):
        z = np.arange(*zlim, dz, dtype=float)
    elif isinstance(zlim, NUMBER) and dz==0:
        z = np.array([zlim])
    else:
        raise ValueError("Unknown type `zlim`.")

    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return X, Y, Z


def generate_CG_data(data, L, H, d_p, rho_P, node_index_list, X, Y, Z):
    shape = X.shape
    logging.info(f"[generate_CG_data] ProcessID: {os.getpid()}")

    # Object for coarse graining
    CG_obj = CG_mono_3D(
        rho_P,
        data["pos"], data["vel"], data["radius"],
        data["ids"], data["contact_force"],
        data["contact_branch"], data["contact_end_ball"],
        data["inflow"], dp=d_p
    )
    CG_obj.set_domain(
        [-L/2, L/2],
        [-2.5*d_p, 2.5*d_p],
        [0, H],
        [False, True, False]
    )
    CG_obj.search_width_coef = 4

    ## Get current time
    used_time = perf_counter()

    ## Main loop: submit all coarse-graining nodes to one parallel batch call.
    CG_data_i = np.zeros(shape, dtype=CG_datatype)
    R_nodes = [
        np.array([X[i, j, k], Y[i, j, k], Z[i, j, k]], dtype=np.float64)
        for i, j, k in node_index_list
    ]
    rho_all, U_all, sigma_all = CG_obj.get_CG_data(R_nodes, d_p)

    for n, (i, j, k) in enumerate(node_index_list):
        CG_data_i[i, j, k]["rho"] = rho_all[n]
        CG_data_i[i, j, k]["U"] = U_all[n]
        CG_data_i[i, j, k]["sigma"] = sigma_all[n]
    
    ## Get current time
    used_time = perf_counter() - used_time
    used_time /= 60

    ## Get current status
    logging.info(f"[generate_CG_data] ProcessID: {os.getpid()} | Time: {used_time:8.2f} minute")
    return CG_data_i


def extract_data(file_name):
    with bz2.BZ2File(file_name, "rb") as f:
        data = pickle.load(f)
    return data


if __name__ == "__main__":

    # ============================ #
    ### Parameters of silo shape ###
    # ============================ #
    # Particle diameter [m]
    d_p = 0.001

    L_COEF = 30
    H_COEF = 150
    W_COEF = 5

    D = 10 * d_p
    delta = 4 * d_p
    L = L_COEF * d_p
    H = H_COEF * d_p
    W = W_COEF *d_p

    # Generate CG nodes.
    logging.info("Generate CG nodes")
    X, Y, Z = generate_CG_mesh(
        xlim=(-L/2+d_p/2, L/2),
        ylim=(-W_COEF*d_p/2, (W_COEF/2+0.1)*d_p),
        zlim=(0.5*d_p, H),    # zlim=(delta, delta+H),  
        delta=(d_p, d_p, d_p)
    )

    # Generate iters for CG nodes.
    logging.info(" Generate iters for CG nodes")
    shape = X.shape
    node_index_list = list(
        product(
            *[range(shape[i]) for i in range(3)]
        )
    )

    # ================= #
    ### Define folder ###
    # ================= #
    root_folder = Path(__file__).parent
    os.chdir(root_folder)
    # ================= #
    ### Extract data ###
    # ================= #
    # File name list
    file_name = "[Silo_0100]W5_H150_L30_D10_d1.bz2.pkl"

    saved_name = "[CoarseGrained_0100]W5_H150_L30_D10_d1.bz2.pkl"

    # Create data list
    DEM_raw_data = extract_data(file_name)

    # ============================== #
    ### Main loop ###
    # ============================== #

    ## Execute tasks
    logging.info("Executeing task")
    CG_data = generate_CG_data(
        DEM_raw_data, L, H, d_p, rho_p,
        node_index_list, X, Y, Z
    )

    # ============= #
    ### Save file ###
    # ============= #
    logging.info(f"Save file to {saved_name}")
    result = dict(x=X, y=Y, z=Z, data=CG_data)
    with bz2.BZ2File(saved_name, "wb") as f:
        pickle.dump(result, f)
    pass
