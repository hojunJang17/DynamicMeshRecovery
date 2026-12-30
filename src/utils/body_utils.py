import os
import pickle

import numpy as np


def load_smpl(path, num_betas=10):
    """SMPL as a human_body_prior BodyModel, which only reads .npz files.

    A .pkl downloaded from the SMPL website is converted once and stored next to it.
    """
    from human_body_prior.body_model.body_model import BodyModel

    npz_path = os.path.splitext(path)[0] + ".npz"
    if not os.path.exists(npz_path):
        with open(path, "rb") as f:
            smpl = pickle.load(f, encoding="latin1")
        data = {name: np.array(smpl[name]) for name in ("v_template", "f", "shapedirs", "posedirs", "weights", "kintree_table")}
        data["J_regressor"] = smpl["J_regressor"].toarray()
        # Write to a temporary file first, since several processes may convert at the same time.
        temp_path = "%s.%d.tmp.npz" % (npz_path, os.getpid())
        np.savez(temp_path, **data)
        os.replace(temp_path, npz_path)
    return BodyModel(bm_fname=npz_path, num_betas=num_betas)
