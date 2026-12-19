"""Predict scalar Wannier Hamiltonians and position matrices for MAPbI3."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch
from pymatgen.io.vasp.inputs import Poscar

from wannier_model.config import load_model_config
from wannier_model.model import CGCNNH

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_hamiltonians(data_root):
    """Load two independent scalar models using the shared inference specification."""
    config = data_root / "inference.example.json"
    full = load_model_config(config)
    if not (full.ewald.enabled and full.cell_correction.enabled and full.rmn.enabled):
        raise ValueError("Expected the SR+LR specification with volume and position outputs.")
    short = replace(full, ewald=replace(full.ewald, enabled=False))
    models = {}
    for name, cfg in (("SR", short), ("SR_LR", full)):
        net = CGCNNH(cfg)
        path = data_root / "weights" / f"scalar_{name}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=True)
        models[name] = net.eval()
    return models


def graph_inputs(structure, config):
    symbols = np.array([site.specie.symbol for site in structure])
    types = np.array([config.atom_types.index(symbol) for symbol in symbols])
    wannier_hosts = (symbols=="Pb") | (symbols=="I")
    def edges(cutoff, hosts_only=False):
        i,j,images,_ = structure.get_neighbor_list(cutoff)
        keep = wannier_hosts[i] & wannier_hosts[j] if hosts_only else np.ones(len(i),dtype=bool)
        return torch.from_numpy(np.stack([i[keep],j[keep]]).astype("int64")), torch.from_numpy(images[keep].astype("int64"))
    ei, shift = edges(config.backbone.message_passing_cutoff_A)
    hr, hshift = edges(config.backbone.hamiltonian_cutoff_A,True)
    virtual = (symbols[ei[0].numpy()]!="H") & (symbols[ei[1].numpy()]!="H")
    inputs = dict(pos=torch.tensor(structure.cart_coords,dtype=torch.float32),
                  lattice=torch.tensor(structure.lattice.matrix,dtype=torch.float32).unsqueeze(0),
                  atom_attr=torch.from_numpy(types), batch=torch.zeros(len(types),dtype=torch.long),
                  edge_index=ei, edge_atom_cell=shift, edge_index_hr=hr, edge_atom_cell_hr=hshift,
                  edge_index_virtual=ei[:,virtual], edge_atom_cell_virtual=shift[virtual],
                  volume_delta_6p289=torch.tensor([structure.volume/(len(structure)/12)-6.289**3]))
    return inputs,symbols


def physical_matrices(result, inputs, symbols):
    # Pb (s,pz,px,py), I (pz,px,py), in host atom order. Absent orbitals get index -1.
    lookup = np.full((len(symbols),4),-1,dtype=int)
    active = np.tile((symbols=="Pb")[:,None],(1,4))
    active[:,1:] |= (symbols=="I")[:,None]
    lookup[active] = np.arange(active.sum())
    src, dst = inputs["edge_index_hr"].numpy()
    shifts = inputs["edge_atom_cell_hr"].numpy()
    site = np.arange(len(symbols))
    shift_onsite = np.zeros_like(lookup, dtype=float)
    shift_onsite[symbols=="Pb"] = [5,-4,-4,-4]
    shift_onsite[symbols=="I"] = [0,-1,-1,-1]
    on = result.onsite_pred.numpy().reshape(-1,4,4).astype(float)
    idx = np.arange(4)
    on[:,idx,idx] -= shift_onsite
    rsite = result.rmn.onsite_pred.numpy().reshape(-1,4,4,3).astype(float)
    rsite[:,idx,idx,:] += inputs["pos"].numpy()[:,None,:]
    values, position, rows, cols, cells = [],[],[],[],[]
    for u,v,r,h,op in [(site,site,np.zeros((len(site),3),int),on,rsite),
                        (src,dst,shifts,result.hopping_pred.numpy().reshape(-1,4,4),
                         result.rmn.edge_pred.numpy().reshape(-1,4,4,3))]:
        mask = active[u,:,None] & active[v,None,:]
        atom,i,j = np.where(mask)
        rows.append(lookup[u[atom],i])
        cols.append(lookup[v[atom],j])
        cells.append(r[atom])
        values.append(h[atom,i,j])
        position.append(op[atom,i,j])
    return dict(row=np.concatenate(rows),col=np.concatenate(cols),translations=np.concatenate(cells),
                values=np.concatenate(values),position_A=np.concatenate(position),num_wann=int(active.sum()))


def ordered(a):
    keys = np.asarray(a["translations"]).T
    return np.lexsort((a["col"],a["row"],keys[2],keys[1],keys[0]))


def validate_hr(actual, archived_path):
    with np.load(archived_path) as reference:
        x,y=ordered(actual),ordered(reference)
        for k in ("row","col","translations"):
            np.testing.assert_array_equal(actual[k][x],reference[k][y])
        difference = np.abs(actual["values"][x]-reference["values"][y])
        np.testing.assert_allclose(difference,0,atol=2e-5,rtol=0)
        return float(difference.max())


def predict_all(models, structure, check_switch=True):
    """Yield the three table settings on a common graph. Model output units are eV and Å."""
    full = models["SR_LR"]
    cfg = full.config
    inputs, symbols = graph_inputs(structure, cfg)
    with torch.inference_mode():
        sr = physical_matrices(models["SR"](**inputs), inputs, symbols)
        yield "SR_ind", sr
        del sr
        on = full(**inputs)
        yield "SR_LR", physical_matrices(on, inputs, symbols)
        if not check_switch:
            return
        try:
            full.config = replace(cfg, ewald=replace(cfg.ewald, enabled=False))
            off = full(**inputs)
        finally:
            full.config = cfg
        torch.testing.assert_close(on.hopping_pred, off.hopping_pred, atol=0, rtol=0)
        torch.testing.assert_close(on.rmn.onsite_pred, off.rmn.onsite_pred, atol=0, rtol=0)
        torch.testing.assert_close(on.rmn.edge_pred, off.rmn.edge_pred, atol=0, rtol=0)
        shift = on.onsite_pred - off.onsite_pred
        expected = torch.zeros_like(shift)
        expected[:, [0, 5, 10, 15]] = -on.electrostatics.fields.potential.reshape(-1, 1)
        torch.testing.assert_close(shift, expected, atol=2e-6, rtol=0)
        yield "SR_off", physical_matrices(off, inputs, symbols)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    example = p.add_mutually_exclusive_group(required=True)
    example.add_argument("--figure", choices=["S6", "S7"], help="Use the deposited snapshot.")
    example.add_argument("--structure", type=Path, help="MAPbI3 structure in VASP POSCAR format.")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = ROOT / "data"
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.structure
    if args.figure:
        index = {"S6": 19, "S7": 32}[args.figure]
        path = data / f"benchmark/structures/{index}.vasp"
    torch.set_num_threads(1)
    structure = Poscar.from_file(path, check_for_potcar=False).structure
    models = load_hamiltonians(data)
    report = {"atoms": len(structure), "figure": args.figure, "settings": {}}
    for mode, arrays in predict_all(models, structure, args.figure != "S7"):
        name = {"SR_ind": "SR", "SR_LR": "SR_LR", "SR_off": "LR_off"}[mode]
        if args.figure and mode != "SR_off":
            ref = data / "bands" / ("Fig" + args.figure) / "hamiltonians" / f"hr_{name}.npz"
            report[name + "_max_matrix_error_eV"] = validate_hr(arrays, ref)
        report["settings"][name] = {"SR_ind": "SR", "SR_LR": "SR+LR", "SR_off": "LR off"}[mode]
        np.savez_compressed(args.output / (name.lower() + ".npz"), **arrays)
        del arrays
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
