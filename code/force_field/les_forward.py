"""Production MACE–LES forward method. MACE license and LES attribution accompany this file."""
from typing import Dict, List, Optional
import torch
from mace.modules.utils import get_atomic_virials_stresses, get_outputs, prepare_graph, safe_double
from mace.tools.scatter import scatter_sum
from mace.tools.torch_tools import spherical_to_cartesian


def forward(
    self,
    data: Dict[str, torch.Tensor],
    training: bool = False,
    compute_force: bool = True,
    compute_virials: bool = False,
    compute_stress: bool = False,
    compute_displacement: bool = False,
    compute_hessian: bool = False,
    compute_edge_forces: bool = False,
    compute_atomic_stresses: bool = False,
    lammps_mliap: bool = False,
    compute_bec: bool = False,
) -> Dict[str, Optional[torch.Tensor]]:
    ctx = prepare_graph(
        data,
        compute_virials=compute_virials,
        compute_stress=compute_stress,
        compute_displacement=compute_displacement,
        lammps_mliap=lammps_mliap,
    )

    is_lammps = ctx.is_lammps
    num_atoms_arange = ctx.num_atoms_arange
    num_graphs = ctx.num_graphs
    displacement = ctx.displacement
    positions = ctx.positions
    vectors = ctx.vectors
    lengths = ctx.lengths
    cell = ctx.cell
    node_heads = ctx.node_heads
    interaction_kwargs = ctx.interaction_kwargs
    lammps_natoms = interaction_kwargs.lammps_natoms
    lammps_class = interaction_kwargs.lammps_class

    e_ext = data.get("external_field", None)
    # external_field may default to zeros(1,3) from atomic_data.py; treat as None
    if e_ext is not None and not e_ext.any():
        e_ext = None

    # for backward compatibility
    if not hasattr(self, "les_output_scale"):
        self.les_output_scale = 1.0
    if not hasattr(self, "les_kappa_scale"):
        self.les_kappa_scale = 1.0
    if not hasattr(self, "les_alpha_scale"):
        self.les_alpha_scale = 1.0
    if not hasattr(self, "use_anisotropic_polarizability"):
        self.use_anisotropic_polarizability = False
    if not hasattr(self, "use_volume_energy_head"):
        self.use_volume_energy_head = False
    if not hasattr(self, "use_node_volume_energy_head"):
        self.use_node_volume_energy_head = False
    if not hasattr(self, "use_split_efs_energy_heads"):
        self.use_split_efs_energy_heads = False
    if not hasattr(self, "use_cell_energy_head"):
        self.use_cell_energy_head = False
    if not hasattr(self, "use_bm2_volume_energy"):
        self.use_bm2_volume_energy = False
    if not hasattr(self, "return_qe_phi"):
        self.return_qe_phi = False
    if not hasattr(self, "qe_phi_remove_self_interaction"):
        self.qe_phi_remove_self_interaction = False
    if not hasattr(self, "return_qe_vg"):
        self.return_qe_vg = False
    if not hasattr(self, "qe_vg_num_modes"):
        self.qe_vg_num_modes = 10
    if not hasattr(self, "qe_vg_apply_gaussian"):
        self.qe_vg_apply_gaussian = False
    if not hasattr(self, "return_qe_sg"):
        self.return_qe_sg = False
    if not hasattr(self, "qe_sg_num_modes"):
        self.qe_sg_num_modes = 10
    if not hasattr(self, "enforce_neutral_charge"):
        self.enforce_neutral_charge = False
    if not hasattr(self, "use_reference_charges"):
        self.use_reference_charges = False
    if not hasattr(self, "neutralize_reference_charge"):
        self.neutralize_reference_charge = False
    if not hasattr(self, "neutralize_delta_charge"):
        self.neutralize_delta_charge = False
    if not hasattr(self, "neutralize_induced_charge"):
        self.neutralize_induced_charge = False
    if not hasattr(self, "qe_phi_include_induced"):
        self.qe_phi_include_induced = False

    # Setting LES cell input to zero when boundary conditions are not periodic
    cell_les = cell.clone()
    pbc_tensor = data["pbc"].to(device=data["cell"].device)
    no_pbc_mask_cfg = ~pbc_tensor.any(dim=-1)
    no_pbc_mask_rows = no_pbc_mask_cfg.repeat_interleave(3)
    cell_les[no_pbc_mask_rows] = torch.zeros(
        (no_pbc_mask_rows.sum(), 3), dtype=cell_les.dtype, device=cell_les.device
    )
    if displacement is not None:
        symmetric_displacement = 0.5 * (
            displacement + displacement.transpose(-1, -2)
        )
        cell_les_view = cell_les.view(-1, 3, 3)
        cell_les_view = cell_les_view + torch.matmul(
            cell_les_view, symmetric_displacement
        )
        cell_les = cell_les_view.view_as(cell_les)

    # Atomic energies
    node_e0 = self.atomic_energies_fn(data["node_attrs"])[
        num_atoms_arange, node_heads
    ]
    e0 = scatter_sum(
        src=node_e0, index=data["batch"], dim=0, dim_size=num_graphs
    ).to(
        vectors.dtype
    )  # [n_graphs, num_heads]

    # Embeddings
    node_feats = self.node_embedding(data["node_attrs"])
    edge_attrs = self.spherical_harmonics(vectors)
    edge_feats, cutoff = self.radial_embedding(
        lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers
    )

    if hasattr(self, "pair_repulsion"):
        pair_node_energy = self.pair_repulsion_fn(
            lengths, data["node_attrs"], data["edge_index"], self.atomic_numbers
        )
        if is_lammps:
            pair_node_energy = pair_node_energy[: lammps_natoms[0]]
    else:
        pair_node_energy = torch.zeros_like(node_e0)

    # Embeddings of additional features
    if hasattr(self, "joint_embedding"):
        embedding_features: Dict[str, torch.Tensor] = {}
        for name, _ in self.embedding_specs.items():
            embedding_features[name] = data[name]
        node_feats += self.joint_embedding(
            data["batch"],
            embedding_features,
        )
        if hasattr(self, "embedding_readout"):
            embedding_node_energy = self.embedding_readout(
                node_feats, node_heads
            ).squeeze(-1)
            embedding_energy = scatter_sum(
                src=embedding_node_energy,
                index=data["batch"],
                dim=0,
                dim_size=num_graphs,
            )
            e0 += embedding_energy

    # Interactions
    node_es_list = [pair_node_energy]
    node_feats_list: List[torch.Tensor] = []
    node_qs_list: List[torch.Tensor] = []
    node_us_list: List[torch.Tensor] = []
    node_quads_list: List[torch.Tensor] = []
    node_kappas_list: List[torch.Tensor] = []
    node_alphas_list: List[torch.Tensor] = []

    for i, (interaction, product) in enumerate(
        zip(self.interactions, self.products)
    ):
        node_attrs_slice = data["node_attrs"]
        if is_lammps and i > 0:
            node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]
        node_feats, sc = interaction(
            node_attrs=node_attrs_slice,
            node_feats=node_feats,
            edge_attrs=edge_attrs,
            edge_feats=edge_feats,
            edge_index=data["edge_index"],
            cutoff=cutoff,
            first_layer=(i == 0),
            lammps_class=lammps_class,
            lammps_natoms=lammps_natoms,
        )
        if is_lammps and i == 0:
            node_attrs_slice = node_attrs_slice[: lammps_natoms[0]]
        node_feats = product(
            node_feats=node_feats, sc=sc, node_attrs=node_attrs_slice
        )
        node_feats_list.append(node_feats)

    for i, (readout, les_readout) in enumerate(
        zip(self.readouts, self.les_readouts)
    ):
        feat_idx = -1 if len(self.readouts) == 1 else i
        node_es = readout(node_feats_list[feat_idx], node_heads)[
            num_atoms_arange, node_heads
        ]
        node_qs = les_readout(node_feats_list[feat_idx], node_heads)[
            num_atoms_arange, node_heads
        ]  # type: ignore
        node_qs_list.append(node_qs)
        node_es_list.append(node_es)
        if hasattr(self, "use_dipoles") and self.use_dipoles:
            les_u_readout = self.les_u_readouts[i]
            node_us = les_u_readout(node_feats_list[feat_idx])[
                num_atoms_arange
            ]  # type: ignore
            node_us_list.append(node_us)
            # print('dipoles', i, node_us[:3])
        if hasattr(self, "use_induced_charges") and self.use_induced_charges:
            les_kappa_readout = self.les_kappa_readouts[i]
            node_kappas = les_kappa_readout(node_feats_list[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]  # type: ignore
            node_kappas_list.append(node_kappas)
        if hasattr(self, "use_quads"):
            if (
                hasattr(self, "les_quad_2e_readouts")
                and len(self.les_quad_2e_readouts) > i
            ):
                les_quad_readout = self.les_quad_2e_readouts[i]
                node_quads = les_quad_readout(node_feats_list[feat_idx])[
                    num_atoms_arange
                ]  # type: ignore
                node_quads = spherical_to_cartesian(
                    node_quads, self.change_of_basis_quads
                )
                node_quads_list.append(node_quads)
            if (
                hasattr(self, "les_quad_1o_readouts")
                and len(self.les_quad_1o_readouts) > i
            ):
                les_quad_readout = self.les_quad_1o_readouts[i]
                node_quads = les_quad_readout(node_feats_list[feat_idx])[
                    num_atoms_arange
                ]  # type: ignore
                node_quads_list.append(node_quads)
        if hasattr(self, "use_induced_dipoles") and self.use_induced_dipoles:
            if (
                hasattr(self, "les_alpha_1o_readouts")
                and len(self.les_alpha_1o_readouts) > i
            ):
                les_alpha_readout = self.les_alpha_1o_readouts[i]
                node_alphas = les_alpha_readout(node_feats_list[feat_idx])[
                    num_atoms_arange
                ]  # type: ignore
                node_alphas_list.append(node_alphas)
            if (
                hasattr(self, "les_alpha_2e_readouts")
                and len(self.les_alpha_2e_readouts) > i
            ):
                les_alpha_readout = self.les_alpha_2e_readouts[i]
                node_alphas = les_alpha_readout(node_feats_list[feat_idx])[
                    num_atoms_arange
                ]  # type: ignore
                node_alphas = spherical_to_cartesian(
                    node_alphas, self.change_of_basis
                )
                node_alphas_list.append(node_alphas)
            if len(self.les_alpha_readouts) > i:
                les_alpha_readout = self.les_alpha_readouts[i]
                node_alphas = les_alpha_readout(
                    node_feats_list[feat_idx], node_heads
                )[
                    num_atoms_arange, node_heads
                ]  # type: ignore
                if (
                    hasattr(self, "use_anisotropic_polarizability")
                    and self.use_anisotropic_polarizability
                ):
                    eye = torch.eye(
                        3,
                        device=node_alphas.device,
                        dtype=node_alphas.dtype,
                    )
                    node_alphas = node_alphas.unsqueeze(-1).unsqueeze(
                        -1
                    ) * eye.unsqueeze(0)
                node_alphas_list.append(node_alphas)

    node_feats_out = torch.cat(node_feats_list, dim=-1)
    node_inter_es = torch.sum(torch.stack(node_es_list, dim=0), dim=0)
    node_inter_es = self.scale_shift(node_inter_es, node_heads)
    node_volume_energy = torch.zeros_like(node_inter_es)
    min_unit_volume: Optional[torch.Tensor] = None
    volume_geometry_required = (
        (
            self.use_node_volume_energy_head
            and hasattr(self, "node_volume_energy_heads")
            and len(self.node_volume_energy_heads) > 0
        )
        or (
            self.use_volume_energy_head
            and hasattr(self, "volume_energy_heads")
            and len(self.volume_energy_heads) > 0
        )
        or self.use_bm2_volume_energy
        or self.use_split_efs_energy_heads
    )
    if volume_geometry_required:
        graph_atom_count = scatter_sum(
            torch.ones_like(node_inter_es),
            data["batch"],
            dim=0,
            dim_size=num_graphs,
        )
        formula_count = graph_atom_count / self.atoms_per_formula_unit
        graph_volume = torch.abs(
            torch.linalg.det(cell_les.view(-1, 3, 3))
        ).to(dtype=node_inter_es.dtype)
        min_unit_volume = graph_volume / formula_count
        if (
            self.use_node_volume_energy_head
            and hasattr(self, "node_volume_energy_heads")
            and len(self.node_volume_energy_heads) > 0
        ):
            if is_lammps:
                raise ValueError(
                    "Node volume energy head is not implemented for LAMMPS mode"
                )
            node_volume_energy = self.node_volume_energy_heads[0](
                node_feats_list[-1], data["batch"], min_unit_volume
            )
            node_inter_es = node_inter_es + node_volume_energy

    inter_e = scatter_sum(node_inter_es, data["batch"], dim=-1, dim_size=num_graphs)
    node_volume_energy_total = scatter_sum(
        node_volume_energy, data["batch"], dim=-1, dim_size=num_graphs
    )
    split_node_e = torch.zeros_like(node_inter_es)
    split_node_f = torch.zeros_like(node_inter_es)
    split_node_s = torch.zeros_like(node_inter_es)
    if self.use_split_efs_energy_heads:
        if is_lammps or min_unit_volume is None:
            raise ValueError("Split E/F/stress heads require periodic graph mode")
        node_features = node_feats_list[-1]
        split_node_e = self.split_efs_energy_heads["energy"](
            node_features, data["batch"], min_unit_volume
        )
        split_node_f = self.split_efs_energy_heads["forces"](
            node_features, data["batch"], min_unit_volume
        )
        split_node_s = self.split_efs_energy_heads["stress"](
            node_features, data["batch"], min_unit_volume
        )
    split_e = scatter_sum(split_node_e, data["batch"], dim=0, dim_size=num_graphs)
    split_f = scatter_sum(split_node_f, data["batch"], dim=0, dim_size=num_graphs)
    split_s = scatter_sum(split_node_s, data["batch"], dim=0, dim_size=num_graphs)
    volume_energy = torch.zeros_like(inter_e)
    bm2_volume_energy = torch.zeros_like(inter_e)
    if (
        (
            self.use_volume_energy_head
            and hasattr(self, "volume_energy_heads")
            and len(self.volume_energy_heads) > 0
        )
        or self.use_bm2_volume_energy
    ):
        assert min_unit_volume is not None
        if (
            self.use_volume_energy_head
            and hasattr(self, "volume_energy_heads")
            and len(self.volume_energy_heads) > 0
        ):
            normalized_volume = (
                (min_unit_volume - self.volume_energy_mean)
                / self.volume_energy_std
            ).unsqueeze(-1)
            volume_energy_per_formula = self.volume_energy_heads[0](
                normalized_volume
            ).squeeze(-1)
            volume_energy = formula_count * volume_energy_per_formula

        if self.use_bm2_volume_energy:
            # Fixed second-order Birch-Murnaghan shape, centered on the
            # training-set mean.  There is intentionally no E0 term.
            eta = (
                self.bm2_equilibrium_volume / min_unit_volume
            ).clamp_min(1.0e-12).pow(2.0 / 3.0)
            bm2_shape = (
                9.0
                * self.bm2_equilibrium_volume
                * self.bm2_bulk_modulus
                / 16.0
                * (eta - 1.0).pow(2.0)
                * (6.0 - 4.0 * eta)
            )
            bm2_volume_energy = formula_count * (
                bm2_shape - self.bm2_shape_mean
            )
            volume_energy = volume_energy + bm2_volume_energy

    cell_energy = torch.zeros_like(inter_e)
    if self.use_cell_energy_head and hasattr(self, "cell_energy_heads"):
        if len(self.cell_energy_heads) > 0:
            if not bool(pbc_tensor.all()):
                raise ValueError("Cell energy head requires fully periodic cells")
            cell_atom_count = scatter_sum(
                torch.ones_like(node_inter_es), data["batch"],
                dim=0, dim_size=num_graphs,
            )
            cell_energy = self.cell_energy_heads[0](
                cell_les.view(-1, 3, 3),
                cell_atom_count / self.atoms_per_formula_unit,
            )

    total_energy = e0 + inter_e + volume_energy + cell_energy
    node_energy = safe_double(node_e0.clone()) + safe_double(
        (node_inter_es + split_node_e).clone()
    )

    delta_q = (
        torch.sum(torch.stack(node_qs_list, dim=1), dim=1) * self.les_output_scale
    )
    charge_count = scatter_sum(
        src=torch.ones_like(delta_q),
        index=data["batch"],
        dim=0,
        dim_size=num_graphs,
    )
    if self.neutralize_delta_charge:
        delta_charge_sum = scatter_sum(
            src=delta_q, index=data["batch"], dim=0, dim_size=num_graphs
        )
        delta_q = (
            delta_q
            - delta_charge_sum[data["batch"]] / charge_count[data["batch"]]
        )

    reference_q = torch.zeros_like(delta_q)
    if self.use_reference_charges:
        reference_q = self.reference_charge_table[data["atomic_numbers"]].to(
            dtype=delta_q.dtype
        )
        if self.neutralize_reference_charge:
            reference_charge_sum = scatter_sum(
                src=reference_q,
                index=data["batch"],
                dim=0,
                dim_size=num_graphs,
            )
            reference_q = (
                reference_q
                - reference_charge_sum[data["batch"]]
                / charge_count[data["batch"]]
            )
        les_q = reference_q + delta_q
    else:
        les_q = delta_q
    if self.enforce_neutral_charge:
        # The periodic Ewald problem is defined after removing G=0.  Enforce
        # the same gauge at the learned source level, independently per graph.
        charge_sum = scatter_sum(
            src=les_q, index=data["batch"], dim=0, dim_size=num_graphs
        )
        les_q = les_q - charge_sum[data["batch"]] / charge_count[data["batch"]]
    if len(node_us_list) > 0:
        les_u = (
            torch.sum(torch.stack(node_us_list, dim=-1), dim=-1)
            * self.les_output_scale
        )
    else:
        les_u = None

    if len(node_kappas_list) > 0:
        les_kappa = (
            torch.sum(torch.stack(node_kappas_list, dim=1), dim=1)
            * self.les_kappa_scale
        )
    else:
        les_kappa = None

    if len(node_quads_list) > 0:
        les_quad = (
            torch.sum(torch.stack(node_quads_list, dim=1), dim=1)
            * self.les_output_scale
        )
        # Make quads traceless:
        traces = les_quad.diagonal(dim1=-1, dim2=-2).sum(dim=1)
        eye = torch.eye(3, device=les_quad.device, dtype=les_quad.dtype)
        les_quad = les_quad - eye[None, :, :] * traces[:, None, None] / 3
    else:
        les_quad = None

    if len(node_alphas_list) > 0:
        les_alpha = (
            torch.sum(torch.stack(node_alphas_list, dim=1), dim=1)
            * self.les_alpha_scale
        )
        # print('les_alpha', les_alpha.shape, les_alpha[:3])
    else:
        les_alpha = None

    if (
        hasattr(self, "make_alpha_positive")
        and self.make_alpha_positive
        and les_alpha is not None
    ):
        # dim 1 is the default isotropic case: the scalar readout is indexed
        # as out[num_atoms_arange, node_heads], and advanced indexing with two
        # 1-D index arrays collapses to [n_atoms]. Without it here the flag is
        # a silent no-op on the default path and negative alphas reach Les.
        if les_alpha.dim() in (1, 2):
            les_alpha = les_alpha**2
        if (
            les_alpha.dim() == 3
            and les_alpha.shape[1] == 3
            and les_alpha.shape[2] == 3
        ):
            les_alpha = torch.einsum("nij,nkj->nik", les_alpha, les_alpha)
    if (
        hasattr(self, "make_kappa_positive")
        and self.make_kappa_positive
        and les_kappa is not None
    ):
        les_kappa = les_kappa**2

    les_positions = data["positions"] if displacement is not None else positions
    qe_phi: Optional[torch.Tensor] = None
    if self.return_qe_phi and not self.qe_phi_include_induced:
        qe_phi = self.les.ewald.compute_phi_batched(
            r=les_positions,
            q=les_q,
            cell=cell_les.view(-1, 3, 3),
            batch=data["batch"],
            u=les_u,
            quad=les_quad,
        )
        if (
            not self.qe_phi_remove_self_interaction
            and self.les.ewald.remove_self_interaction
        ):
            # QE plot_num=11 retains the filtered Gaussian q self term.
            phi_self_q = les_q
            if phi_self_q.dim() == 2 and phi_self_q.shape[1] == 1:
                phi_self_q = phi_self_q[:, 0]
            qe_phi = qe_phi + phi_self_q * (
                2.0
                * self.les.ewald.norm_factor
                / (self.les.ewald.sigma * (2.0 * torch.pi) ** 1.5)
            )

    les_result = self.les(
        atomic_numbers=data["atomic_numbers"],
        latent_charges=les_q,
        latent_dipoles=les_u,
        latent_quads=les_quad,
        latent_alphas=les_alpha,
        latent_kappas=les_kappa,
        positions=les_positions,
        cell=cell_les.view(-1, 3, 3),
        batch=data["batch"],
        compute_energy=True,
        compute_bec=(compute_bec or self.compute_bec),
        bec_output_index=self.bec_output_index,
        e_ext=e_ext,
    )

    # Direct reciprocal-space supervision.  Compute this after the LES
    # response so the final source includes induced dipoles (and induced
    # charges if that branch is enabled).  The selected n-vectors contain
    # one canonical representative from each G/-G pair.  S(G) is the raw
    # source; V(G) additionally applies the Ewald kernel.  Neither includes
    # G=0 and both use f(r)=sum_G f(G) exp(+i G.r).
    qe_vg: Optional[torch.Tensor] = None
    qe_sg: Optional[torch.Tensor] = None
    if self.return_qe_vg or self.return_qe_sg:
        reciprocal_key = "qe_vg_nvecs" if self.return_qe_vg else "qe_sg_nvecs"
        num_reciprocal_modes = (
            self.qe_vg_num_modes if self.return_qe_vg else self.qe_sg_num_modes
        )
        if reciprocal_key not in data:
            raise ValueError(
                "reciprocal-space supervision requires selected n-vectors"
            )
        les_cells = cell_les.view(-1, 3, 3)
        reciprocal_nvecs = data[reciprocal_key].reshape(
            num_graphs, num_reciprocal_modes, 3
        )
        final_q = les_result["latent_charges"]
        final_u = les_result["latent_dipoles"]
        final_quad = les_result["latent_quads"]
        reciprocal_parts: List[torch.Tensor] = []
        for graph_index in range(num_graphs):
            graph_mask = data["batch"] == graph_index
            graph_positions = les_positions[graph_mask]
            graph_q = final_q[graph_mask]
            graph_u = final_u[graph_mask] if final_u is not None else None
            # LES carries the single charge channel as [N, 1, 3], while
            # the direct structure-factor contraction uses [N, 3].
            if graph_u is not None and graph_u.dim() == 3 and graph_u.shape[1] == 1:
                graph_u = graph_u[:, 0, :]
            graph_quad = final_quad[graph_mask] if final_quad is not None else None
            graph_cell = les_cells[graph_index]
            reciprocal = 2.0 * torch.pi * torch.linalg.inv(graph_cell).mT
            graph_g = reciprocal_nvecs[graph_index].to(
                dtype=graph_positions.dtype
            ) @ reciprocal
            graph_g_sq = torch.sum(graph_g * graph_g, dim=1)
            if torch.any(graph_g_sq <= 0.0):
                raise ValueError("qe_vg_nvecs must not contain G=0")
            phase = graph_positions @ graph_g.mT
            cos_phase = torch.cos(phase)
            sin_phase = torch.sin(phase)

            source_real = graph_q[:, None] * cos_phase
            source_imag = graph_q[:, None] * sin_phase
            if graph_u is not None:
                u_dot_g = graph_u @ graph_g.mT
                source_real = source_real - u_dot_g * sin_phase
                source_imag = source_imag + u_dot_g * cos_phase
            if graph_quad is not None:
                q_g_sq = torch.einsum(
                    "ki,nij,kj->nk", graph_g, graph_quad, graph_g
                )
                source_real = source_real - 0.5 * q_g_sq * cos_phase
                source_imag = source_imag - 0.5 * q_g_sq * sin_phase

            source_pair = torch.stack(
                (
                    torch.sum(source_real, dim=0),
                    -torch.sum(source_imag, dim=0),
                ),
                dim=1,
            )
            if self.return_qe_vg:
                volume = torch.abs(torch.linalg.det(graph_cell))
                vg_weight = (
                    2.0 * self.les.ewald.norm_factor / volume / graph_g_sq
                )
                if self.qe_vg_apply_gaussian:
                    vg_weight = vg_weight * torch.exp(
                        -0.5 * self.les.ewald.sigma**2 * graph_g_sq
                    )
                source_pair = source_pair * vg_weight[:, None]
            reciprocal_parts.append(source_pair)
        if self.return_qe_vg:
            qe_vg = torch.cat(reciprocal_parts, dim=0)
        else:
            qe_sg = torch.cat(reciprocal_parts, dim=0)

    if self.return_qe_phi and les_result["split_phi_total"] is not None:
        # The split-response Ewald already evaluated permanent sources with
        # epsilon(G) and induced sources with the bare kernel.
        qe_phi = les_result["split_phi_total"]
    elif self.return_qe_phi and self.qe_phi_include_induced:
        # Alpha is a response coefficient: it generates an induced dipole
        # (and kappa can generate an induced charge).  Recompute phi from
        # those final sources so qe_phi represents the total source field.
        final_q = les_result["latent_charges"]
        final_u = les_result["latent_dipoles"]
        final_quad = les_result["latent_quads"]
        assert final_q is not None
        qe_phi = self.les.ewald.compute_phi_batched(
            r=les_positions,
            q=final_q,
            cell=cell_les.view(-1, 3, 3),
            batch=data["batch"],
            u=final_u,
            quad=final_quad,
        )
        if (
            not self.qe_phi_remove_self_interaction
            and self.les.ewald.remove_self_interaction
        ):
            phi_self_q = final_q
            if phi_self_q.dim() == 2 and phi_self_q.shape[1] == 1:
                phi_self_q = phi_self_q[:, 0]
            qe_phi = qe_phi + phi_self_q * (
                2.0
                * self.les.ewald.norm_factor
                / (self.les.ewald.sigma * (2.0 * torch.pi) ** 1.5)
            )
    les_energy_opt = les_result["E_lr"]
    if les_energy_opt is None:
        les_energy = torch.zeros_like(total_energy)
    else:
        les_energy = les_energy_opt
    total_energy += les_energy

    derivative_energy = inter_e + les_energy + volume_energy + cell_energy
    if self.use_split_efs_energy_heads:
        if compute_hessian or compute_edge_forces or compute_atomic_stresses:
            raise ValueError("Split E/F/stress heads do not support Hessians or edge forces")
        energy_f = derivative_energy + split_f
        energy_s = derivative_energy + split_s
        forces = None
        if compute_force:
            force_gradient = torch.autograd.grad(
                outputs=[energy_f], inputs=[positions],
                grad_outputs=[torch.ones_like(energy_f)],
                retain_graph=True, create_graph=training, allow_unused=True,
            )[0]
            forces = (
                -force_gradient if force_gradient is not None
                else torch.zeros_like(positions)
            )
        virials, stress = None, None
        if compute_stress or compute_virials:
            _, virials, stress, _, _, _ = get_outputs(
                energy=energy_s, positions=positions,
                displacement=displacement, vectors=vectors, cell=cell,
                training=training, compute_force=False,
                compute_virials=compute_virials, compute_stress=compute_stress,
            )
        hessian, edge_forces = None, None
        base_total_energy = total_energy
        total_energy = base_total_energy + split_e
    else:
        forces, virials, stress, hessian, edge_forces, _ = get_outputs(
            energy=derivative_energy,
            positions=positions,
            displacement=displacement,
            vectors=vectors,
            cell=cell,
            training=training,
            compute_force=compute_force,
            compute_virials=compute_virials,
            compute_stress=compute_stress,
            compute_hessian=compute_hessian,
            compute_edge_forces=compute_edge_forces,
        )

    atomic_virials: Optional[torch.Tensor] = None
    atomic_stresses: Optional[torch.Tensor] = None
    if compute_atomic_stresses and edge_forces is not None:
        atomic_virials, atomic_stresses = get_atomic_virials_stresses(
            edge_forces=edge_forces,
            edge_index=data["edge_index"],
            vectors=vectors,
            num_atoms=positions.shape[0],
            batch=data["batch"],
            cell=cell,
        )
    if not self.use_split_efs_energy_heads:
        base_total_energy = total_energy
    return {
        "energy": total_energy,
        "energy_e": total_energy,
        "energy_f": base_total_energy + split_f,
        "energy_s": base_total_energy + split_s,
        "node_energy": node_energy,
        "forces": forces,
        "edge_forces": edge_forces,
        "virials": virials,
        "stress": stress,
        "atomic_virials": atomic_virials,
        "atomic_stresses": atomic_stresses,
        "displacement": displacement,
        "hessian": hessian,
        "node_feats": node_feats_out,
        "node_volume_energy": node_volume_energy,
        "node_volume_energy_total": node_volume_energy_total,
        "volume_energy": volume_energy,
        "cell_energy": cell_energy,
        "bm2_volume_energy": bm2_volume_energy,
        "min_unit_volume": min_unit_volume,
        "les_energy": les_energy,
        "les_response_energy": les_result["response_energy"],
        "latent_charges": les_result["latent_charges"],
        "latent_permanent_charges": les_result["permanent_charges"],
        "latent_induced_charges": les_result["induced_charges"],
        "latent_reference_charges": reference_q,
        "latent_delta_charges": delta_q,
        "latent_dipoles": les_result["latent_dipoles"],
        "latent_permanent_dipoles": les_result["permanent_dipoles"],
        "latent_induced_dipoles": les_result["induced_dipoles"],
        "latent_kappas": les_kappa,
        "latent_alphas": les_result["latent_alphas"],
        "latent_quads": les_quad,
        "latent_permanent_quads": les_quad,
        "BEC": les_result["BEC"],
        "qe_phi": qe_phi,
        "qe_phi_total": qe_phi,
        "qe_phi_permanent": les_result["split_phi_permanent"],
        "qe_phi_induced": les_result["split_phi_induced"],
        "les_energy_permanent": les_result["split_energy_permanent"],
        "les_energy_cross": les_result["split_energy_cross"],
        "les_energy_induced": les_result["split_energy_induced"],
        "les_energy_external": les_result["split_energy_external"],
        "les_response_residual": les_result["split_response_residual"],
        "les_response_iterations": les_result["split_response_iterations"],
        "les_response_converged": les_result["split_response_converged"],
        "qe_vg": qe_vg,
        "qe_sg": qe_sg,
    }
