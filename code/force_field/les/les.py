import logging

import torch
from torch import nn
from typing import Dict, Any, Union, Optional

from .module import (
    Atomwise,
    Ewald,
    Ewald_vectorized,
    BEC,
    FixedCharges,
    AtomicAlpha,
)

__all__ = ['Les']

class Les(nn.Module):

    __constants__ = [
        'use_fixed_atomic_charges',
        'use_atomic_alpha',
        'use_atomwise',
        'use_epsilon_r_scaling',
        'num_response_iterations',
        'response_mixing',
        'response_tolerance',
        'fully_self_consistent',
        'scf_max_iterations',
        'use_split_response',
        'use_final_source_energy',
        'include_response_energy_cost',
        'response_energy_epsilon',
        'detach_induced_response_for_forces',
    ]
    def __init__(self, les_arguments: Union[Dict[str, Any], str] = {}):
        """
        LES model for long-range interations
        """
        super().__init__()

        if isinstance(les_arguments, str):
            import yaml
            with open(les_arguments, 'r') as file:
                les_arguments = yaml.safe_load(file)
                if les_arguments is None:
                    les_arguments = {}

        self._parse_arguments(les_arguments)

        self.atomwise: nn.Module = (
            Atomwise(
                n_layers=self.n_layers,
                n_hidden=self.n_hidden,
                add_linear_nn=self.add_linear_nn,
                output_scaling_factor=self.output_scaling_factor,
            )
            if self.use_atomwise
            else _DummyAtomwise()
        )

        if self.use_fixed_atomic_charges:
            self.fixed_charges = FixedCharges(normalization_factor=self.fixed_atomic_charges_scaling_factor)
        if self.use_atomic_alpha:
            self.atomic_alpha = AtomicAlpha()

        if self.is_periodic is not None:
            self.ewald = Ewald_vectorized( # torch.compile compatible
                sigma=self.sigma, # default 1.0
                dl=self.dl, # default 2.0
                is_periodic=self.is_periodic, # True: periodic, False: non-periodic
                N_max=self.N_max, # default 10, recommend N_max * dl > cell norm for accuracy
                remove_self_interaction=self.remove_self_interaction,
                remove_energy_self_interaction=self.remove_energy_self_interaction,
                remove_induced_charge_self_potential=self.remove_induced_charge_self_potential,
                remove_dipole_self_field=self.remove_dipole_self_field,
                use_epsilon_r_scaling=self.use_epsilon_r_scaling,
                neutralize_induced_charge=self.neutralize_induced_charge,
                )
            logging.info(
                "LES Ewald backend: vectorized (%s periodic), batch path enabled",
                self.is_periodic,
            )
        else:
            self.ewald = Ewald( # legacy module, not torch.compile compatible, supports mixed datasets
                sigma=self.sigma,
                dl=self.dl,
                remove_self_interaction=self.remove_self_interaction,
                remove_energy_self_interaction=self.remove_energy_self_interaction,
                remove_induced_charge_self_potential=self.remove_induced_charge_self_potential,
                remove_dipole_self_field=self.remove_dipole_self_field,
                use_epsilon_r_scaling=self.use_epsilon_r_scaling,
                neutralize_induced_charge=self.neutralize_induced_charge,
                )
            logging.info(
                "LES Ewald backend: legacy mixed-cell fallback (per-structure path)"
            )

        self.bec = BEC(
             remove_mean=self.remove_mean,
             epsilon_factor=self.epsilon_factor,
             )

    def _parse_arguments(self, les_arguments: Dict[str, Any]):
        """
        Parse arguments for LES model
        """
        self.n_layers = les_arguments.get('n_layers', 3)
        self.n_hidden = les_arguments.get('n_hidden', [32, 16])
        self.add_linear_nn = les_arguments.get('add_linear_nn', True)
        self.output_scaling_factor = les_arguments.get('output_scaling_factor', 0.1)

        self.sigma = les_arguments.get('sigma', 1.0)
        self.dl = les_arguments.get('dl', 2.0)
        self.remove_self_interaction = les_arguments.get('remove_self_interaction', True)
        # Backward compatible default: old configurations used one switch for
        # both energy and phi. New configurations can keep energy self removed
        # while retaining self in the reported atomic potential.
        self.remove_energy_self_interaction = les_arguments.get(
            'remove_energy_self_interaction', self.remove_self_interaction)
        # q_induced=-kappa*phi_response must not use the Gaussian charge
        # potential centered on the same atom. This response convention is
        # independent of whether the final reported phi keeps that self term.
        self.remove_induced_charge_self_potential = les_arguments.get(
            'remove_induced_charge_self_potential', True)
        # The local field driving an induced dipole must exclude the field of
        # the dipole centered on that same atom. Keep this independent from the
        # energy/potential self convention.
        self.remove_dipole_self_field = les_arguments.get(
            'remove_dipole_self_field', True)


        self.is_periodic = les_arguments.get('is_periodic', None) # set is_periodic (True/False) to use the vectorized, torch.compile
        self.N_max = les_arguments.get('N_max', 10)

        self.remove_mean = les_arguments.get('remove_mean', True)
        self.epsilon_factor = les_arguments.get('epsilon_factor', 1.)
        self.use_atomwise = les_arguments.get('use_atomwise', False)
        self.use_fixed_atomic_charges = les_arguments.get('use_fixed_atomic_charges', False)
        self.fixed_atomic_charges_scaling_factor = les_arguments.get('fixed_atomic_charges_scaling_factor', 0.5)
        self.use_atomic_alpha = les_arguments.get('use_atomic_alpha', False)
        self.use_epsilon_r_scaling = les_arguments.get('use_epsilon_r_scaling', False)
        self.neutralize_induced_charge = les_arguments.get('neutralize_induced_charge', False)
        self.num_response_iterations = int(
            les_arguments.get('num_response_iterations', 1)
        )
        if self.num_response_iterations < 1:
            raise ValueError('num_response_iterations must be at least 1')
        # Linear mixing applies between successive fixed-point responses.  The
        # first response remains the historical one-step result; beta=1 keeps
        # the previous unrelaxed iteration exactly.
        self.response_mixing = float(
            les_arguments.get('response_mixing', 1.0)
        )
        if self.response_mixing <= 0.0 or self.response_mixing > 1.0:
            raise ValueError('response_mixing must satisfy 0 < beta <= 1')
        self.response_tolerance = float(
            les_arguments.get('response_tolerance', 0.0)
        )
        if self.response_tolerance < 0.0:
            raise ValueError('response_tolerance must be nonnegative')
        # Optional true fixed-point solve for the ordinary (non-split) Ewald
        # path.  The existing finite expansion remains the default; when this
        # flag is enabled, scf_max_iterations is only a safety cap and
        # response_tolerance is the stopping criterion.
        self.fully_self_consistent = bool(
            les_arguments.get('fully_self_consistent', False)
        )
        self.scf_max_iterations = int(
            les_arguments.get('scf_max_iterations', 256)
        )
        if self.scf_max_iterations < 1:
            raise ValueError('scf_max_iterations must be at least 1')
        # Experimental source separation: epsilon(G) acts on permanent q/u/Q,
        # while induced sources interact through a bare kernel.
        self.use_split_response = bool(
            les_arguments.get('use_split_response', False)
        )
        # Keep the historical response-energy path by default.  When enabled,
        # E_lr is recomputed after the induced response has been added to the
        # permanent source, so it uses the same q/u/Q source as final phi.
        self.use_final_source_energy = les_arguments.get(
            'use_final_source_energy', False)
        self.include_response_energy_cost = les_arguments.get(
            'include_response_energy_cost', False)
        self.response_energy_epsilon = float(
            les_arguments.get('response_energy_epsilon', 1.0e-12))
        # Evaluation diagnostic: keep the finite-step induced q/u values in
        # E_lr, but stop their implicit coordinate derivative.  This removes
        # (dE/dx_n)(dx_n/dR), while retaining the explicit force at fixed x_n.
        self.detach_induced_response_for_forces = bool(
            les_arguments.get('detach_induced_response_for_forces', False))
        if self.include_response_energy_cost and not self.use_final_source_energy:
            raise ValueError(
                'include_response_energy_cost requires use_final_source_energy')
        if self.detach_induced_response_for_forces and not self.use_final_source_energy:
            raise ValueError(
                'detach_induced_response_for_forces requires use_final_source_energy')
        if self.response_energy_epsilon <= 0.0:
            raise ValueError('response_energy_epsilon must be positive')

    def __setstate__(self, state: Dict[str, Any]):
        # Backward compatibility
        for key, default in {
            'use_atomwise': False,
            'use_fixed_atomic_charges': False,
            'use_atomic_alpha': False,
            'use_epsilon_r_scaling': False,
            'is_periodic': None,
            'N_max': 10,
            'neutralize_induced_charge': False,
            'num_response_iterations': 1,
            'response_mixing': 1.0,
            'response_tolerance': 0.0,
            'fully_self_consistent': False,
            'scf_max_iterations': 256,
            'use_split_response': False,
            'use_final_source_energy': False,
            'include_response_energy_cost': False,
            'response_energy_epsilon': 1.0e-12,
            'detach_induced_response_for_forces': False,
            # Full-module checkpoints predate the independent switch. Apply
            # the new response-field convention when loading them.
            'remove_energy_self_interaction': state.get(
                'remove_self_interaction', True),
            'remove_induced_charge_self_potential': True,
            'remove_dipole_self_field': True,
        }.items():
            state.setdefault(key, default)
        super().__setstate__(state)

    def forward(self,
               positions: torch.Tensor, # [n_atoms, 3]
               cell: torch.Tensor, # [batch_size, 3, 3]
               e_ext: Optional[torch.Tensor]= None,
               desc: Optional[torch.Tensor]= None, # [n_atoms, n_features]
               latent_charges: Optional[torch.Tensor] = None, # [n_atoms, ]
               latent_dipoles: Optional[torch.Tensor] = None, # [n_atoms, 3]
               latent_quads: Optional[torch.Tensor] = None, # [n_atoms, 3, 3]
               latent_kappas: Optional[torch.Tensor] = None, # [n_atoms, ]
               latent_alphas: Optional[torch.Tensor] = None, # [n_atoms, ]
               atomic_numbers: Optional[torch.Tensor] = None, # [n_atoms, ]
               batch: Optional[torch.Tensor] = None,
               compute_energy: bool = True,
               compute_field: bool = False,
               compute_bec: bool = False,
               bec_output_index: Optional[int] = None, # option to compute BEC components along only one direction
               ) -> Dict[str, Optional[torch.Tensor]]:
        # check the input shapes
        if batch is None:
            batch = torch.zeros(positions.shape[0], dtype=torch.int64, device=positions.device)

        if latent_charges is not None:
            # check the shape of latent charges
            assert latent_charges.shape[0] == positions.shape[0]
        elif desc is not None and latent_charges is None:
            if not self.use_atomwise:
                raise ValueError("desc must be provided and use_atomwise must be True if latent_charges is not provided")
            # compute the latent charges
            assert desc.shape[0] == positions.shape[0]
            latent_charges = self.atomwise(desc, batch)
        else:
            raise ValueError("Either desc or latent_charges must be provided")

        if atomic_numbers is not None and self.use_fixed_atomic_charges:
            latent_charges = latent_charges + self.fixed_charges(atomic_numbers)

        if atomic_numbers is not None and self.use_atomic_alpha and latent_alphas is not None:
            baseline_alphas = self.atomic_alpha(atomic_numbers)
            #print(f'baseline_alphas: {baseline_alphas}')
            if latent_alphas.dim() == 1:
                latent_alphas = latent_alphas + baseline_alphas
            elif latent_alphas.dim() == 3:
                latent_alphas = latent_alphas + baseline_alphas[:,None,None] * torch.eye(3, device=baseline_alphas.device).unsqueeze(0) # [n_atoms, 3, 3]

        permanent_charges = latent_charges
        permanent_dipoles = latent_dipoles

        response_energy = torch.jit.annotate(Optional[torch.Tensor], None)
        split_phi_permanent = torch.jit.annotate(Optional[torch.Tensor], None)
        split_phi_induced = torch.jit.annotate(Optional[torch.Tensor], None)
        split_phi_total = torch.jit.annotate(Optional[torch.Tensor], None)
        split_energy_permanent = torch.jit.annotate(Optional[torch.Tensor], None)
        split_energy_cross = torch.jit.annotate(Optional[torch.Tensor], None)
        split_energy_induced = torch.jit.annotate(Optional[torch.Tensor], None)
        split_energy_external = torch.jit.annotate(Optional[torch.Tensor], None)
        split_response_residual = torch.jit.annotate(Optional[torch.Tensor], None)
        split_response_iterations = torch.jit.annotate(Optional[torch.Tensor], None)
        split_response_converged = torch.jit.annotate(Optional[torch.Tensor], None)

        # compute the long-range interactions
        if compute_energy:
            if self.use_split_response:
                split_result = self.ewald.compute_split_response(
                    q=latent_charges,
                    u=latent_dipoles,
                    quad=latent_quads,
                    kappa=latent_kappas,
                    alpha=latent_alphas,
                    r=positions,
                    cell=cell,
                    batch=batch,
                    e_ext=e_ext,
                    max_iterations=self.num_response_iterations,
                    mixing=self.response_mixing,
                    tolerance=self.response_tolerance,
                    response_energy_epsilon=self.response_energy_epsilon,
                )
                E_lr = split_result['pot']
                q_induced = split_result['q_induced']
                u_induced = split_result['u_induced']
                split_phi_permanent = split_result['phi_permanent']
                split_phi_induced = split_result['phi_induced']
                split_phi_total = split_result['phi_total']
                split_energy_permanent = split_result['energy_permanent']
                split_energy_cross = split_result['energy_cross']
                split_energy_induced = split_result['energy_induced']
                split_energy_external = split_result['energy_external']
                response_energy = split_result['energy_response']
                split_response_residual = split_result['response_residual']
                split_response_iterations = split_result['response_iterations']
            else:
                E_lr, q_induced, u_induced = self.ewald(q=latent_charges,
                                  u=latent_dipoles,
                                  kappa=latent_kappas,
                                  alpha=latent_alphas,
                                  quad=latent_quads,
                                  r=positions,
                                  cell=cell,
                                  batch=batch,
                                  compute_field=compute_field,
                                  e_ext = e_ext,
                                  )

                if self.fully_self_consistent:
                    # Solve x = F(x), where x is the induced q/u source.  The
                    # first Ewald call gives F(0), preserving the historical
                    # one-pass result.  Subsequent calls use the mixed source;
                    # convergence is measured on the actual mixed update.
                    response_residual = latent_charges.new_zeros(())
                    if latent_kappas is not None:
                        response_residual = torch.maximum(
                            response_residual, q_induced.abs().max()
                        )
                    if latent_alphas is not None:
                        response_residual = torch.maximum(
                            response_residual, u_induced.abs().max()
                        )
                    response_iterations = 1
                    while (
                        response_iterations < self.scf_max_iterations
                        and (
                            self.response_tolerance <= 0.0
                            or bool(response_residual.detach() > self.response_tolerance)
                        )
                    ):
                        previous_q_induced = q_induced
                        previous_u_induced = u_induced
                        response_charges = latent_charges
                        if latent_kappas is not None:
                            response_charges = latent_charges + q_induced

                        response_dipoles = torch.jit.annotate(
                            Optional[torch.Tensor], latent_dipoles
                        )
                        if latent_alphas is not None:
                            if latent_dipoles is not None:
                                if latent_dipoles.dim() == 2 and u_induced.dim() == 3:
                                    response_dipoles = latent_dipoles.unsqueeze(1) + u_induced
                                else:
                                    assert latent_dipoles.shape == u_induced.shape, \
                                        'latent_dipoles dimension error'
                                    response_dipoles = latent_dipoles + u_induced
                            else:
                                response_dipoles = u_induced

                        E_lr, next_q_induced, next_u_induced = self.ewald(
                            q=response_charges,
                            u=response_dipoles,
                            kappa=latent_kappas,
                            alpha=latent_alphas,
                            quad=latent_quads,
                            r=positions,
                            cell=cell,
                            batch=batch,
                            compute_field=compute_field,
                            e_ext=e_ext,
                        )
                        # Check the un-mixed fixed-point residual F(x)-x.  The
                        # mixed update is only a stabilizer and must not change
                        # the meaning of the convergence tolerance.
                        response_residual = latent_charges.new_zeros(())
                        if latent_kappas is not None:
                            response_residual = torch.maximum(
                                response_residual,
                                (next_q_induced - previous_q_induced).abs().max(),
                            )
                            q_induced = previous_q_induced + self.response_mixing * (
                                next_q_induced - previous_q_induced)
                        else:
                            q_induced = next_q_induced
                        if latent_alphas is not None:
                            response_residual = torch.maximum(
                                response_residual,
                                (next_u_induced - previous_u_induced).abs().max(),
                            )
                            u_induced = previous_u_induced + self.response_mixing * (
                                next_u_induced - previous_u_induced)
                        else:
                            u_induced = next_u_induced
                        response_iterations += 1
                    split_response_residual = response_residual.view(1)
                    split_response_iterations = torch.tensor(
                        [response_iterations], device=positions.device, dtype=torch.long
                    )
                    response_converged = True
                    if latent_kappas is not None or latent_alphas is not None:
                        response_converged = (
                            self.response_tolerance > 0.0
                            and bool(response_residual.detach() <= self.response_tolerance)
                        )
                    split_response_converged = torch.tensor(
                        [response_converged], device=positions.device, dtype=torch.bool
                    )
                else:
                    # Historical finite response expansion.  Keep this branch
                    # byte-for-byte in spirit: no tolerance-based early stop.
                    for _ in range(1, self.num_response_iterations):
                        previous_q_induced = q_induced
                        previous_u_induced = u_induced
                        response_charges = latent_charges
                        if latent_kappas is not None:
                            response_charges = latent_charges + q_induced

                        response_dipoles = torch.jit.annotate(
                            Optional[torch.Tensor], latent_dipoles
                        )
                        if latent_alphas is not None:
                            if latent_dipoles is not None:
                                if latent_dipoles.dim() == 2 and u_induced.dim() == 3:
                                    response_dipoles = latent_dipoles.unsqueeze(1) + u_induced
                                else:
                                    assert latent_dipoles.shape == u_induced.shape, \
                                        'latent_dipoles dimension error'
                                    response_dipoles = latent_dipoles + u_induced
                            else:
                                response_dipoles = u_induced

                        E_lr, next_q_induced, next_u_induced = self.ewald(
                            q=response_charges,
                            u=response_dipoles,
                            kappa=latent_kappas,
                            alpha=latent_alphas,
                            quad=latent_quads,
                            r=positions,
                            cell=cell,
                            batch=batch,
                            compute_field=compute_field,
                            e_ext=e_ext,
                        )
                        if latent_kappas is not None:
                            q_induced = previous_q_induced + self.response_mixing * (
                                next_q_induced - previous_q_induced)
                        else:
                            q_induced = next_q_induced
                        if latent_alphas is not None:
                            u_induced = previous_u_induced + self.response_mixing * (
                                next_u_induced - previous_u_induced)
                        else:
                            u_induced = next_u_induced
        else:
            E_lr, q_induced, u_induced = None, None, None

        if latent_alphas is not None and u_induced is not None:
            if latent_dipoles is not None:
                if latent_dipoles.dim() == 2 and u_induced.dim() == 3:
                    latent_dipoles = latent_dipoles.unsqueeze(1) # [n_node, 1, 3]
                assert latent_dipoles.shape == u_induced.shape, f'latent_dipoles dimension error'
                latent_dipoles = latent_dipoles + u_induced
            else:
                latent_dipoles = u_induced

        if latent_kappas is not None and q_induced is not None:
            latent_charges = latent_charges + q_induced

        if compute_energy and self.use_final_source_energy and not self.use_split_response:
            # The response Ewald calls above are only used to obtain induced
            # q/u.  Recompute the long-range source energy from the final
            # permanent+induced source, without applying the response again.
            # This is the energy counterpart of the final phi calculation in
            # MACELES and removes the old source mismatch when enabled.
            energy_charges = latent_charges
            energy_dipoles = torch.jit.annotate(
                Optional[torch.Tensor], latent_dipoles)
            response_q_for_cost = torch.jit.annotate(
                Optional[torch.Tensor], q_induced)
            response_u_for_cost = torch.jit.annotate(
                Optional[torch.Tensor], u_induced)
            if self.detach_induced_response_for_forces:
                if latent_kappas is not None and q_induced is not None:
                    detached_q_induced = q_induced.detach()
                    energy_charges = permanent_charges + detached_q_induced
                    response_q_for_cost = detached_q_induced
                if latent_alphas is not None and u_induced is not None:
                    detached_u_induced = u_induced.detach()
                    response_u_for_cost = detached_u_induced
                    if permanent_dipoles is None:
                        energy_dipoles = detached_u_induced
                    elif permanent_dipoles.dim() == 2 and detached_u_induced.dim() == 3:
                        energy_dipoles = (
                            permanent_dipoles.unsqueeze(1) + detached_u_induced)
                    else:
                        assert permanent_dipoles.shape == detached_u_induced.shape, \
                            'permanent_dipoles dimension error'
                        energy_dipoles = permanent_dipoles + detached_u_induced

            E_lr, _, _ = self.ewald(
                q=energy_charges,
                u=energy_dipoles,
                kappa=None,
                alpha=None,
                quad=latent_quads,
                r=positions,
                cell=cell,
                batch=batch,
                compute_field=False,
                e_ext=None,
            )

            if self.include_response_energy_cost:
                response_cost_per_atom = torch.zeros(
                    positions.shape[0],
                    device=positions.device,
                    dtype=positions.dtype,
                )

                if latent_kappas is not None and response_q_for_cost is not None:
                    safe_kappas = torch.clamp(
                        latent_kappas, min=self.response_energy_epsilon)
                    if response_q_for_cost.dim() == 1:
                        assert safe_kappas.dim() == 1, \
                            'scalar induced charge requires scalar kappa'
                        response_cost_per_atom = response_cost_per_atom + 0.5 * (
                            response_q_for_cost.square() / safe_kappas)
                    else:
                        if safe_kappas.dim() == 1:
                            safe_kappas = safe_kappas.unsqueeze(1)
                        response_cost_per_atom = response_cost_per_atom + 0.5 * (
                            response_q_for_cost.square() / safe_kappas).sum(dim=1)

                if latent_alphas is not None and response_u_for_cost is not None:
                    if latent_alphas.dim() == 1:
                        safe_alphas = torch.clamp(
                            latent_alphas, min=self.response_energy_epsilon)
                        if response_u_for_cost.dim() == 2:
                            response_cost_per_atom = response_cost_per_atom + 0.5 * (
                                response_u_for_cost.square().sum(dim=1) / safe_alphas)
                        else:
                            response_cost_per_atom = response_cost_per_atom + 0.5 * (
                                response_u_for_cost.square().sum(dim=2)
                                / safe_alphas.unsqueeze(1)).sum(dim=1)
                    elif latent_alphas.dim() == 2:
                        safe_alphas = torch.clamp(
                            latent_alphas, min=self.response_energy_epsilon)
                        assert response_u_for_cost.dim() == 3, \
                            'channel alpha requires channel induced dipoles'
                        response_cost_per_atom = response_cost_per_atom + 0.5 * (
                            response_u_for_cost.square().sum(dim=2) / safe_alphas).sum(dim=1)
                    elif latent_alphas.dim() == 3:
                        assert response_u_for_cost.dim() == 2, \
                            'anisotropic alpha requires vector induced dipoles'
                        eye = torch.eye(
                            3, device=positions.device, dtype=positions.dtype)
                        regularized_alphas = latent_alphas + (
                            self.response_energy_epsilon * eye.unsqueeze(0))
                        alpha_inv_u = torch.linalg.solve(
                            regularized_alphas,
                            response_u_for_cost.unsqueeze(2)).squeeze(2)
                        response_cost_per_atom = response_cost_per_atom + 0.5 * (
                            response_u_for_cost * alpha_inv_u).sum(dim=1)
                    else:
                        assert latent_alphas.dim() == 4 and response_u_for_cost.dim() == 3, \
                            'channel anisotropic alpha dimension error'
                        eye = torch.eye(
                            3, device=positions.device, dtype=positions.dtype)
                        regularized_alphas = latent_alphas + (
                            self.response_energy_epsilon
                            * eye.unsqueeze(0).unsqueeze(0))
                        alpha_inv_u = torch.linalg.solve(
                            regularized_alphas,
                            response_u_for_cost.unsqueeze(3),
                        ).squeeze(3)
                        response_cost_per_atom = response_cost_per_atom + 0.5 * (
                            response_u_for_cost * alpha_inv_u).sum(dim=2).sum(dim=1)

                response_energy = torch.zeros_like(E_lr)
                response_energy.scatter_add_(0, batch, response_cost_per_atom)
                E_lr = E_lr + response_energy

        # compute the BEC
        if compute_bec:
            bec = self.bec(q=latent_charges,
                           u=latent_dipoles,
                           r=positions,
                           cell=cell,
                           batch=batch,
                           output_index=bec_output_index,
		           )
        else:
            bec = None

        output = {
            'E_lr': E_lr,
            'latent_charges': latent_charges,
            'latent_dipoles': latent_dipoles,
            'permanent_charges': permanent_charges,
            'permanent_dipoles': permanent_dipoles,
            'induced_charges': q_induced,
            'induced_dipoles': u_induced,
            'latent_quads': latent_quads,
            'latent_alphas': latent_alphas,
            'response_energy': response_energy,
            'split_phi_permanent': split_phi_permanent,
            'split_phi_induced': split_phi_induced,
            'split_phi_total': split_phi_total,
            'split_energy_permanent': split_energy_permanent,
            'split_energy_cross': split_energy_cross,
            'split_energy_induced': split_energy_induced,
            'split_energy_external': split_energy_external,
            'split_response_residual': split_response_residual,
            'split_response_iterations': split_response_iterations,
            'split_response_converged': split_response_converged,
            'BEC': bec,
            }
        return output

class _DummyAtomwise(nn.Module):
    def forward(self, desc: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        raise ValueError("set use_atomwise to True to use Atomwise module")
