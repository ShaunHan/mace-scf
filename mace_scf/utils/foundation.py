import inspect
import logging
from copy import deepcopy

import ase.io
import mace.modules
import numpy as np
import torch
from e3nn import o3
from graph_longrange.energy import GTOElectrostaticEnergy
from graph_longrange.features import GTOElectrostaticFeatures
from mace import data
from mace.tools import AtomicNumberTable, torch_geometric
from mace.tools.scatter import scatter_sum

from mace_scf.electrostatics.potential_response import (PotentialResponse, initialize_potential_response,
                                                         reserve_solvers)
from mace_scf.electrostatics.loss import WeightedLoss


def build_potential_response(args, model_config, train_loader, atomic_energies):
    reserve_solvers(args.device)
    foundation, vector_layers = None, None
    if args.foundation_model:
        foundation = torch.load(args.foundation_model, map_location='cpu', weights_only=False)
        foundation = foundation.to(dtype=torch.get_default_dtype())
        if abs(float(foundation.r_max)-float(args.r_max)) > 1.e-8:
            raise ValueError('r_max must be the r_max of the foundation model')
        if len(getattr(foundation, 'heads', ['Default'])) != 1:
            select_head(foundation, args.foundation_head)
        model_config.update(hidden_irreps=o3.Irreps(str(foundation.products[0].linear.irreps_out)),
                            num_interactions=len(foundation.interactions))
        # A foundation model of plain MACE (MACE-MP, MATPES, OMAT) keeps scalars alone in its last layer: the
        # response reads its vectors from the layers that have them.
        vector_layers = sum(o3.Irrep('1o') in [ir for _, ir in o3.Irreps(str(product.linear.irreps_out))]
                            for product in foundation.products)
        mean, std = 0., 1.
    elif args.scaling == 'no_scaling':
        # the energy zeros of condition_energy take the mean
        mean, std = 0., 1.
    else:
        mean, std = mace.modules.scaling_classes[args.scaling](train_loader, atomic_energies)
    model = PotentialResponse(
        **model_config,
        interaction_cls_first=mace.modules.interaction_classes[args.interaction_first],
        atomic_inter_scale=std,
        atomic_inter_shift=mean,
        density_width=args.atomic_multipoles_smearing_width,
        max_l=args.atomic_multipoles_max_l,
        kspace_cutoff_factor=args.kspace_cutoff_factor,
        fermi_level_offset=args.fermi_level_offset,
        # A magnetization density label in the info_keys makes the model one of spin-polarized data.
        spin_polarized=any('fourier_magnetization_density' in head.get('info_keys', {})
                           for head in args.heads.values()),
        vector_layers=vector_layers,
    ).to(args.device)
    if foundation is not None:
        adopt_foundation(model, foundation)
    if args.enable_cueq:
        # Before the passes over training frames below: their forces would hold the tensor products of e3nn on every
        # edge, far more memory than the fused convolution with which the model trains.
        accelerate_backbone(model, args.device)
    initialize_potential_response(model, args, train_loader, args.device)
    if foundation is not None:
        start_energy_readouts(model, train_loader, args)
    condition_energy(model, train_loader, args.device)
    if args.foundation_model and args.multiheads_finetuning:
        install_replay_head(model, foundation, args)
    return model


def select_head(foundation, name):
    """The head foundation_head of a foundation model with several heads (MACE-MH): its energy zeros, scale and
    shift, and its part of the readouts, cut as in MACE's remove_pt_head."""
    heads = list(foundation.heads)
    if name not in heads:
        raise ValueError(f'foundation_head must be one of {heads}')
    count, index = len(heads), heads.index(name)
    for layer, readout in enumerate(foundation.readouts):
        if hasattr(readout, 'linear'):
            selected = type(readout)(readout.linear.irreps_in, o3.Irreps('0e'))
            selected.linear.weight.data = readout.linear.weight.data.reshape(-1, count)[:, index].clone()
        else:
            width = readout.linear_1.irreps_out.dim//count
            selected = type(readout)(readout.linear_1.irreps_in, o3.Irreps(f'{width}x0e'),
                                     readout.non_linearity.acts[0].f, o3.Irreps('0e'))
            selected.linear_1.weight.data = readout.linear_1.weight.data.reshape(-1, count, width)[:, index].reshape(-1)
            selected.linear_2.weight.data = readout.linear_2.weight.data.reshape(count, width, count)[index, :, index]/count**.5
        foundation.readouts[layer] = selected
    foundation.atomic_energies_fn.atomic_energies = foundation.atomic_energies_fn.atomic_energies[index:index+1].clone()
    foundation.scale_shift.scale = foundation.scale_shift.scale[index:index+1].clone()
    foundation.scale_shift.shift = foundation.scale_shift.shift[index:index+1].clone()
    foundation.heads = [name]
    logging.info(f'Head {name} of the foundation model selected, of {heads}')


def adopt_foundation(model, foundation):
    """The backbone and energy readouts of the foundation, its element basis kept by a one-hot map."""
    source = foundation.atomic_numbers.tolist()
    target = model.atomic_numbers.tolist()
    if set(target)-set(source):
        raise ValueError(f'The foundation model has no elements {sorted(set(target)-set(source))}')
    mapping = torch.zeros(len(target), len(source))
    for i, z in enumerate(target):
        mapping[i, source.index(z)] = 1.
    device = model.atomic_numbers.device
    model.register_buffer('foundation_element_map', mapping.to(device))
    model.register_buffer('foundation_atomic_numbers', foundation.atomic_numbers.clone().to(device))
    model.use_reduced_cg = bool(getattr(foundation, 'use_reduced_cg', False))
    for name in ('node_embedding', 'radial_embedding', 'spherical_harmonics', 'interactions', 'products',
                 'readouts', 'scale_shift'):
        setattr(model, name, deepcopy(getattr(foundation, name)).to(device))
    model.radial_embedding.requires_grad_(False)
    # the screened nuclear repulsion of the foundation, if it has one, and none of the model's own otherwise
    model.pair_repulsion = bool(getattr(foundation, 'pair_repulsion', False))
    if model.pair_repulsion:
        model.pair_repulsion_fn = deepcopy(foundation.pair_repulsion_fn).to(device)
    model.read_layers()
    logging.info(f'Foundation backbone and energy readouts adopted, {len(source)} elements'
                 + (', with its pair repulsion' if model.pair_repulsion else ''))


def starting_errors(model, loader, device, forces=False):
    """The model on 64 evenly spaced training frames: the least squares fit of energy zeros by element to its
    energy errors per atom, with the weights of the energy loss, those errors (eV) before and after the fit, and
    with forces the squared force errors of all atoms (eV/A)."""
    fractions, residuals, weights, squares = [], [], [], []
    dataset = loader.dataset
    panel = torch.linspace(0, len(dataset)-1, min(len(dataset), 64)).round().long().unique().tolist()
    for batch in torch_geometric.dataloader.DataLoader([dataset[i] for i in panel], batch_size=loader.batch_size,
                                                       shuffle=False):
        batch = batch.to(device)
        with torch.set_grad_enabled(forces):
            output = model(batch.to_dict(), compute_force=forces)
        counts = scatter_sum(batch.node_attrs, batch.batch, dim=0)
        size = counts.sum(-1)
        fractions.append(counts/size[:, None])
        residuals.append((batch.energy-output['energy'].detach())/size)
        weights.append(batch.weight*batch.energy_weight)
        if forces:
            squares.append((batch.forces-output['forces'].detach()).square().reshape(-1).cpu())
    a, b, w = torch.cat(fractions).cpu(), torch.cat(residuals).cpu(), torch.cat(weights).cpu()
    a, b, w = a[w > 0], b[w > 0], w[w > 0].sqrt()
    delta = torch.linalg.lstsq(a*w[:, None], (b*w)[:, None], driver='gelsd').solution[:, 0]
    return delta, b, b-a@delta, torch.cat(squares) if forces else None


def start_energy_readouts(model, loader, args):
    """Whether a finetune starts from the energy readouts of its foundation or from none.

    The readouts of a foundation belong to its own electrostatics and reference calculations. Where they describe
    the data they are a head start. Where they do not (a foundation of molecules on dense crystals), the energies
    start tens of eV per atom off, and training repairs that only where its frames are. Both starts are measured
    on the frames of starting_errors, the energy zeros fitted for each: the energy per atom and force terms of the
    first training stage, with the readouts as adopted and with the last layer of each at zero, which leaves the
    energy zeros and the electrostatics. The start with the smaller loss is kept.
    """
    terms = args.train_schedule[0]['loss']
    energy_weight, forces_weight = (float(terms.get(key, {'weight': 0.})['weight'])
                                    for key in ('energy_per_atom', 'forces'))
    last = [parameter for readout in model.readouts
            for parameter in [child for child in readout.children() if list(child.parameters())][-1].parameters()]
    adopted = [parameter.detach().clone() for parameter in last]
    starts = []
    for zero in (False, True):
        if zero:
            for parameter in last:
                parameter.data.zero_()
        _, _, energies, squares = starting_errors(model, loader, args.device, forces=True)
        energy, force = float(energies.square().mean()), float(squares.mean())
        starts.append((energy_weight*energy+forces_weight*force, energy**.5*1e3, force**.5*1e3, len(energies)))
    keep = starts[0][0] <= starts[1][0]
    if keep:
        for parameter, value in zip(last, adopted):
            parameter.data.copy_(value)
    logging.info(f'Energy readouts of the foundation on {starts[0][3]} training frames, energy zeros fitted: '
                 f'energy per atom {starts[0][1]:.1f} meV and forces {starts[0][2]:.1f} meV / A with them, '
                 f'{starts[1][1]:.1f} meV and {starts[1][2]:.1f} meV / A with their last layers at zero; '
                 + ('they are kept' if keep else 'the training starts with their last layers at zero'))


@torch.no_grad()
def condition_energy(model, loader, device):
    """Starting energy zeros by element: the least squares fit of the energies per atom of 64 evenly spaced
    training frames, with the weights of the energy loss. The model trains them further.
    """
    delta, before, after, _ = starting_errors(model, loader, device)
    model.atomic_energies_fn.atomic_energies.add_(delta.to(device).reshape_as(model.atomic_energies_fn.atomic_energies))
    logging.info(f'Energy zeros shifted by {delta.tolist()} eV, from {len(before)} training frames: energy per atom '
                 f'{float(before.square().mean().sqrt())*1e3:.1f} -> {float(after.square().mean().sqrt())*1e3:.1f} meV')


class FusedConvolution(torch.nn.Module):
    """The CuEq tensor product and scatter of an interaction as one CUDA kernel, the unfused map on the CPU."""

    def __init__(self, unfused, dtype):
        super().__init__()
        import cuequivariance as cue
        import cuequivariance_torch as cuet
        descriptor = cue.descriptors.channelwise_tensor_product(unfused.irreps_in1, unfused.irreps_in2,
                                                                unfused.irreps_out)
        polynomial = descriptor.flatten_coefficient_modes().squeeze_modes().polynomial
        self.fused = cuet.SegmentedPolynomial(polynomial, math_dtype=dtype, method='uniform_1d')
        self.weight_numel = polynomial.operands[0].size
        self.unfused = unfused

    def forward(self, node_feats, edge_attrs, weights, edge_index):
        sender, receiver = edge_index
        if node_feats.device.type == 'cuda':
            return self.fused([weights, node_feats, edge_attrs], {1: sender}, {0: node_feats}, {0: receiver})[0]
        messages = self.unfused(node_feats[sender], edge_attrs, weights)
        return scatter_sum(messages, receiver, dim=0, dim_size=len(node_feats))


def accelerate_backbone(model, device):
    """Interactions and products in the CuEq ir_mul layout, with MACE's own weight transfer."""
    if model.layout == 'ir_mul':
        return
    from mace.cli.convert_e3nn_cueq import transfer_weights
    from mace.modules import EquivariantProductBasisBlock
    from mace.modules.wrapper_ops import CuEquivarianceConfig
    if torch.device(device).type == 'cuda':
        import cuequivariance_ops_torch  # noqa: F401, without it CuEq runs slower than e3nn
    dtype = next(model.parameters()).dtype
    config = CuEquivarianceConfig(enabled=True, layout='ir_mul', group='O3_e3nn', optimize_all=True,
                                  conv_fusion=False)
    reduced = bool(getattr(model, 'use_reduced_cg', False))
    source, target = torch.nn.Module(), torch.nn.Module()
    source.interactions, source.products = model.interactions, model.products
    target.interactions, target.products = torch.nn.ModuleList(), torch.nn.ModuleList()
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        with torch.random.fork_rng(devices=[]):
            for interaction, product in zip(source.interactions, source.products):
                options = {name: getattr(interaction, name) for name in (
                    'node_attrs_irreps', 'node_feats_irreps', 'edge_attrs_irreps', 'edge_feats_irreps',
                    'target_irreps', 'hidden_irreps', 'radial_MLP')}
                target.interactions.append(type(interaction)(
                    **options, avg_num_neighbors=float(interaction.avg_num_neighbors),
                    edge_irreps=getattr(interaction, 'edge_irreps', None), cueq_config=config))
                contraction = product.symmetric_contractions
                correlation = len(contraction.contractions[0].weights)+1
                target.products.append(EquivariantProductBasisBlock(
                    node_feats_irreps=contraction.irreps_in, target_irreps=o3.Irreps(str(product.linear.irreps_out)),
                    correlation=correlation, use_sc=product.use_sc, num_elements=interaction.node_attrs_irreps.dim,
                    use_agnostic_product=getattr(product, 'use_agnostic_product', False), use_reduced_cg=reduced,
                    cueq_config=config))
            target.to(device=device, dtype=dtype)
            # MACE-POLAR keeps every irrep in its last layer, a foundation model of plain MACE scalars alone
            first, last = (o3.Irreps(str(product.linear.irreps_out)) for product in (source.products[0],
                                                                                    source.products[-1]))
            transfer_weights(source, target, first.lmax, correlation, len(source.products), reduced,
                             len(last) == len(first))
            if torch.device(device).type == 'cuda':
                for interaction in target.interactions:
                    interaction.conv_tp = FusedConvolution(interaction.conv_tp, dtype).to(device)
                    interaction.conv_fusion = True
    finally:
        torch.set_default_dtype(default)
    for old, new in zip(list(source.interactions)+list(source.products), list(target.interactions)+list(target.products)):
        new.requires_grad_(any(p.requires_grad for p in old.parameters()))
    model.interactions, model.products = target.interactions, target.products
    model.layout = 'ir_mul'
    logging.info('CuEquivariance backbone: ir_mul layout, fused CUDA convolution')


class ReplayInteraction(torch.nn.Module):
    """A shared CuEq interaction fed with the e3nn features of the replay head."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        irreps = o3.Irreps(str(block.node_feats_irreps))
        indices = [torch.arange(sl.start, sl.stop).reshape(ir.dim, mul).T.flatten()
                   for (mul, ir), sl in zip(irreps, irreps.slices())]
        self.register_buffer('to_cueq', torch.argsort(torch.cat(indices)))

    def forward(self, node_feats, **kwargs):
        return self.block(node_feats=node_feats[..., self.to_cueq], **kwargs)


class ReplayProduct(torch.nn.Module):
    """A shared CuEq product returning e3nn features to the replay head."""

    def __init__(self, block):
        super().__init__()
        self.block = block
        irreps = o3.Irreps(str(block.linear.irreps_out))
        indices = [torch.arange(sl.start, sl.stop).reshape(ir.dim, mul).T.flatten()
                   for (mul, ir), sl in zip(irreps, irreps.slices())]
        self.register_buffer('to_e3nn', torch.cat(indices))

    def forward(self, **kwargs):
        return self.block(**kwargs)[..., self.to_e3nn]


class ReplayFeatures(GTOElectrostaticFeatures):
    """MACE-POLAR's evaluator keyword on the installed graph_longrange."""

    def precompute_geometry(self, force_pbc_evaluator=False, **kwargs):
        self.set_pbc_handling('mixed_periodic' if force_pbc_evaluator else 'auto')
        return super().precompute_geometry(**kwargs)

    def forward_dynamic(self, cache, source_feats, pbc=None):
        return super().forward_dynamic(cache=cache, source_feats=source_feats.squeeze(-2)
                                       if source_feats.ndim == 3 else source_feats)


class ReplayEnergy(GTOElectrostaticEnergy):
    def forward(self, force_pbc_evaluator=False, **kwargs):
        self.set_pbc_handling('mixed_periodic' if force_pbc_evaluator else 'auto')
        return super().forward(**kwargs)


def compatible_electrostatics(head):
    """MACE-POLAR electrostatics rebuilt for the installed graph_longrange; they hold no learned parameters."""
    if 'force_pbc_evaluator' in inspect.signature(head.electric_potential_descriptor.precompute_geometry).parameters:
        return
    common = dict(density_max_l=head.atomic_multipoles_max_l, density_smearing_width=head.atomic_multipoles_smearing_width,
                  kspace_cutoff=float(head.kspace_cutoff), pbc_handling='auto')
    parameter = next(head.parameters())
    head.electric_potential_descriptor = ReplayFeatures(
        **common, feature_max_l=head.field_feature_max_l, feature_smearing_widths=head.field_feature_widths,
        include_self_interaction=head.field_si,
        quadrupole_feature_corrections=getattr(head, 'quadrupole_feature_corrections', False),
        integral_normalization='receiver').to(parameter)
    head.coulomb_energy = ReplayEnergy(**common, include_self_interaction=head.include_electrostatic_self_interaction).to(parameter)


class Replay:
    """Foundation energies and forces of the replay frames, one batch per training step of the replay head."""

    def __init__(self, graphs, batch_size, energy_weight, forces_weight, device):
        self.loader = torch_geometric.dataloader.DataLoader(graphs, batch_size=batch_size, shuffle=True, drop_last=True)
        self.batches = iter(self.loader)
        self.loss_fn = WeightedLoss({'energy_per_atom': {'weight': energy_weight}, 'forces': {'weight': forces_weight}})
        self.device = device

    def loss(self, head):
        try:
            batch = next(self.batches)
        except StopIteration:
            self.batches = iter(self.loader)
            batch = next(self.batches)
        batch = batch.to(self.device)
        output = head(batch.to_dict(), training=True, compute_force=True)
        return self.loss_fn(ref=batch, pred=output)


def replay_frames(args):
    """The frames of the replay: the structures of the file pt_train_file, or those of one of MACE's replay sets,
    named as in MACE (mp, matpes_pbe, matpes_r2scan, omat). MACE downloads a named set once to its cache and selects
    num_samples_pt frames of it with filter_type_pt and subselect_pt, as in its own multihead finetuning.
    """
    if args.pt_train_file not in ('mp', 'matpes_pbe', 'matpes_r2scan', 'omat'):
        return ase.io.read(args.pt_train_file, index=':')
    from mace.tools.multihead_tools import HeadConfig, assemble_replay_data
    head = HeadConfig(head_name='pt_head', key_specification=data.KeySpecification.from_defaults().update(
        info_keys={'energy': 'energy', 'stress': 'stress'}, arrays_keys={'forces': 'forces'}))
    assemble_replay_data(args.pt_train_file, args, head, args.name)
    return ase.io.read(f'mp_finetuning-{args.name}.xyz', index=':')


def install_replay_head(model, foundation, args):
    """The foundation as a second head on the shared backbone: MACE-POLAR, or a foundation model of plain MACE.

    Its labels are its own energies and forces on the frames of the replay (replay_frames), computed once before
    training, so the replay keeps the foundation where the MACE-VOLT data says nothing. The frames need no labels.
    """
    if foundation is None:
        raise ValueError('multiheads_finetuning needs a foundation_model')
    head = deepcopy(foundation).to(args.device)
    if hasattr(head, 'field_dependent_charges_maps'):
        compatible_electrostatics(head)
    keys = data.KeySpecification(info_keys={'total_charge': 'charge', 'total_spin': 'spin',
                                            'external_field': 'external_field'}, arrays_keys={})
    table = AtomicNumberTable(head.atomic_numbers.tolist())
    graphs = [torch_geometric.data.Data.from_dict(dict(data.AtomicData.from_config(
        data.config_from_atoms(atoms, key_specification=keys), z_table=table, cutoff=float(head.r_max),
        heads=head.heads).to_dict(), num_nodes=len(atoms))) for atoms in replay_frames(args)]
    if args.num_samples_pt and len(graphs) > args.num_samples_pt:
        chosen = np.random.default_rng(args.seed).choice(len(graphs), args.num_samples_pt, replace=False)
        graphs = [graphs[i] for i in chosen]
    head.eval()
    for graph in graphs:
        batch = torch_geometric.Batch.from_data_list([graph]).to(args.device)
        output = head(batch.to_dict(), training=False, compute_force=True)
        graph.energy = output['energy'].detach().cpu().reshape(-1)[0]
        graph.forces = output['forces'].detach().cpu()
        graph.energy_weight = torch.tensor(1., dtype=graph.forces.dtype)
        graph.forces_weight = torch.tensor(1., dtype=graph.forces.dtype)
    head.train()
    for name in ('node_embedding', 'radial_embedding', 'spherical_harmonics'):
        setattr(head, name, getattr(model, name))
    if model.layout == 'ir_mul':
        head.interactions = torch.nn.ModuleList(ReplayInteraction(x) for x in model.interactions)
        head.products = torch.nn.ModuleList(ReplayProduct(x) for x in model.products)
    else:
        head.interactions, head.products = model.interactions, model.products
    model.replay_head = head.to(args.device)
    model.replay = Replay(graphs, args.batch_size, args.energy_weight, args.forces_weight, args.device)
    logging.info(f'Replay head on the shared backbone, {len(graphs)} replay frames')
