import ast
import inspect
import logging
from copy import deepcopy

import mace.modules
import torch
from e3nn import o3
from graph_longrange.energy import GTOElectrostaticEnergy
from graph_longrange.features import GTOElectrostaticFeatures
from mace import data
from mace.tools import AtomicNumberTable, torch_geometric
from mace.tools.scatter import scatter_sum

from mace_scf.electrostatics.potential_response import (PotentialResponse, states_range,
                                                         initialize_potential_response, reserve_solvers)
from mace_scf.electrostatics.loss import WeightedLoss


def build_potential_response(args, model_config, train_loader, atomic_energies):
    reserve_solvers(args.device)
    foundation = without_u = vector_layers = None
    if args.foundation_model:
        foundation = torch.load(args.foundation_model, map_location='cpu', weights_only=False)
        foundation = foundation.to(dtype=torch.get_default_dtype())
        if len(getattr(foundation, 'heads', ['Default'])) != 1:
            if args.foundation_head_without_u:
                without_u = select_head(deepcopy(foundation), args.foundation_head_without_u)
            select_head(foundation, args.foundation_head)
        model_config.update(hidden_irreps=o3.Irreps(str(foundation.products[0].linear.irreps_out)),
                            num_interactions=len(foundation.interactions))
        # a foundation of plain MACE keeps scalars alone in its last layer
        vector_layers = sum(o3.Irrep('1o') in [ir for _, ir in o3.Irreps(str(product.linear.irreps_out))]
                            for product in foundation.products)
        mean, std = 0., 1.
    elif args.scaling == 'no_scaling':
        # the energy zeros of condition_energy take the mean
        mean, std = 0., 1.
    else:
        mean, std = mace.modules.scaling_classes[args.scaling](train_loader, atomic_energies)
    energy_range = states_range(train_loader.dataset)
    formal = ast.literal_eval(args.atomic_formal_charges)
    # the labels of the training data, by which the model knows the electronic states that it has to describe
    labels = {label for head in args.heads.values() for keys in ('info_keys', 'arrays_keys')
              for label in head.get(keys, {})}
    logging.info(f'The states of every atom reach {energy_range:.2f} eV to either side')
    model = PotentialResponse(
        **model_config,
        interaction_cls_first=mace.modules.interaction_classes[args.interaction_first],
        atomic_inter_scale=std,
        atomic_inter_shift=mean,
        density_width=args.atomic_multipoles_smearing_width,
        max_l=args.atomic_multipoles_max_l,
        kspace_cutoff_factor=args.kspace_cutoff_factor,
        fermi_level_offset=args.fermi_level_offset,
        energy_range=energy_range,
        vector_layers=vector_layers,
        # frames with excited electrons: their pairs with holes, and the states S_n, T_n that the frames tell apart
        excited_states=int(max(float(data.excited_state) for data in train_loader.dataset))
        if labels & {'excited_electrons', 'excited_state'} else 0,
        triplets=any(float(data.excited_electrons) and float(data.total_magnetic_moment.nan_to_num())
                     for data in train_loader.dataset),
        # frames with spins: the moments of the atoms are variables of the energy, coupled by exchange
        exchange=bool(labels & {'fourier_magnetization_density', 'initial_magmoms'}) or any(
            float(data.total_magnetic_moment.nan_to_num()) and not float(data.excited_electrons)
            for data in train_loader.dataset),
        hubbard_u='hubbard_u' in labels,
        # the atoms of the elements without a formal charge, e.g. a metal, share what the others leave over
        atomic_formal_charges=[float(formal.get(int(z), 0.)) for z in model_config['atomic_numbers']],
        hybridization=args.hybridization,
        bloch_length=args.bloch_length,
    ).to(args.device)
    # how frames of many atoms are solved, in training and in the saved model
    model.newton_linear_solver = getattr(args, 'newton_linear_solver', 'direct')
    model.hybridization_solver = getattr(args, 'hybridization_solver', 'dense')
    if model.hubbard is not None:
        # the U that an atom of every element has in an oxide
        for frame in train_loader.dataset:
            model.hubbard.values.clamp_(min=(frame.node_attrs*frame.hubbard_u[:, None]).amax(0).to(args.device))
    if foundation is not None:
        adopt_foundation(model, foundation, without_u)
    if args.enable_cueq:
        # before the passes over the training frames below, which need less memory with it
        accelerate_backbone(model, args.device)
    initialize_potential_response(model, args, train_loader, args.device)
    if foundation is not None:
        start_energy_readouts(model, train_loader, args)
    if model.excitations is not None:
        open_bands(model, train_loader, args.device)
    condition_energy(model, train_loader, args.device)
    if args.foundation_model and args.multiheads_finetuning:
        install_replay_head(model, foundation, args)
    return model


def select_head(foundation, name):
    """Keeps the head name of a foundation model with several heads, as MACE's remove_pt_head."""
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
    return foundation


def last_layers(readouts):
    """The parameters of the last layer of every energy readout."""
    return [parameter for readout in readouts
            for parameter in [child for child in readout.children() if list(child.parameters())][-1].parameters()]


def adopt_foundation(model, foundation, without_u=None):
    """The backbone and energy readouts of the foundation, its element basis kept by a one-hot map. Atoms without a
    Hubbard U get the readouts of without_u, another head of the foundation, where it is given."""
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
    if model.hubbard is not None:
        source_head = without_u or foundation
        model.hubbard.readouts = deepcopy(source_head.readouts).to(device)
        for parameter in last_layers(model.hubbard.readouts):
            parameter.data.mul_(float(source_head.scale_shift.scale)/float(foundation.scale_shift.scale))
    # the screened nuclear repulsion of the foundation, if it has one, and none of the model's own otherwise
    model.pair_repulsion = bool(getattr(foundation, 'pair_repulsion', False))
    if model.pair_repulsion:
        model.pair_repulsion_fn = deepcopy(foundation.pair_repulsion_fn).to(device)
    model.read_layers()
    logging.info(f'Foundation backbone and energy readouts adopted, {len(source)} elements, hidden irreps '
                 f'{model.products[0].linear.irreps_out}, {len(model.interactions)} layers, r_max '
                 f'{float(foundation.r_max):g} A' + (', with its pair repulsion' if model.pair_repulsion else ''))


def starting_errors(model, loader, device, forces=False, size=64):
    """Energy zeros by element, and per eV of the Hubbard U of every element in a model with one, fitted to the energy
    errors per atom of size training frames (all with None), the errors before and after the fit, and the squared force
    errors."""
    fractions, residuals, weights, squares = [], [], [], []
    dataset = loader.dataset
    size = len(dataset) if size is None else min(len(dataset), size)
    panel = torch.linspace(0, len(dataset)-1, size).round().long().unique().tolist()
    for batch in torch_geometric.dataloader.DataLoader([dataset[i] for i in panel], batch_size=loader.batch_size,
                                                       shuffle=False):
        batch = batch.to(device)
        with torch.set_grad_enabled(forces):
            output = model(batch.to_dict(), compute_force=forces, relax_moments=False)
        counts = scatter_sum(batch.node_attrs, batch.batch, dim=0)
        size = counts.sum(-1)
        if model.hubbard is not None:
            counts = torch.cat((counts, scatter_sum(batch.node_attrs*batch.hubbard_u[:, None], batch.batch, dim=0)), -1)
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
    """Keeps the energy readouts of the foundation, or their last layers at zero, whichever starts with the smaller
    energy and force loss of the first stage."""
    terms = args.train_schedule[0]['loss']
    energy_weight, forces_weight = (float(terms.get(key, {'weight': 0.})['weight'])
                                    for key in ('energy_per_atom', 'forces'))
    last = last_layers([*model.readouts, *(model.hubbard.readouts if model.hubbard is not None else ())])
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
def open_bands(model, loader, device, size=64, passes=3):
    """Band opening of the start: an excited electron and its hole cost the model, on average, what the first excited
    states of the training cost above the ground state at the same positions, measured on size frames. The bands of a
    model that knows nothing are closed. They stay closed where a pair costs more than that already."""
    def place(data):
        return float(data.total_charge), (1.e3*data.positions).round().int().numpy().tobytes()
    frames = [data for data in loader.dataset if float(data.weight*data.energy_weight)]
    ground = {place(data): data for data in frames if not float(data.excited_electrons)}
    pairs = [(data, ground[place(data)]) for data in frames
             if float(data.excited_electrons) and float(data.excited_state) == 1. and place(data) in ground]
    if not pairs:
        return
    panel = [pairs[i] for i in torch.linspace(0, len(pairs)-1, min(size, len(pairs))).round().long().unique()]
    batches = torch_geometric.dataloader.DataLoader([data for state in zip(*panel) for data in state],
                                                    batch_size=loader.batch_size, shuffle=False)
    electrons, opening = torch.cat([data.excited_electrons.reshape(-1) for data, _ in panel]).to(device), 0.
    for _ in range(passes):
        errors = []
        for batch in batches:
            batch = batch.to(device)
            errors.append(batch.energy-model(batch.to_dict(), compute_force=False, relax_moments=False)['energy'])
        excited, resting = torch.cat(errors).split(len(panel))
        wider = max(-opening, float(((excited-resting)*electrons).sum()/electrons.square().sum()))
        model.response.species_band_opening.add_(wider)
        opening += wider
    logging.info(f'The bands start {opening:.2f} eV open, by the energies of {len(panel)} excited training frames above '
                 'the ground state at the same positions')


@torch.no_grad()
def condition_energy(model, loader, device):
    """Energy zeros by element (E0s), the least-squares fit of the energies per atom of all training frames to the
    model, as MACE's estimated E0s: those of the starting model stay fixed in the training, and every saved model
    gets those of its own weights. A model with a Hubbard U has a second zero for every element, per eV of its U: DFT
    and DFT+U count their energies from different zeros."""
    delta, before, after, _ = starting_errors(model, loader, device, size=None)
    count = len(model.atomic_numbers)
    zeros, slopes = delta.split((count, 0 if model.hubbard is None else count))
    model.atomic_energies_fn.atomic_energies.add_(
        zeros.to(device).reshape_as(model.atomic_energies_fn.atomic_energies))
    if len(slopes):
        model.hubbard.zeros.add_(slopes.to(device))
    logging.info(f'Energy zeros (E0s) shifted by {zeros.tolist()} eV'
                 + (f', per eV of the Hubbard U by {slopes.tolist()} eV' if len(slopes) else '')
                 + f', the least-squares fit to the {len(before)} '
                 f'training frames: energy per atom {float(before.square().mean().sqrt())*1e3:.1f} -> '
                 f'{float(after.square().mean().sqrt())*1e3:.1f} meV')


class FusedConvolution(torch.nn.Module):
    """CuEq tensor product and scatter of an interaction as one CUDA kernel, the unfused map on the CPU."""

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


def accelerate_between_e3nn(model, device):
    """CuEq interactions and products in a model whose other layers take and give e3nn features."""
    model.layout = 'e3nn'
    accelerate_backbone(model, device)
    model.interactions = torch.nn.ModuleList(ReplayInteraction(x) for x in model.interactions)
    model.products = torch.nn.ModuleList(ReplayProduct(x) for x in model.products)


class ReplayInteraction(torch.nn.Module):
    """A CuEq interaction fed with e3nn features, those of the replay head or of accelerate_between_e3nn."""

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
    """A CuEq product that returns e3nn features."""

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
    """Frames of the replay head: one training batch per training step, and its validation errors."""

    def __init__(self, train, valid, batch_size, valid_batch_size, energy_weight, forces_weight, device):
        self.loader = torch_geometric.dataloader.DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True)
        self.valid_loader = torch_geometric.dataloader.DataLoader(valid, batch_size=valid_batch_size, shuffle=False)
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

    def errors(self, head):
        """RMSE of the energy per atom (meV) and of the forces (meV / A) on the validation frames."""
        energies, forces = [], []
        for batch in self.valid_loader:
            batch = batch.to(self.device)
            output = head(batch.to_dict(), training=False, compute_force=True)
            size = batch.ptr[1:]-batch.ptr[:-1]
            energies.append(((batch.energy-output['energy'].detach())/size).cpu())
            forces.append((batch.forces-output['forces'].detach()).reshape(-1).cpu())
        return [float(torch.cat(errors).square().mean().sqrt())*1e3 for errors in (energies, forces)]


def replay_frames(args):
    """Training and validation frames of the replay head, from pt_train_file and pt_valid_file with the keys of
    heads['pt_head'], or one of MACE's replay sets (mp, matpes_pbe, matpes_r2scan, omat)."""
    from mace.tools.multihead_tools import HeadConfig, assemble_replay_data
    from mace.tools.scripts_utils import get_dataset_from_xyz
    keys = data.KeySpecification.from_defaults()
    if args.pt_train_file in ('mp', 'matpes_pbe', 'matpes_r2scan', 'omat'):
        keys.update(info_keys={'energy': 'energy', 'stress': 'stress'}, arrays_keys={'forces': 'forces'})
        collections = assemble_replay_data(args.pt_train_file, args,
                                           HeadConfig(head_name='pt_head', key_specification=keys), args.name)
    else:
        keys.update(info_keys={'total_charge': 'charge', 'total_spin': 'spin', 'external_field': 'external_field',
                               **args.pt_head.get('info_keys', {})}, arrays_keys=args.pt_head.get('arrays_keys', {}))
        collections, _ = get_dataset_from_xyz(
            work_dir=args.work_dir, train_path=args.pt_train_file, valid_path=args.pt_valid_file,
            valid_fraction=args.valid_fraction, config_type_weights=None, test_path=None, seed=args.seed,
            key_specification=keys)
    return collections.train, collections.valid


def install_replay_head(model, foundation, args):
    """The foundation as a second head on the shared backbone, trained on its replay frames as in MACE's multihead
    finetuning."""
    if foundation is None:
        raise ValueError('multiheads_finetuning needs a foundation_model')
    head = deepcopy(foundation).to(args.device)
    if hasattr(head, 'field_dependent_charges_maps'):
        compatible_electrostatics(head)
    table = AtomicNumberTable(head.atomic_numbers.tolist())
    train, valid = ([torch_geometric.data.Data.from_dict(dict(data.AtomicData.from_config(
        config, z_table=table, cutoff=float(head.r_max), heads=head.heads).to_dict(),
        num_nodes=len(config.atomic_numbers))) for config in configs] for configs in replay_frames(args))
    for name in ('node_embedding', 'radial_embedding', 'spherical_harmonics'):
        setattr(head, name, getattr(model, name))
    if model.layout == 'ir_mul':
        head.interactions = torch.nn.ModuleList(ReplayInteraction(x) for x in model.interactions)
        head.products = torch.nn.ModuleList(ReplayProduct(x) for x in model.products)
    else:
        head.interactions, head.products = model.interactions, model.products
    model.replay_head = head.to(args.device)
    model.replay = Replay(train, valid, args.batch_size, args.valid_batch_size, args.energy_weight,
                          args.forces_weight, args.device)
    energy, forces = model.replay.errors(model.replay_head)
    logging.info(f'Replay head on the shared backbone, {len(train)} training and {len(valid)} validation frames with '
                 f'DFT labels; on the validation frames the foundation has energy per atom {energy:.1f} meV and '
                 f'forces {forces:.1f} meV / A')
