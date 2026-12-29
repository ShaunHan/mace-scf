import dataclasses
import logging
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch.optim.swa_utils import SWALR, AveragedModel
from torch.utils.data import DataLoader
from torch_ema import ExponentialMovingAverage
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

from mace.tools import torch_geometric
from mace.tools.checkpoint import CheckpointHandler, CheckpointState
from mace.tools.torch_tools import tensor_dict_to_device, to_numpy
from mace.tools.utils import (
    MetricsLogger,
    compute_mae,
    compute_q95,
    compute_rel_mae,
    compute_rel_rmse,
    compute_rmse,
)
import os
from mace.tools.scatter import scatter_sum
from ase.data import chemical_symbols
from mace_scf.electrostatics.loss import (
    FourierError,
    FourierMagnetizationDensityError,
    dos_squared_errors,
    fourier_label,
    spectral_errors,
)


def _should_log_grad_summary(opt_step: int, frequency: Optional[int]) -> bool:
    return frequency is not None and frequency > 0 and opt_step % frequency == 0


def _scalar_param_grad_summary(model: torch.nn.Module) -> Dict[str, Any]:
    param_norm_sq = 0.0
    grad_norm_sq = 0.0
    grad_max_abs = 0.0
    nonfinite_grad_count = 0
    none_grad_param_count = 0

    with torch.no_grad():
        for name, param in model.named_parameters():
            if name == "batch_positions":
                continue
            param_detached = param.detach()
            param_norm_sq += float(torch.sum(param_detached * param_detached).item())

            grad = param.grad
            if grad is None:
                none_grad_param_count += 1
                continue

            grad_detached = grad.detach()
            finite_mask = torch.isfinite(grad_detached)
            nonfinite_grad_count += int((~finite_mask).sum().item())
            if torch.any(finite_mask):
                finite_grad = grad_detached[finite_mask]
                grad_norm_sq += float(torch.sum(finite_grad * finite_grad).item())
                grad_max_abs = max(
                    grad_max_abs,
                    float(torch.max(torch.abs(finite_grad)).item()),
                )

    param_norm = param_norm_sq**0.5
    grad_norm = grad_norm_sq**0.5
    grad_param_norm_ratio = grad_norm / param_norm if param_norm > 0.0 else np.nan
    return {
        "grad/global_norm": grad_norm,
        "grad/global_max_abs": grad_max_abs,
        "grad/nonfinite_count": nonfinite_grad_count,
        "grad/none_param_count": none_grad_param_count,
        "param/global_norm": param_norm,
        "grad/param_norm_ratio": grad_param_norm_ratio,
    }


def _log_wandb_parameter_histograms(model: torch.nn.Module) -> None:
    import wandb

    histograms = {}
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name == "batch_positions":
                continue
            histograms[f"parameters/{name}"] = wandb.Histogram(
                param.detach().cpu().flatten()
            )
    if histograms:
        wandb.log(histograms)


def train(
    model: torch.nn.Module,
    model_eval_wrapper,
    loss_fn: torch.nn.Module,
    train_loader: DataLoader,
    valid_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: torch.optim.lr_scheduler.ExponentialLR,
    start_epoch: int,
    end_epoch: int,
    patience: int,
    checkpoint_handler: CheckpointHandler,
    logger: MetricsLogger,
    eval_interval: int,
    device: torch.device,
    log_errors: str,
    rank: int,
    save_all_checkpoints: bool = False,
    train_sampler: Optional[DistributedSampler] = None,
    ema: Optional[ExponentialMovingAverage] = None,
    distributed_model: Optional[DistributedDataParallel] = None,
    max_grad_norm: Optional[float] = 10.0,
    log_wandb: bool = False,
    test_loaders: Optional[dict] = None,
    debug_log_grad_summary: bool = False,
    debug_grad_log_frequency: Optional[int] = None,
    wandb_watch: str = "off",
):
    lowest_loss = np.inf
    valid_loss = np.inf
    patience_counter = 0
    keep_last = False

    if max_grad_norm is not None:
        logging.info(f"Using gradient clipping with tolerance={max_grad_norm:.3f}")

    model_to_train = model if distributed_model is None else distributed_model
    epoch = start_epoch
    opt_step = 0
    while epoch <= end_epoch:
        if epoch > start_epoch:
            lr_scheduler.step(metrics=valid_loss)

        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        # Train
        if "ScheduleFree" in type(optimizer).__name__:
            optimizer.train()

        constants = None
        for batch in train_loader:
            _, opt_metrics = take_step(
                model=model_to_train,
                model_eval_wrapper=model_eval_wrapper,
                loss_fn=loss_fn,
                batch=batch,
                optimizer=optimizer,
                ema=ema,
                max_grad_norm=max_grad_norm,
                device=device,
                debug_log_grad_summary=debug_log_grad_summary,
                debug_grad_log_frequency=debug_grad_log_frequency,
                opt_step=opt_step,
            )
            if "level_constants" in opt_metrics:
                rows = opt_metrics.pop("level_constants")
                constants = rows if constants is None else constants+rows
            if rank == 0:
                opt_metrics["mode"] = "opt"
                opt_metrics["epoch"] = epoch
                opt_metrics["opt_step"] = opt_step
                logger.log(opt_metrics)
                if log_wandb and debug_log_grad_summary and _should_log_grad_summary(
                    opt_step, debug_grad_log_frequency
                ):
                    import wandb

                    wandb.log(opt_metrics)
                if (
                    log_wandb
                    and wandb_watch in ("parameters", "all")
                    and _should_log_grad_summary(opt_step, debug_grad_log_frequency)
                ):
                    # W&B's native parameter watcher is a top-level forward hook.
                    # FixedPoint training calls model submethods directly, so log
                    # parameter histograms explicitly instead of relying on forward().
                    _log_wandb_parameter_histograms(model_to_train)
            opt_step += 1
        if train_sampler is not None:
            torch.distributed.barrier()
            if constants is not None:
                constants = constants.to(device)
                torch.distributed.all_reduce(constants)
                constants = constants.cpu()
        if constants is not None and float(constants[:, :-1].diagonal().sum()) > 0.0:
            # a stage that trains no level: its level constants are the least-squares constants of the Fermi and
            # vacuum labels of the training frames, the least-squares step of the errors of this epoch added
            step = torch.linalg.lstsq(constants[:, :-1], constants[:, -1:], rcond=1.e-10, driver="gelsd").solution[:, 0]
            levels = getattr(model, "module", model)
            with torch.no_grad():
                levels.fermi_level_offset += step[0].to(levels.fermi_level_offset)
                levels.vacuum_reference_integrals += step[1:].to(levels.vacuum_reference_integrals)
            if epoch % eval_interval == 0:
                integrals = [round(x, 2) for x in levels.vacuum_reference_integrals.tolist()]
                logging.info(f"Fermi level offset {float(levels.fermi_level_offset):.4f} V, potential integrals "
                             f"{integrals} eV A^3: the least-squares constants of the Fermi and vacuum labels of the "
                             f"training frames, in a stage that trains no level")

        # Validate
        if "ScheduleFree" in type(optimizer).__name__:
            optimizer.eval()
        if epoch % eval_interval == 0:
            valid_loss, eval_metrics = evaluate(
                model=model,
                model_eval_wrapper=model_eval_wrapper,
                loss_fn=loss_fn,
                ema=ema,
                data_loader=valid_loader,
                device=device,
            )
            eval_metrics["mode"] = "eval"
            eval_metrics["epoch"] = epoch
            logger.log(eval_metrics)
            if test_loaders is not None:
                for name, loader in test_loaders.items():
                    _, test_eval_metrics = evaluate(
                        model=model,
                        model_eval_wrapper=model_eval_wrapper,
                        loss_fn=loss_fn,
                        ema=ema,
                        data_loader=loader,
                        device=device,
                    )
                    test_eval_metrics["epoch"] = epoch
                    test_eval_metrics["mode"] = "eval_test"
                    test_eval_metrics["test_name"] = name
                    logger.log(test_eval_metrics)
            
            if rank == 0:
                valid_err_log(
                    valid_loss,
                    eval_metrics,
                    logger,
                    log_errors,
                    epoch,
                    loss_fn,
                )
                if getattr(model, "replay", None) is not None:
                    # the replay head of a multihead finetuning on its validation frames
                    if ema is not None:
                        with ema.average_parameters():
                            error_e, error_f = model.replay.errors(model.replay_head)
                    else:
                        error_e, error_f = model.replay.errors(model.replay_head)
                    logging.info(
                        f"Epoch {epoch}: head: pt_head, RMSE_E_per_atom={error_e:8.2f} meV, RMSE_F={error_f:8.2f} meV / A"
                    )

                if log_wandb:
                    import wandb
                    wandb_log_dict = {
                        "epoch": epoch,
                        "valid_loss": valid_loss,
                        "valid_rmse_e_per_atom": eval_metrics["rmse_e_per_atom"],
                        "valid_rmse_f": eval_metrics["rmse_f"],
                        "valid_mae_f": eval_metrics["mae_f"],
                    }
                    if "rmse_dma" in eval_metrics:
                        wandb_log_dict["valid_rmse_dma"] = eval_metrics["rmse_dma"]
                        wandb_log_dict["valid_mae_dma"] = eval_metrics["mae_dma"]
                    if "rmse_mu_per_atom" in eval_metrics:
                        wandb_log_dict["valid_rmse_mu_per_atom"] = eval_metrics["rmse_mu_per_atom"]
                        wandb_log_dict["valid_mae_mu_per_atom"] = eval_metrics["mae_mu_per_atom"]
                    if "mae_total_charge" in eval_metrics:
                        wandb_log_dict["valid_mae_total_charge"] = eval_metrics["mae_total_charge"]
                        wandb_log_dict["valid_rmse_total_charge"] = eval_metrics["rmse_total_charge"]
                    if "mae_fermi_level" in eval_metrics:
                        wandb_log_dict["valid_mae_fermi_level"] = eval_metrics["mae_fermi_level"]
                        wandb_log_dict["valid_rmse_fermi_level"] = eval_metrics["rmse_fermi_level"]
                    
                    wandb.log(wandb_log_dict)
                if valid_loss >= lowest_loss:
                    if save_all_checkpoints:
                        if ema is not None:
                            with ema.average_parameters():
                                checkpoint_handler.save(
                                    state=CheckpointState(model, optimizer, lr_scheduler),
                                    epochs=epoch,
                                    keep_last=True,
                                )
                        else:
                            checkpoint_handler.save(
                                state=CheckpointState(model, optimizer, lr_scheduler),
                                epochs=epoch,
                                keep_last=True,
                            )
                    patience_counter += 1
                    if patience_counter >= patience:
                        logging.info(
                            f"Stopping optimization after {patience_counter} epochs without improvement"
                        )
                        break
                else:
                    lowest_loss = valid_loss
                    patience_counter = 0
                    if ema is not None:
                        with ema.average_parameters():
                            checkpoint_handler.save(
                                state=CheckpointState(model, optimizer, lr_scheduler),
                                epochs=epoch,
                                keep_last=keep_last,
                            )
                            keep_last = False or save_all_checkpoints
                    else:
                        checkpoint_handler.save(
                            state=CheckpointState(model, optimizer, lr_scheduler),
                            epochs=epoch,
                            keep_last=keep_last,
                        )
                        keep_last = False or save_all_checkpoints
        if train_sampler is not None:
            torch.distributed.barrier()
        epoch += 1

    logging.info("Training complete")


def get_attribute(obj, attr_name):
    """ parse a string to access an attribute of an object """
    parts = attr_name.split('.')
    try:
        for part in parts:
            if '[' in part and ']' in part:
                key, index = part.split('[')
                index = int(index[:-1])
                obj = getattr(obj, key)[index]
            else:
                obj = getattr(obj, part)
        if not( type(obj) == torch.nn.Parameter):
            raise AttributeError(f"model.{attr_name} is not a parameter")
    except AttributeError as e:
        raise ValueError(f"gradient debugging: weight {attr_name} was not found") from e
    return obj


def take_step(
    model: torch.nn.Module,
    model_eval_wrapper,
    loss_fn: torch.nn.Module,
    batch: torch_geometric.batch.Batch,
    optimizer: torch.optim.Optimizer,
    ema: Optional[ExponentialMovingAverage],
    max_grad_norm: Optional[float],
    device: torch.device,
    debug_log_grad_summary: bool = False,
    debug_grad_log_frequency: Optional[int] = None,
    opt_step: int = 0,
) -> Tuple[float, Dict[str, Any]]:
    start_time = time.time()
    batch = batch.to(device)
    optimizer.zero_grad(set_to_none=True)
    batch_dict = batch.to_dict()
    if not {"fermi_level", "fermi_level_per_atom"} & set(loss_fn.loss_fns):
        # a stage without a Fermi level loss reads the band labels at the model's own Fermi level
        batch_dict["fermi_level_weight"] = torch.zeros_like(batch_dict["fermi_level_weight"])

    # do not set ema when training
    output = model_eval_wrapper(
        model,
        batch_dict,
        training=True,
    )
    loss = loss_fn(pred=output, ref=batch)
    loss.backward()
    constants = None
    levels = getattr(model, "module", model)
    if (hasattr(levels, "fermi_level_offset")
            and not {"fermi_level", "fermi_level_per_atom"} & set(loss_fn.loss_fns)):
        # a stage that trains no level reads its level constants from the labels of its training frames. Normal
        # equations of this batch: a Fermi label sees the offset and the potential integrals of the elements over
        # the volume, a vacuum label the integrals alone. A stage that trains the vacuum potential keeps the integrals.
        with torch.no_grad():
            cell = batch.cell.reshape(-1, 3, 3).double()
            volume = (cell[:, 0]*torch.linalg.cross(cell[:, 1], cell[:, 2])).sum(-1).abs()
            density = scatter_sum(batch.node_attrs.double(), batch.batch, dim=0, dim_size=len(volume))/volume[:, None]
            density = density*(batch.pbc.reshape(-1, 3).sum(-1) >= 2)[:, None]
            if "vacuum_potential" in loss_fn.loss_fns or density.shape[1] != len(levels.vacuum_reference_integrals):
                density = torch.zeros(len(volume), len(levels.vacuum_reference_integrals), dtype=torch.float64,
                                      device=volume.device)
            rows, errors = [], []
            for key, level in (("fermi_level", 1.0), ("vacuum_potential", 0.0)):
                if output.get(key) is not None and getattr(batch, key, None) is not None:
                    known = getattr(batch, key+"_weight").reshape(-1) > 0.0
                    rows.append(torch.cat((torch.full_like(density[:, :1], level), density), -1)[known])
                    errors.append((getattr(batch, key).reshape(-1)-output[key].detach().reshape(-1)).double()[known])
            design, error = torch.cat(rows), torch.cat(errors)
            constants = torch.cat((design.T@design, (design.T@error)[:, None]), -1).cpu()
    del output
    loss_dict = {
        "loss": to_numpy(loss),
        "time": time.time() - start_time,
    }
    if constants is not None:
        loss_dict["level_constants"] = constants

    if debug_log_grad_summary and _should_log_grad_summary(opt_step, debug_grad_log_frequency):
        loss_dict.update(_scalar_param_grad_summary(model))

    if "DEBUG_IMPLICIT_GRADIENTS" in os.environ:
        the_weight = get_attribute(model, os.environ["DEBUG_IMPLICIT_GRADIENTS"])

        the_loss = loss.clone().detach()
        the_gradient = the_weight.grad.clone().detach()

        # re-evaluate with different values
        delta = 1e-3
        initial_value = the_weight.clone().detach()
        initial_value[0] += delta
        the_weight.requires_grad_(False)
        the_weight.copy_(initial_value)
        the_weight.requires_grad_(True)

        output = model_eval_wrapper(
            model,
            batch_dict,
            training=True,
        )
        loss_ = loss_fn(pred=output, ref=batch)

        # compute deltas and reset weight
        fd_gradient = (loss_ - the_loss)/delta
        diff_gradient = the_gradient[0]
        error = fd_gradient.detach() - diff_gradient
        frac_error = error / fd_gradient.detach()

        initial_value[0] -= delta
        the_weight.requires_grad_(False)
        the_weight.copy_(initial_value)
        the_weight.requires_grad_(True)
        del output
        del loss_
        del diff_gradient
        del error
        del frac_error

        # re-evaluate with different values
        initial_value = the_weight.clone().detach()
        initial_value[0] += delta*2
        the_weight.requires_grad_(False)
        the_weight.copy_(initial_value)
        the_weight.requires_grad_(True)

        output = model_eval_wrapper(
            model,
            batch_dict,
            training=True,
        )
        loss_ = loss_fn(pred=output, ref=batch)

        # compute deltas and reset weight
        fd_gradient1 = 0.5 * (loss_ - the_loss) / delta
        diff_gradient = the_gradient[0]
        error = fd_gradient1.detach() - diff_gradient
        frac_error = error / fd_gradient.detach()
        estimate_of_noise = fd_gradient1.detach() - fd_gradient.detach()
        logging.info(f"true g(2)={fd_gradient1.item():1.4g}+-{abs(estimate_of_noise):1.3g}, diff_gradient={diff_gradient.item():1.10g}, actual error={error.item()}, fractional={frac_error.item()}")

        initial_value[0] -= delta*2
        the_weight.requires_grad_(False)
        the_weight.copy_(initial_value)
        the_weight.requires_grad_(True)
        del output
        del loss_
        del fd_gradient
        del diff_gradient
        del error
        del frac_error
        del the_gradient
    
    if max_grad_norm is not None:
        grad_norm_before_clip = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=max_grad_norm
        )
        grad_norm_before_clip_value = float(grad_norm_before_clip.detach().cpu().item())
        loss_dict["grad_norm_before_clip"] = grad_norm_before_clip_value
        loss_dict["grad_clip_applied"] = grad_norm_before_clip_value > max_grad_norm
    
    if hasattr(model, "batch_positions"):
        del model.batch_positions

    optimizer.step()
    if ema is not None:
        ema.update()
    loss_dict["time"] = time.time() - start_time
    return loss, loss_dict


def evaluate(
    model: torch.nn.Module,
    model_eval_wrapper,
    loss_fn: torch.nn.Module,
    ema: Optional[ExponentialMovingAverage],
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, Dict[str, Any]]:
    num_configs = 0
    total_loss = 0.0
    E_computed = False
    delta_es_list = []
    delta_es_per_atom_list = []
    delta_fs_list = []
    Fs_computed = False
    fs_list = []
    stress_computed = False
    delta_stress_list = []
    delta_stress_per_atom_list = []
    virials_computed = False
    delta_virials_list = []
    delta_virials_per_atom_list = []
    Mus_computed = False
    delta_mus_list = []
    delta_mus_per_atom_list = []
    mus_list = []
    dmas_computed = False
    delta_dmas_list = []
    dmas_list = []
    delta_esps_list = []
    esps_list = []
    polarizability_computed = False
    delta_polarizability_list = []
    delta_polarizability_per_atom_list = []
    total_charge_computed = False
    delta_total_charge_list = []
    fermi_level_computed = False
    delta_fermi_level_list = []
    response_errors = ResponseErrors(model, loss_fn)
    batch = None  # for pylint

    for name, param in model.named_parameters():
        if name == 'batch_positions':
            continue
        param.requires_grad_(False)
        param.grad = None

    start_time = time.time()
    for batch in data_loader:
        batch = batch.to(device)
        batch_dict = batch.to_dict()
        output = model_eval_wrapper(
            model,
            batch_dict,
            training=False,
            ema=ema,
        )

        if hasattr(model, "batch_positions"):
            del model.batch_positions
        for name, param in model.named_parameters():
            param.requires_grad_(False)
            param.grad = None

        # avoid memory leaks
        for key in output:
            if isinstance(output[key], torch.Tensor):
                output[key] = output[key].detach()
        
        batch = batch.cpu()
        output = tensor_dict_to_device(output, device=torch.device("cpu"))

        loss = loss_fn(pred=output, ref=batch)
        total_loss += to_numpy(loss).item()
        num_configs += batch.num_graphs
        response_errors.add(batch, output)

        if output.get("energy") is not None and batch.energy is not None:
            E_computed = True
            delta_es_list.append(batch.energy - output["energy"])
            delta_es_per_atom_list.append(
                (batch.energy - output["energy"]) / (batch.ptr[1:] - batch.ptr[:-1])
            )
        if output.get("forces") is not None and batch.forces is not None:
            Fs_computed = True
            delta_fs_list.append(batch.forces - output["forces"])
            fs_list.append(batch.forces)
        if output.get("stress") is not None and batch.stress is not None:
            stress_computed = True
            delta_stress_list.append(batch.stress - output["stress"])
            delta_stress_per_atom_list.append(
                (batch.stress - output["stress"])
                / (batch.ptr[1:] - batch.ptr[:-1]).view(-1, 1, 1)
            )
        if output.get("virials") is not None and batch.virials is not None:
            virials_computed = True
            delta_virials_list.append(batch.virials - output["virials"])
            delta_virials_per_atom_list.append(
                (batch.virials - output["virials"])
                / (batch.ptr[1:] - batch.ptr[:-1]).view(-1, 1, 1)
            )
        if output.get("density_coefficients") is not None and batch.total_charge is not None:
            total_charge_computed = True
            total_charge = scatter_sum(
                src=output["density_coefficients"][:,0], index=batch.batch, dim=-1
            )
            delta_total_charge_list.append(batch.total_charge - total_charge)
        if output.get("fermi_level") is not None and batch.fermi_level is not None:
            labelled = batch.fermi_level_weight > 0.0
            fermi_level_computed = fermi_level_computed or bool(labelled.any())
            delta_fermi_level_list.append((batch.fermi_level - output["fermi_level"])[labelled])
        if output.get("dipole") is not None and batch.dipole is not None:
            dipole_components_to_include = batch.dipole_weight.view(-1, 3) > 0.0
            if torch.any(dipole_components_to_include):
                dipole_differences = (batch.dipole - output["dipole"])
                num_atoms = (batch.ptr[1:] - batch.ptr[:-1]).view(-1, 1)
                num_atoms = num_atoms.repeat(1, 3)

                delta_mus_list.append(dipole_differences[dipole_components_to_include])
                delta_mus_per_atom_list.append(
                    dipole_differences[dipole_components_to_include] / num_atoms[dipole_components_to_include]
                )
                mus_list.append(batch.dipole[dipole_components_to_include]) # mus list is len(observations) not len(structures)
        if (
            output.get("density_coefficients") is not None
            and batch.density_coefficients is not None
        ):
            labelled = batch.density_coefficients_weight[batch.batch] > 0.0
            dmas_computed = dmas_computed or bool(labelled.any())
            delta_dmas_list.append(
                (batch.density_coefficients - output["density_coefficients"])[labelled]
            )
            dmas_list.append(batch.density_coefficients[labelled])

        if (
            output.get("electrostatic_potentials") is not None
            and batch.electrostatic_potentials is not None
        ):
            esps_computed = True
            delta_esps_list.append(
                batch.electrostatic_potentials - output["electrostatic_potentials"]
            )
            esps_list.append(batch.electrostatic_potentials)
        else:
            esps_computed= False
        if output.get("polarizability") is not None and batch.polarizability is not None:
            polars_to_include = batch.polarizability_weight > 0.0
            if torch.any(polars_to_include):
                polarizability_computed = True
                delta_polarizability_list.append(batch.polarizability[polars_to_include] - output["polarizability"][polars_to_include])
                delta_polarizability_per_atom_list.append(
                    (batch.polarizability - output["polarizability"])[polars_to_include]
                    / (batch.ptr[1:] - batch.ptr[:-1]).view(-1, 1, 1)[polars_to_include]
                )

    Mus_computed = len(delta_mus_list) > 0
    polars_computed = len(delta_polarizability_list) > 0

    avg_loss = total_loss / len(data_loader)

    aux = {
        "loss": avg_loss,
    }

    if E_computed:
        delta_es = to_numpy(torch.cat(delta_es_list, dim=0))
        delta_es_per_atom = to_numpy(torch.cat(delta_es_per_atom_list, dim=0))
        aux["mae_e"] = compute_mae(delta_es)
        aux["mae_e_per_atom"] = compute_mae(delta_es_per_atom)
        aux["rmse_e"] = compute_rmse(delta_es)
        aux["rmse_e_per_atom"] = compute_rmse(delta_es_per_atom)
        aux["q95_e"] = compute_q95(delta_es)
        offset = np.mean(delta_es_per_atom)
        reduced = delta_es_per_atom - offset
        aux["offset_e_per_atom"] = offset
        aux["rmse_spread_e_per_atom"] = compute_rmse(reduced)
        aux["mae_spread_e_per_atom"] = compute_mae(reduced)
    if Fs_computed:
        delta_fs = to_numpy(torch.cat(delta_fs_list, dim=0))
        fs = to_numpy(torch.cat(fs_list, dim=0))
        aux["mae_f"] = compute_mae(delta_fs)
        aux["rel_mae_f"] = compute_rel_mae(delta_fs, fs)
        aux["rmse_f"] = compute_rmse(delta_fs)
        aux["rel_rmse_f"] = compute_rel_rmse(delta_fs, fs)
        aux["q95_f"] = compute_q95(delta_fs)
    if stress_computed:
        delta_stress = to_numpy(torch.cat(delta_stress_list, dim=0))
        delta_stress_per_atom = to_numpy(torch.cat(delta_stress_per_atom_list, dim=0))
        aux["mae_stress"] = compute_mae(delta_stress)
        aux["rmse_stress"] = compute_rmse(delta_stress)
        aux["rmse_stress_per_atom"] = compute_rmse(delta_stress_per_atom)
        aux["q95_stress"] = compute_q95(delta_stress)
    if virials_computed:
        delta_virials = to_numpy(torch.cat(delta_virials_list, dim=0))
        delta_virials_per_atom = to_numpy(torch.cat(delta_virials_per_atom_list, dim=0))
        aux["mae_virials"] = compute_mae(delta_virials)
        aux["rmse_virials"] = compute_rmse(delta_virials)
        aux["rmse_virials_per_atom"] = compute_rmse(delta_virials_per_atom)
        aux["q95_virials"] = compute_q95(delta_virials)
    if Mus_computed:
        delta_mus = to_numpy(torch.cat(delta_mus_list, dim=0))
        delta_mus_per_atom = to_numpy(torch.cat(delta_mus_per_atom_list, dim=0))
        mus = to_numpy(torch.cat(mus_list, dim=0))
        aux["mae_mu"] = compute_mae(delta_mus)
        aux["mae_mu_per_atom"] = compute_mae(delta_mus_per_atom)
        aux["rel_mae_mu"] = compute_rel_mae(delta_mus, mus)
        aux["rmse_mu"] = compute_rmse(delta_mus)
        aux["rmse_mu_per_atom"] = compute_rmse(delta_mus_per_atom)
        aux["rel_rmse_mu"] = compute_rel_rmse(delta_mus, mus)
        aux["q95_mu"] = compute_q95(delta_mus)
    if dmas_computed:
        delta_dmas = to_numpy(torch.cat(delta_dmas_list, dim=0))
        dmas = to_numpy(torch.cat(dmas_list, dim=0))
        aux["mae_dma"] = compute_mae(delta_dmas)
        aux["rel_mae_dma"] = compute_rel_mae(delta_dmas, dmas)
        aux["rmse_dma"] = compute_rmse(delta_dmas)
        aux["rel_rmse_dma"] = compute_rel_rmse(delta_dmas, dmas)
        aux["q95_dma"] = compute_q95(delta_dmas)
        if delta_dmas.shape[0] > 0:
            aux['rmse_charges'] = compute_rmse(delta_dmas[:,0:1])
        if delta_dmas.shape[1] > 1:
            aux['rmse_local_dipoles'] = compute_rmse(delta_dmas[:,1:4])
    if esps_computed:
        delta_esps = to_numpy(torch.cat(delta_esps_list, dim=0))
        esps = to_numpy(torch.cat(esps_list, dim=0))
        aux["mae_esp"] = compute_mae(delta_esps)
        aux["rel_mae_esp"] = compute_rel_mae(delta_esps, esps)
        aux["rmse_esp"] = compute_rmse(delta_esps)
        aux["rel_rmse_esp"] = compute_rel_rmse(delta_esps, esps)
        aux["q95_esp"] = compute_q95(delta_esps)
    if polarizability_computed:
        delta_polarizability = to_numpy(torch.cat(delta_polarizability_list, dim=0))
        delta_polarizability_per_atom = to_numpy(torch.cat(delta_polarizability_per_atom_list, dim=0))
        aux["mae_polarizability"] = compute_mae(delta_polarizability)
        aux["rmse_polarizability"] = compute_rmse(delta_polarizability)
        aux["rmse_polarizability_per_atom"] = compute_rmse(delta_polarizability_per_atom)
        aux["q95_polarizability"] = compute_q95(delta_polarizability)
    if total_charge_computed:
        delta_total_charge = to_numpy(torch.cat(delta_total_charge_list, dim=0))
        aux["mae_total_charge"] = compute_mae(delta_total_charge)
        aux["rmse_total_charge"] = compute_rmse(delta_total_charge)
        aux["q95_total_charge"] = compute_q95(delta_total_charge)
    if fermi_level_computed:
        delta_fermi_level = to_numpy(torch.cat(delta_fermi_level_list, dim=0))
        aux["mae_fermi_level"] = compute_mae(delta_fermi_level)
        aux["rmse_fermi_level"] = compute_rmse(delta_fermi_level)
        aux["q95_fermi_level"] = compute_q95(delta_fermi_level)

    aux.update(response_errors.results())
    aux["time"] = time.time() - start_time

    for name, param in model.named_parameters():
        param.requires_grad = True

    return avg_loss, aux



def valid_err_log(
    valid_loss,
    eval_metrics,
    logger,
    log_errors,
    epoch,
    loss_fn=None,
):
    eval_metrics["mode"] = "eval"
    eval_metrics["epoch"] = epoch
    logger.log(eval_metrics)

    if log_errors == "PerAtomRMSE":
        error_e = eval_metrics["rmse_e_per_atom"] * 1e3
        error_f = eval_metrics["rmse_f"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_E_per_atom={error_e:.1f} meV, RMSE_F={error_f:.1f} meV / A"
        )
    elif log_errors == "FullRMSE":
        for level, line in full_rmse_lines(valid_loss, eval_metrics, epoch, loss_fn):
            logging.log(level, line)
    elif (
        log_errors == "PerAtomRMSEstressvirials"
        and eval_metrics["rmse_stress_per_atom"] is not None
    ):
        error_e = eval_metrics["rmse_e_per_atom"] * 1e3
        error_f = eval_metrics["rmse_f"] * 1e3
        error_stress = eval_metrics["rmse_stress_per_atom"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_E_per_atom={error_e:.1f} meV, RMSE_F={error_f:.1f} meV / A, RMSE_stress_per_atom={error_stress:.1f} meV / A^3"
        )
    elif (
        log_errors == "PerAtomRMSEstressvirials"
        and eval_metrics["rmse_virials_per_atom"] is not None
    ):
        error_e = eval_metrics["rmse_e_per_atom"] * 1e3
        error_f = eval_metrics["rmse_f"] * 1e3
        error_virials = eval_metrics["rmse_virials_per_atom"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_E_per_atom={error_e:.1f} meV, RMSE_F={error_f:.1f} meV / A, RMSE_virials_per_atom={error_virials:.1f} meV"
        )
    elif log_errors == "TotalRMSE":
        error_e = eval_metrics["rmse_e"] * 1e3
        error_f = eval_metrics["rmse_f"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_E={error_e:.1f} meV, RMSE_F={error_f:.1f} meV / A"
        )
    elif log_errors == "PerAtomMAE":
        error_e = eval_metrics["mae_e_per_atom"] * 1e3
        error_f = eval_metrics["mae_f"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, MAE_E_per_atom={error_e:.1f} meV, MAE_F={error_f:.1f} meV / A"
        )
    elif log_errors == "TotalMAE":
        error_e = eval_metrics["mae_e"] * 1e3
        error_f = eval_metrics["mae_f"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, MAE_E={error_e:.1f} meV, MAE_F={error_f:.1f} meV / A"
        )
    elif log_errors == "DipoleRMSE":
        error_mu = eval_metrics["rmse_mu_per_atom"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_MU_per_atom={error_mu:.2f} mDebye"
        )
    elif log_errors == "EnergyDipoleRMSE":
        error_e = eval_metrics["rmse_e_per_atom"] * 1e3
        error_f = eval_metrics["rmse_f"] * 1e3
        error_mu = eval_metrics["rmse_mu_per_atom"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_E_per_atom={error_e:.1f} meV, RMSE_F={error_f:.1f} meV / A, RMSE_Mu_per_atom={error_mu:.2f} mDebye"
        )
    elif log_errors == "DensityCoefficientsRMSE":
        error_dma = eval_metrics["rmse_dma"] * 1e3
        rel_error_dma = eval_metrics["rel_rmse_dma"]
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_DMA={error_dma:.1f} me, rel_RMSE_DMA={rel_error_dma:.2f} %"
        )
    elif log_errors == "DensityEnergyRMSE":
        error_e = eval_metrics["rmse_e_per_atom"] * 1e3
        error_f = eval_metrics["rmse_f"] * 1e3
        error_dma = eval_metrics["rmse_dma"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_E_per_atom={error_e:.1f} meV, RMSE_F={error_f:.1f} meV / A, RMSE_DMA={error_dma:.1f} me"
        )
    elif log_errors == "DipoleRMSE":
        error_mu = eval_metrics["rmse_mu_per_atom"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_MU_per_atom={error_mu:.6f} meA/atom"
        )
    elif log_errors == "DensityDipoleRMSE":
        error_dma = eval_metrics["rmse_dma"] * 1e3
        error_mu = eval_metrics["rmse_mu_per_atom"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_DMA={error_dma:.1f} me, RMSE_MU_per_atom={error_mu:.6f} meA/atom"
        )
    elif log_errors == "EnergyDensityDipoleRMSE":
        error_e = eval_metrics["rmse_e_per_atom"] * 1e3
        error_f = eval_metrics["rmse_f"] * 1e3
        error_dma = eval_metrics["rmse_dma"] * 1e3
        if not "rmse_mu_per_atom" in eval_metrics:
            error_mu = "NO DIPOLES FOUND VALID SET WHEN LOGGING"
        else:
            error_mu = eval_metrics["rmse_mu_per_atom"] * 1e3
            error_mu = f"{error_mu:.2f}"
        if not "rmse_polarizability_per_atom" in eval_metrics:
            error_polarizability = "no polarizability found"
        else:
            error_polarizability = eval_metrics["rmse_polarizability_per_atom"] * 1e3
            error_polarizability = f"{error_polarizability:.2f}"
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_E_per_atom={error_e:.1f} meV, RMSE_F={error_f:.1f} meV / A, RMSE_DMA={error_dma:.1f} me, RMSE_Mu_per_atom={error_mu} meA, RMSE_polarizability_per_atom={error_polarizability} me A^2 / V"
        )
    elif log_errors == "EnergyDipolePotentialsRMSE":
        error_e = eval_metrics["rmse_e_per_atom"] * 1e3
        error_f = eval_metrics["rmse_f"] * 1e3
        if not "rmse_mu_per_atom" in eval_metrics:
            error_mu = "NO DIPOLES FOUND VALID SET WHEN LOGGING"
        else:
            error_mu = eval_metrics["rmse_mu_per_atom"] * 1e3
            error_mu = f"{error_mu:.2f}"
        error_esp = eval_metrics["rmse_esp"] * 1e3
        logging.info(
            f"Epoch {epoch}: loss={valid_loss:.4f}, RMSE_E_per_atom={error_e:.1f} meV, RMSE_F={error_f:.1f} meV / A, RMSE_Mu_per_atom={error_mu} meA, RMSE_ESP={error_esp:.1f} mV"
        )


# targets of the FullRMSE epoch line and error table: name, column, unit, digits, metric of evaluate (in thousandths
# of its unit) and the loss terms that train it. Energy and forces are always shown, every other target where the
# frames have its label or a loss trains it. No loss trains the band edges (None): they are shown where the frames
# have a Fermi level and a band gap.
FULL_RMSE = (
    ("E_per_atom", "E / meV / atom", "meV", 1, "rmse_e_per_atom", ()),
    ("F", "F / meV / A", "meV / A", 1, "rmse_f", ()),
    ("stress", "stress / meV / A^3", "meV / A^3", 1, "rmse_stress", ("stress",)),
    ("virials_per_atom", "virials / meV / atom", "meV", 1, "rmse_virials_per_atom", ("stress",)),
    ("Mu_per_atom", "dipole / me A / atom", "meA", 2, "rmse_mu_per_atom", ("dipole", "dipole_per_atom")),
    ("polarizability_per_atom", "polarizability / me A^2 / V / atom", "me A^2 / V", 2,
     "rmse_polarizability_per_atom", ("polarizability",)),
    ("DMA", "DMA / me A^l", "me A^l", 2, "rmse_dma", ("atomic_multipoles",)),
    ("Q", "Q / me", "me", 2, "rmse_total_charge", ("total_charge", "total_charge_per_atom")),
    ("rho", "rho {} A / me / A^3", "me / A^3", 2, "fourier_density", ("fourier_density",)),
    ("ESP", "ESP {} A / mV", "mV", 1, "fourier_potential", ("fourier_potential",)),
    ("mag", "mag {} A / m muB / A^3", "m muB / A^3", 2, "fourier_magnetization_density",
     ("fourier_magnetization_density",)),
    ("magmom_per_atom", "magmom / m muB / atom", "m muB", 2, "rmse_magnetic_moment",
     ("fourier_magnetization_density",)),
    ("Fmag", "Fmag / meV / muB", "meV / muB", 1, "rmse_magnetic_forces", ("magnetic_forces",)),
    ("EF", "EF / meV", "meV", 1, "rmse_fermi_level", ("fermi_level", "fermi_level_per_atom")),
    ("WF", "WF / meV", "meV", 1, "rmse_work_function", ("vacuum_potential",)),
    ("ESPvac", "ESPvac / mV", "mV", 1, "rmse_vacuum_potential", ("vacuum_potential",)),
    ("VBM_CBM", "VBM_CBM / meV", "meV", 1, "rmse_vbm_cbm", None),
    ("Eg", "Eg / meV", "meV", 1, "rmse_band_gap", ("band_gap", "dos")),
    ("QFLS", "QFLS / meV", "meV", 1, "rmse_quasi_fermi_level_splitting", ("quasi_fermi_level_splitting",)),
    ("DOS", "DOS / me / atom", "me", 1, "rmse_dos", ("dos",)),
)


def fourier_smearing_widths(loss_fn):
    """Smearing widths (A) at which each Fourier field is validated: those of its loss, else 0 A (raw); a
    magnetization density at the default widths of its loss."""
    losses = getattr(loss_fn, "loss_fns", {})
    return {key: list(losses[key].smearing_widths) if isinstance(losses.get(key), FourierError) else untrained
            for key, untrained in (("fourier_density", [0.0]), ("fourier_potential", [0.0]),
                                   ("fourier_magnetization_density",
                                    list(FourierMagnetizationDensityError.smearing_widths)))}


def full_rmse_targets(loss_fn, *metrics):
    """Targets of FULL_RMSE that the loss trains or one of the metrics holds: (name, column, unit, digits, keys)."""
    terms, widths, shown = set(getattr(loss_fn, "loss_fns", {})), fourier_smearing_widths(loss_fn), []
    for name, column, unit, digits, metric, needs in FULL_RMSE:
        label = "/".join(f"{w:g}" for w in widths.get(metric, ()))
        keys = [f"rmse_{metric}_{w:g}A" for w in widths[metric]] if metric in widths else [metric]
        held = metric != "rmse_total_charge" and any(isinstance(m.get(key), float) for m in metrics for key in keys)
        if needs == () or terms & set(needs or ()) or held:
            shown.append((f"{name}({label} A)" if label else name, column.format(label), unit, digits, keys))
    return shown


def thousandths(metrics, key, digits):
    value = metrics.get(key)
    return f'{float("nan") if value is None or isinstance(value, str) else 1e3 * float(value):.{digits}f}'


def full_rmse_lines(valid_loss, metrics, epoch, loss_fn):
    """The FullRMSE epoch line, then the frames of the largest errors for the debug log: (logging level, text)."""
    values = ", ".join(f'RMSE_{name}={"/".join(thousandths(metrics, key, digits) for key in keys)} {unit}'
                       for name, _, unit, digits, keys in full_rmse_targets(loss_fn, metrics))
    lines = [(logging.INFO, f"Epoch {epoch}: loss={valid_loss:.4f}, {values}")]
    for name, key in (("the energy per atom", "largest_energy"), ("the Fermi level", "largest_fermi_level"),
                      ("the work function", "largest_work_function"), ("the band gap", "largest_band_gap"),
                      ("the quasi-Fermi level splitting", "largest_quasi_fermi_level_splitting")):
        if metrics.get(key):
            lines.append((logging.DEBUG, f"Largest validation errors of {name}, label - model (meV) and share of "
                                         f"the squared error: {metrics[key]}"))
    return lines


def frame_names(batch, numbers):
    """Every frame of a batch by its energy label and composition, such as '-134.5194 O10Si4'."""
    energies = batch.energy.detach().cpu().numpy() if batch.energy is not None else np.full(batch.num_graphs, np.nan)
    if numbers is None:
        return [f"{energy:.4f}" for energy in energies]
    counts = scatter_sum(batch.node_attrs, batch.batch, dim=0, dim_size=batch.num_graphs)
    counts = counts.cpu().numpy().round().astype(int)
    return [f"{energy:.4f} " + "".join(f"{chemical_symbols[int(z)]}{n}" for z, n in zip(numbers, row) if n)
            for energy, row in zip(energies, counts)]


def largest_errors(delta, names, count=5):
    """The frames of the largest errors, label - model in thousandths and share of the squared error, and the RMSE of
    the other frames."""
    delta = np.ravel(delta)
    worst = np.argsort(-np.abs(delta))[:count]
    rest = np.delete(delta, worst)
    text = ", ".join(f"{names[i]}: {1e3 * delta[i]:+.0f} ({100 * delta[i]**2 / max((delta**2).sum(), 1e-300):.0f}%)"
                     for i in worst)
    if len(rest):
        text += f"; RMSE of the other {len(rest)} frames {1e3 * np.sqrt(np.mean(rest**2)):.1f}"
    return text


class ResponseErrors:
    """Validation errors of the Fermi level, vacuum potential, work function, band edges, density of states, magnetic
    moment, magnetic forces, quasi-Fermi level splitting and Fourier fields over the batches of evaluate, and the frames
    of the largest errors."""

    def __init__(self, model, loss_fn):
        self.numbers = getattr(model, "atomic_numbers", None)
        self.smearing_widths = fourier_smearing_widths(loss_fn)
        self.deltas = {key: [] for key in ("energy", "fermi_level", "vacuum_potential", "work_function", "band_gap",
                                           "vbm_cbm", "dos", "magnetic_moment", "magnetic_forces",
                                           "quasi_fermi_level_splitting")}
        self.frames = {key: [] for key in ("energy", "fermi_level", "work_function", "band_gap",
                                           "quasi_fermi_level_splitting")}
        self.fourier = {}

    def add(self, batch, output):
        names = frame_names(batch, self.numbers)
        num_atoms = batch.ptr[1:] - batch.ptr[:-1]

        def keep(key, delta, observed):
            self.deltas[key].append(delta[observed])
            if key in self.frames:
                self.frames[key] += [name for name, kept in zip(names, observed.tolist()) if kept]
        if output.get("energy") is not None and batch.energy is not None:
            observed = torch.ones_like(batch.energy, dtype=torch.bool)
            keep("energy", (batch.energy - output["energy"]) / num_atoms, observed)
        if output.get("fermi_level") is not None and batch.fermi_level is not None:
            keep("fermi_level", batch.fermi_level - output["fermi_level"], batch.fermi_level_weight > 0.0)
        if output.get("vacuum_potential") is not None:
            observed = batch.vacuum_potential_weight > 0.0
            keep("vacuum_potential", batch.vacuum_potential - output["vacuum_potential"], observed)
            keep("work_function", batch.vacuum_potential - batch.fermi_level - output["vacuum_potential"]
                 + output["fermi_level"], observed & (batch.fermi_level_weight > 0.0))
        if output.get("band_gap") is not None:
            observed = batch.band_gap_weight > 0.0
            keep("band_gap", batch.band_gap - output["band_gap"], observed)
            # the band edges of DFT lie half its band gap below and above its Fermi level
            edges = batch.fermi_level[:, None] + 0.5 * batch.band_gap[:, None] * batch.band_gap.new_tensor([-1.0, 1.0])
            keep("vbm_cbm", edges - torch.stack((output["valence_band_maximum"], output["conduction_band_minimum"]),
                                                -1), observed & (batch.fermi_level_weight > 0.0))
        if output.get("quasi_fermi_level_splitting") is not None:
            # dE/dX of the excited frames that have its label
            observed = (batch.quasi_fermi_level_splitting_weight > 0.0) & (batch.excited_electrons.reshape(-1) != 0.0)
            keep("quasi_fermi_level_splitting", batch.quasi_fermi_level_splitting.reshape(-1)
                 - output["quasi_fermi_level_splitting"].reshape(-1), observed)
        if output.get("magnetic_forces") is not None:
            # -dE/dm of the frames with this label, at the moments of DFT
            held = (batch.magnetic_forces_weight > 0.0)[batch.batch]
            errors = (batch.magnetic_forces - output["magnetic_forces"])[held]
            self.deltas["magnetic_forces"].append(errors.reshape(-1))
        if output.get("dos_electrons") is not None:
            squares, observed = dos_squared_errors(batch, output)
            keep("dos", squares.sqrt(), observed & (batch.dos_weight > 0.0))
        key = "fourier_magnetization_density"
        if output.get(key) is not None and batch[key].numel():
            # the total moment of the label, its mode k = 0
            volume = torch.linalg.det(batch.cell.reshape(-1, 3, 3)).abs()
            moment = fourier_label(batch, output, key)[0][:, 0, 0] * volume / int(output["k_vectors_grid_shape"].prod())
            keep("magnetic_moment", (moment - output["magnetic_moment"]) / num_atoms, batch[key + "_weight"] > 0.0)
        for key, widths in self.smearing_widths.items():
            if output.get(key) is not None and batch[key].numel():
                observed = batch[key + "_weight"] > 0.0
                for width, errors in zip(widths, spectral_errors(batch, output, key, widths)):
                    self.fourier.setdefault(f"rmse_{key}_{width:g}A", []).append(errors[observed])

    def results(self):
        metrics = {}
        for key, deltas in self.deltas.items():
            delta = to_numpy(torch.cat(deltas)) if deltas else np.zeros(0)
            if not len(delta):
                continue
            if key != "energy":
                metrics[f"mae_{key}"] = compute_mae(delta)
                metrics[f"rmse_{key}"] = compute_rmse(delta)
                metrics[f"q95_{key}"] = compute_q95(delta)
            if key in self.frames:
                metrics[f"largest_{key}"] = largest_errors(delta, self.frames[key])
        for name, errors in self.fourier.items():
            metrics[name] = float(np.sqrt(to_numpy(torch.cat(errors)).mean()))
        return metrics
