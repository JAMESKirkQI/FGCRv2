# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------

import math
import sys
from typing import Iterable, Optional
import torch
from timm.data import Mixup
from timm.utils import accuracy, AverageMeter
from torch import optim

import util.misc as misc
import util.lr_sched as lr_sched
from torchjd.aggregation import *
from torchjd import mtl_backward

from util.auto_lambda import AutoLambda
from util.ug_backward import grad_balance


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                    mixup_fn: Optional[Mixup] = None, log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 100 if len(data_loader) < 1000 else 1000

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)
            # lr_sched.adjust_joint_training_lambda(data_iter_step / len(data_loader) + epoch, args)
        if args.multi_stage:
            samples, bool_masked_pos = samples
            samples = samples.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            bool_masked_pos = bool_masked_pos.to(device, non_blocking=True).to(torch.bool)
        else:
            samples = samples.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            samples_mixup, targets = mixup_fn(samples, targets)
        else:
            samples_mixup = samples
        with torch.amp.autocast('cuda'):
            if args.multi_stage:
                loss_rec, loss_hog, loss_fgc, outputs = model(samples, samples_mixup, bool_masked_pos, args)
            else:
                loss_rec, loss_hog, loss_fgc, outputs = model(samples, samples_mixup, args)
            predicted_class, latent_vanilla, latent = outputs if isinstance(outputs, list) else [outputs, None, None]
            # total loss
            if args.FGCRv2:
                loss_cls = args.cls_lambda * criterion(predicted_class, targets)
                loss_hog = (1 - args.cls_lambda) * args.hog_lambda * loss_hog
                loss_rec = (1 - args.cls_lambda) * loss_rec
                loss_fgc = (1 - args.cls_lambda) * args.fgc_lambda * loss_fgc
                loss = loss_cls + loss_rec + loss_hog + loss_fgc
            else:
                loss_cls = args.cls_lambda * criterion(predicted_class, targets)
                loss_rec = (1 - args.cls_lambda) * loss_rec
                loss_fgc = (1 - args.cls_lambda) * args.fgc_lambda * loss_fgc
                loss = loss_cls + loss_rec + loss_hog + loss_fgc

        loss_value = loss.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            sys.exit(1)

        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)

        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()

        torch.cuda.synchronize()
        metric_logger.update(loss=loss_value)
        metric_logger.update(cls=loss_cls)
        metric_logger.update(rec=loss_rec)
        metric_logger.update(hog=loss_hog)
        metric_logger.update(fgc=loss_fgc)

        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(data_loader, model, device, args):
    criterion = torch.nn.CrossEntropyLoss()

    metric_logger = misc.MetricLogger(delimiter="  ")
    header = 'Test:'
    # switch to evaluation mode
    singular_meter = AverageMeter()
    model.eval()
    print_freq = 100 if len(data_loader) <= 10000 else 1000
    for batch in metric_logger.log_every(data_loader, print_freq, header):
        images = batch[0]
        target = batch[-1]
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # compute output
        with torch.amp.autocast("cuda"):
            output = model.forward_test(images, args)
            loss = criterion(output, target)
        acc1, acc5 = accuracy(output, target, topk=(1, 5))

        batch_size = images.shape[0]
        metric_logger.update(testing_loss=loss.item())
        metric_logger.meters['acc1'].update(acc1.item(), n=batch_size)
        metric_logger.meters['acc5'].update(acc5.item(), n=batch_size)
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print('* Acc@1 {top1.global_avg:.3f} Acc@5 {top5.global_avg:.3f} loss {losses.global_avg:.3f}'
          .format(top1=metric_logger.acc1, top5=metric_logger.acc5, losses=metric_logger.testing_loss))
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def train_one_epoch_mtl(model: torch.nn.Module, criterion: torch.nn.Module,
                        data_loader: Iterable, optimizer: torch.optim.Optimizer,
                        device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                        mixup_fn: Optional[Mixup] = None, aggregator=None, log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 50 if args.data_path != "imagenet" else 1000

    accum_iter = args.accum_iter

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)
        if args.multi_stage:
            samples, bool_masked_pos = samples
            samples = samples.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            bool_masked_pos = bool_masked_pos.to(device, non_blocking=True).to(torch.bool)
        else:
            samples = samples.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            samples_mixup, targets = mixup_fn(samples, targets)
        else:
            samples_mixup = samples
        loss = 0.0
        if args.multi_stage:
            # swin pvt svt
            loss_rec, loss_hog, loss_fgc, outputs = model(samples, samples_mixup, bool_masked_pos, args)
        else:
            loss_rec, loss_hog, loss_fgc, outputs = model(samples, samples_mixup, args)

        predicted_class, latent_vanilla, latent = outputs if isinstance(outputs, list) else [outputs, None, None]
        # total loss
        loss_cls = criterion(predicted_class, targets)
        loss_hog = loss_hog
        loss_rec = loss_rec
        loss_fgc = args.fgc_lambda * loss_fgc

        loss_fgcr = loss_fgc + loss_rec
        loss_value = loss_cls + loss_rec + loss_hog
        if not math.isfinite(loss_value.item()):
            print("Loss is {}, stopping training".format(loss_value.item()))
            sys.exit(1)

        mtl_backward(losses=[loss_cls, loss_fgcr, loss_hog],
                     features=[latent, latent_vanilla],
                     aggregator=aggregator, retain_graph=True)
        loss_scaler.step(optimizer)
        loss_scaler.update()  # Added
        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()
        torch.cuda.synchronize()
        metric_logger.update(loss=loss_value)
        metric_logger.update(cls=loss_cls)
        metric_logger.update(rec=loss_rec)
        metric_logger.update(hog=loss_hog)
        metric_logger.update(fgc=loss_fgc)

        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def train_one_epoch_atl_lambda(model: torch.nn.Module, criterion: torch.nn.Module,
                               data_loader_train: Iterable, data_loader_val: Iterable, autol: AutoLambda,
                               optimizer: torch.optim.Optimizer, meta_optimizer: torch.optim.Optimizer,
                               device: torch.device, epoch: int, loss_scaler, max_norm: float = 0,
                               mixup_fn: Optional[Mixup] = None, aggregator=None, log_writer=None, args=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 50 if args.data_path != "imagenet" else 1000

    accum_iter = args.accum_iter
    criterion_CE = torch.nn.CrossEntropyLoss()
    optimizer.zero_grad()
    dataset_val = iter(data_loader_val)
    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))
    set_run = True
    for data_iter_step, (samples, targets) in enumerate(metric_logger.log_every(data_loader_train, print_freq, header)):

        # we use a per iteration (instead of per epoch) lr scheduler
        if data_iter_step % accum_iter == 0:
            alpha = lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader_train) + epoch, args)
        if args.multi_stage:
            samples, bool_masked_pos = samples
            samples = samples.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            bool_masked_pos = bool_masked_pos.to(device, non_blocking=True).to(torch.bool)
        else:
            samples = samples.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            bool_masked_pos = None

        if mixup_fn is not None:
            samples_mixup, targets = mixup_fn(samples, targets)
        else:
            samples_mixup = samples

        if set_run:
            try:
                val_x, val_y = next(dataset_val)
                val_x = val_x.to(device, non_blocking=True)
                val_y = val_y.to(device, non_blocking=True)
                # val_target = {task_id: val_target[task_id].to(device) for task_id in train_tasks.keys()}
                meta_optimizer.zero_grad()
                autol.unrolled_backward(samples, samples_mixup, targets, val_x, val_y, alpha, meta_optimizer,
                                        criterion_CE, args, bool_masked_pos)
                meta_optimizer.step()
            except StopIteration:
                set_run = False

        if (data_iter_step + 1) % accum_iter == 0:
            optimizer.zero_grad()
        loss = 0.0
        loss_rec = 0
        loss_hog = 0
        loss_fgc = 0
        with torch.amp.autocast("cuda"):
            if args.multi_stage:
                # swin pvt svt
                loss_rec, loss_hog, loss_fgc, outputs = model(samples, samples_mixup, bool_masked_pos, args)
            else:
                loss_rec, loss_hog, loss_fgc, outputs = model(samples, samples_mixup, args)

        predicted_class, latent_vanilla, latent = outputs if isinstance(outputs, list) else [outputs, None, None]
        # total loss
        loss_cls = criterion(predicted_class, targets)
        loss_fgcr = args.fgc_lambda * loss_fgc + loss_rec
        loss_value = loss_cls + loss_rec + loss_hog
        if not math.isfinite(loss_value.item()):
            print("Loss is {}, stopping training".format(loss_value.item()))
            sys.exit(1)
        train_loss = [loss_cls, loss_fgcr, loss_hog]
        for i, w in enumerate(autol.meta_weights):
            loss += w * train_loss[i]
        loss /= accum_iter
        loss_scaler(loss, optimizer, clip_grad=max_norm,
                    parameters=model.parameters(), create_graph=False,
                    update_grad=(data_iter_step + 1) % accum_iter == 0)

        torch.cuda.synchronize()
        metric_logger.update(loss=loss_value)
        metric_logger.update(cls=loss_cls)
        metric_logger.update(rec=loss_rec)
        metric_logger.update(hog=loss_hog)
        metric_logger.update(fgc=loss_fgc)
        metric_logger.update(ce_lambda=autol.meta_weights[0].item())
        metric_logger.update(fgcr_lambda=autol.meta_weights[1].item())
        metric_logger.update(hog_lambda=autol.meta_weights[2].item())

        min_lr = 10.
        max_lr = 0.
        for group in optimizer.param_groups:
            min_lr = min(min_lr, group["lr"])
            max_lr = max(max_lr, group["lr"])

        metric_logger.update(lr=max_lr)

        loss_value_reduce = misc.all_reduce_mean(loss_value)
        if log_writer is not None and (data_iter_step + 1) % accum_iter == 0:
            """ We use epoch_1000x as the x-axis in tensorboard.
            This calibrates different curves when batch size changes.
            """
            epoch_1000x = int((data_iter_step / len(data_loader_train) + epoch) * 1000)
            log_writer.add_scalar('loss', loss_value_reduce, epoch_1000x)
            log_writer.add_scalar('lr', max_lr, epoch_1000x)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}
