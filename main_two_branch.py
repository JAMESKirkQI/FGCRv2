import argparse
import datetime
import json
import numpy as np
import os
import time

from pathlib import Path

from torch import optim

from util.auto_lambda import create_task_flags, AutoLambda
from util.utils import remove_possible_prefix

os.environ['TORCH_USE_CUDA_DSA'] = '1'
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
from torchjd.aggregation import MGDA, UPGrad, CAGrad, PCGrad, IMTLG, AlignedMTL

torch.cuda.device_count()
import timm

from transformer_models.create_models import create_model

assert timm.__version__ == "0.6.12"  # version check
from timm.models.layers import trunc_normal_
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
import timm.optim.optim_factory as optim_factory

import util.misc as misc
from datas.datasets import build_dataset
from util.pos_embed import interpolate_pos_embed
from util.misc import NativeScalerWithGradNormCount as NativeScaler

from engine_two_branch import train_one_epoch, evaluate, train_one_epoch_mtl, train_one_epoch_atl_lambda


def get_args_parser():
    parser = argparse.ArgumentParser('FGCR for image classification', add_help=False)
    # Model parameters
    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--num_workers', default=15, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')
    parser.add_argument('--model', default='fgcr_vit_tiny', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')
    parser.add_argument('--patch_size', default=16, type=int,
                        help='images input size')
    parser.add_argument('--pixels_per_cell', default=16, type=int,
                        help='the size of images to hog per cell')
    parser.add_argument('--mask_ratio', default=0.75, type=float,
                        help='Masking ratio (percentage of removed patches).')
    parser.add_argument('--views', default=3, type=int,
                        help='multi-views for contrastive learning and masked autoencoder.')

    parser.add_argument('--cls_lambda', default=0.1, type=float,
                        help='Loss for joint training .')
    parser.add_argument('--fgc_lambda', default=0.001, type=float,
                        help='consistency Loss ')
    parser.add_argument('--hog_lambda', default=0.001, type=float,
                        help='hog_lambda Loss ')
    parser.add_argument('--latent_decay', default=1.0, type=float,
                        help='the ratio of fusing the cls token and latent_cls token')
    parser.add_argument('--beta', default=2.0, type=float,
                        help='loss_type with beta')
    parser.add_argument('--loss_type', type=str, default='mse',
                        help='loss_type')
    parser.add_argument('--mtl', type=str, default=None,
                        help='Multi-Task Learning as Multi-Objective Optimization')
    parser.add_argument('--autol_lr', default=1e-3, type=float, help='learning rate for auto-lambda')
    parser.add_argument('--autol_init', default=0.1, type=float, help='initialisation for auto-lambda')
    parser.add_argument('--drop_path', type=float, default=0.0, metavar='PCT',
                        help='Drop path rate (default: 0.1)')
    # msak transform
    parser.add_argument('--token_size', default=16, type=int,
                        help='Loss weightage .')
    parser.add_argument('--vis_mask_ratio', default=0.25, type=float,
                        help='second vis_mask_ratio')
    # Optimizer parameters
    parser.add_argument('--clip_grad', type=float, default=None, metavar='NORM',
                        help='Clip gradient norm (default: None, no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')
    parser.add_argument('--lr', type=float, default=1e-3, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--layer_decay', type=float, default=0.75,
                        help='layer-wise lr decay from ELECTRA/BEiT')
    parser.add_argument('--min_lr', type=float, default=1e-6, metavar='LR',
                        # parser.add_argument('--min_lr', type=float, default=1e-5, metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')
    # Epochs
    parser.add_argument('--current_ep', default=0, type=int)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--joint_epochs', default=100, type=int)
    parser.add_argument('--joint_decay', default='common', type=str, help='decay with joint training loss')
    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='epochs to warmup LR')

    # Augmentation parameters
    parser.add_argument('--color_jitter', type=float, default=None, metavar='PCT',
                        help='Color jitter factor (enabled only when not using Auto/RandAug)')
    parser.add_argument('--aa', type=str, default='rand-m9-mstd0.5-inc1', metavar='NAME',
                        help='Use AutoAugment policy. "v0" or "original". " + "(default: rand-m9-mstd0.5-inc1)'),
    parser.add_argument('--smoothing', type=float, default=0.1,
                        help='Label smoothing (default: 0.1)')
    # * Random Erase params
    parser.add_argument('--reprob', type=float, default=0.25, metavar='PCT',
                        help='Random erase prob (default: 0.25)')
    parser.add_argument('--remode', type=str, default='pixel',
                        help='Random erase mode (default: "pixel")')
    parser.add_argument('--recount', type=int, default=1,
                        help='Random erase count (default: 1)')
    parser.add_argument('--resplit', action='store_true', default=False,
                        help='Do not random erase first (clean) augmentation split')
    # * Mixup params
    parser.add_argument('--mixup', type=float, default=0.1,
                        help='mixup alpha, mixup enabled if > 0.')
    parser.add_argument('--cutmix', type=float, default=0.1,
                        help='cutmix alpha, cutmix enabled if > 0.')
    parser.add_argument('--cutmix_minmax', type=float, nargs='+', default=None,
                        help='cutmix min/max ratio, overrides alpha and enables cutmix if set (default: None)')
    parser.add_argument('--mixup_prob', type=float, default=1.0,
                        help='Probability of performing mixup or cutmix when either/both is enabled')
    parser.add_argument('--mixup_switch_prob', type=float, default=0.5,
                        help='Probability of switching to cutmix when both mixup and cutmix enabled')
    parser.add_argument('--mixup_mode', type=str, default='batch',
                        help='How to apply mixup/cutmix params. Per "batch", "pair", or "elem"')

    # Dataset parameters
    parser.add_argument('--data_path', default='flowers102', type=str,
                        # parser.add_argument('--data_path', default='imagenet', type=str,
                        help='dataset path')
    parser.add_argument('--nb_classes', default=102, type=int,
                        help='number of the classification types')
    parser.add_argument('--subset_size', default=1, type=float,
                        help='percentage (as decimal) of imagenet subset to use')
    parser.add_argument('--perturb_perspective', action='store_true',
                        help='whether to perform random perspective transform on images')

    # Output setting
    parser.add_argument('--version', type=str, default='fgcr_autol',
                        help='version')
    parser.add_argument('--tips', type=str, default=None,
                        help='tips')
    parser.add_argument('--output_dir', type=str, default='output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=2025, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', action='store_true', default=False,
                        help='Enabling distributed evaluation (recommended during training for faster monitor')
    # * Finetuning params
    parser.add_argument('--finetune',
                        default='',
                        help='finetune from checkpoint')
    parser.add_argument('--global_pool', action='store_true')
    parser.set_defaults(global_pool=False)
    parser.add_argument('--frozen_emb', action='store_true')
    parser.set_defaults(frozen_emb=False)
    parser.add_argument('--cls_token', action='store_false', dest='global_pool',
                        help='Use class token instead of global pool for classification')
    # extra setting
    parser.add_argument('--FGCRv2', action='store_true',
                        help='reconstruct the masked patches of the hog')
    # parser.set_defaults(FGCRv2=False)
    # parser.set_defaults(FGCRv2=True)
    parser.add_argument('--mask_strategy', action='store_true',
                        help='随机mask的对比实验')
    parser.set_defaults(mask_strategy=False)

    parser.add_argument('--mask_regular', action='store_true',
                        help='mask_regular')
    parser.set_defaults(mask_regular=True)
    parser.add_argument('--multi_stage', action='store_true',
                        help='是否为32倍下采样model')
    parser.set_defaults(multi_stage=False)
    # parser.set_defaults(multi_stage=True)
    parser.add_argument('--norm_pix_loss', action='store_true',
                        help='Use (per-patch) normalized pixels as targets for computing loss')
    parser.set_defaults(norm_pix_loss=False)
    parser.add_argument('--scratch', action='store_true',
                        help='scratch')
    parser.set_defaults(scratch=False)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--distributed', default=False, type=bool)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    return parser


def main(args):
    misc.init_distributed_mode(args)

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    dataset_train = build_dataset(is_train=True, args=args)
    dataset_val = build_dataset(is_train=False, args=args)

    global_rank = 1
    if args.distributed:  # args.distributed:
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank,
                shuffle=True)  # shuffle=True to reduce monitor bias
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    else:
        sampler_train = torch.utils.data.RandomSampler(dataset_train)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    save_str = "dataset-{},model-{},v-{}/ep-{},jtep-{},bs-{},size-{}/lr-{},rec-{},cmsr-{},hog-{}/views-{},mix-{},cut-{},mask-{}/".format(
        args.data_path, args.model,
        2 if args.FGCRv2 else 1,
        args.epochs,
        args.joint_epochs,
        args.batch_size * args.accum_iter,
        args.input_size,
        args.lr,
        args.cls_lambda,
        args.fgc_lambda,
        args.hog_lambda,
        args.views,
        args.mixup,
        args.cutmix,
        args.mask_ratio,
    )
    save_str += "seed-{}".format(args.seed)
    save_str += ",norm" if args.norm_pix_loss else ""
    save_str += f",loss-{args.loss_type}" if args.loss_type is not None else ""
    save_str += ",beta-{}".format(args.beta) if args.loss_type == "smooth_l1" else ""
    save_str += ",sub-{}".format(args.subset_size) if args.subset_size != 1 else ""
    save_str += ",mtl-{}".format(args.joint_decay) if args.mtl is None else ",mtl-{}".format(args.mtl)
    save_str += ",tips-{}".format(args.tips) if args.tips is not None else ""
    save_str += ",norm_pix_loss" if args.norm_pix_loss else ""
    save_str += f",drop_path-{args.drop_path}" if args.drop_path > 0 else ""
    save_str += ",mask_strategy" if args.mask_strategy else ""
    save_str += ",frozen_emb" if args.frozen_emb else ""
    save_str += ",finetune" if args.finetune else ""
    args.output_dir = os.path.join(args.version, args.output_dir, save_str)
    if global_rank == 0 and args.log_dir is not None and not args.eval:
        os.makedirs(os.path.join(args.version, args.log_dir, save_str), exist_ok=True)
        log_writer = SummaryWriter(log_dir=os.path.join(args.version, args.log_dir, save_str))
    else:
        os.makedirs(os.path.join(args.version, args.log_dir, save_str), exist_ok=True)
        log_writer = SummaryWriter(log_dir=os.path.join(args.version, args.log_dir, save_str))

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    mixup_fn = None
    mixup_active = args.mixup > 0 or args.cutmix > 0. or args.cutmix_minmax is not None
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=args.mixup, cutmix_alpha=args.cutmix, cutmix_minmax=args.cutmix_minmax,
            prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
            label_smoothing=args.smoothing, num_classes=args.nb_classes)

    model = create_model(args)

    if args.finetune and not args.eval:
        checkpoint = torch.load(args.finetune, map_location='cpu')

        print("Load pre-trained checkpoint from: %s" % args.finetune)
        checkpoint_model = checkpoint['model']
        # MAE-lite to FGCRv2
        if "distill_d2" in args.finetune:
            checkpoint_model = remove_possible_prefix(checkpoint_model)
            for k in ['mask_token', 'decoder_pos_embed', 'decoder_embed.weight', 'decoder_embed.bias']:
                if k in checkpoint_model:
                    print(f"Removing key {k} from pretrained checkpoint")
                    del checkpoint_model[k]
        # FGCRv1 to FGCRv2
        if 'mask_token_rec' in checkpoint_model.keys():
            checkpoint_model["mask_token"] = checkpoint_model['mask_token_rec']
            del checkpoint_model['mask_token_rec']
        # Pixel -> HOG
        state_dict = model.state_dict()
        for k in ['decoder_pred.weight', 'decoder_pred.bias', 'decoder_norm.weight', 'decoder_norm.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        for k, v in checkpoint_model.items():
            if "decoder_rec" in k:
                del checkpoint_model[k]
                k = k.replace("decoder_rec.", "decoder_blocks.")
                checkpoint_model[k] = v
                print(f"Rename key {k} from pretrained checkpoint")

        # interpolate position embedding
        interpolate_pos_embed(model, checkpoint_model)

        # load pre-trained model
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)

        # if args.cls_token:
        # if args.global_pool:
        #     assert set(msg.missing_keys) == {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}
        # else:
        #     assert set(msg.missing_keys) == {'head.weight', 'head.bias'}

        # manually initialize fc layer
        trunc_normal_(model.head.weight, std=2e-5)

    if args.eval:
        checkpoint = torch.load(args.finetune, map_location='cpu')

        print("Load pre-trained checkpoint from: %s" % args.finetune)
        checkpoint_model = checkpoint['model']
        # interpolate position embedding
        interpolate_pos_embed(model, checkpoint_model)
        # load pre-trained model
        msg = model.load_state_dict(checkpoint_model, strict=False)
        model.to(device)
        print(msg)
        # eval
        test_stats = evaluate(data_loader_val, model, device, args)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")

        if log_writer is not None:
            log_writer.add_scalar('perf/test_acc1', test_stats['acc1'])
            log_writer.add_scalar('perf/test_acc5', test_stats['acc5'])
            log_writer.add_scalar('perf/test_loss', test_stats['testing_loss'])

        log_stats = {**{f'test_{k}': v for k, v in test_stats.items()}}

        if args.output_dir:
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
            f.write(json.dumps(log_stats) + "\n")
        exit(0)

    model.to(device)
    model_without_ddp = model
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # print("Model = %s" % str(model_without_ddp))
    print('number of params (M): %.2f' % (n_parameters / 1.e6))

    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
    # build optimizer with layer-wise lr decay (lrd)
    param_groups = optim_factory.param_groups_weight_decay(model_without_ddp, args.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    if torch.__version__ >= "2.4.0":
        loss_scaler_mtl = torch.amp.GradScaler("cuda")
    else:
        loss_scaler_mtl = torch.cuda.amp.GradScaler()
    if args.mtl is not None:
        if args.mtl == "CAGrad":
            aggregator = CAGrad(c=0.5)
            meta_optimizer = None
            autol = None
        elif args.mtl == "autol":
            train_tasks = create_task_flags(args)
            autol = AutoLambda(model, device, train_tasks, "CE", args.autol_init)
            # meta_weight_ls = np.zeros([args.joint_epochs, len(train_tasks)], dtype=np.float32)
            meta_optimizer = optim.Adam([autol.meta_weights], lr=args.autol_lr)
            aggregator = None
        else:
            aggregator = eval(args.mtl)()
            meta_optimizer = None
            autol = None
    else:
        aggregator = None
        meta_optimizer = None
        autol = None

    loss_scaler = NativeScaler()

    if args.smoothing > 0.:
        criterion = LabelSmoothingCrossEntropy(smoothing=args.smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    if mixup_fn is not None:
        # smoothing is handled with mixup label transform
        criterion = SoftTargetCrossEntropy()

    print("criterion = %s" % str(criterion))

    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0
    max_accuracy_top5 = 0.0
    state_reset = True
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        args.current_ep = epoch
        if args.current_ep >= args.joint_epochs and state_reset:
            data_loader_train = torch.utils.data.DataLoader(
                dataset_train, sampler=sampler_train,
                batch_size=eff_batch_size,
                num_workers=args.num_workers,
                pin_memory=args.pin_mem,
                drop_last=True,
            )
            data_loader_val = torch.utils.data.DataLoader(
                dataset_val, sampler=sampler_val,
                batch_size=eff_batch_size,
                num_workers=args.num_workers,
                pin_memory=args.pin_mem,
                drop_last=False
            )
            args.accum_iter = 1
            state_reset = False
            mixup_fn = Mixup(
                mixup_alpha=0.8, cutmix_alpha=1.0, cutmix_minmax=args.cutmix_minmax,
                prob=args.mixup_prob, switch_prob=args.mixup_switch_prob, mode=args.mixup_mode,
                label_smoothing=args.smoothing, num_classes=args.nb_classes)
            criterion = SoftTargetCrossEntropy()
            print(f"current epoch: {epoch}, reset option to supervised learning")
            torch.cuda.empty_cache()
        # criterion = criterion_mix
        if args.mtl is not None:
            if args.mtl == "autol":
                train_stats = train_one_epoch_atl_lambda(
                    model, criterion, data_loader_train, data_loader_val, autol,
                    optimizer, meta_optimizer, device, epoch, loss_scaler,
                    args.clip_grad, mixup_fn, aggregator=aggregator,
                    log_writer=log_writer,
                    args=args
                )
            else:
                train_stats = train_one_epoch_mtl(
                    model, criterion, data_loader_train,
                    optimizer, device, epoch, loss_scaler_mtl,
                    args.clip_grad, mixup_fn, aggregator=aggregator,
                    log_writer=log_writer,
                    args=args
                )
        else:
            train_stats = train_one_epoch(
                model, criterion, data_loader_train,
                optimizer, device, epoch, loss_scaler,
                args.clip_grad, mixup_fn,
                log_writer=log_writer,
                args=args
            )

        if args.output_dir:
            Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        test_stats = evaluate(data_loader_val, model_without_ddp, device, args)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        if test_stats["acc1"] > max_accuracy:
            misc.save_best_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch)
        max_accuracy = max(max_accuracy, test_stats["acc1"])
        max_accuracy_top5 = max(max_accuracy_top5, test_stats["acc5"])
        print(f'Max accuracy: {max_accuracy:.2f}%')

        if log_writer is not None:
            log_writer.add_scalar('perf/test_acc1', test_stats['acc1'], epoch)
            log_writer.add_scalar('perf/test_acc5', test_stats['acc5'], epoch)
            log_writer.add_scalar('perf/test_loss', test_stats['testing_loss'], epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                     **{f'test_{k}': v for k, v in test_stats.items()},
                     'epoch': epoch,
                     'n_parameters': n_parameters / 1.e6}
        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
        f.write(f'Max accuracy top1: {max_accuracy:.2f}%' + "\n")
        f.write(f'Max accuracy top5: {max_accuracy_top5:.2f}%' + "\n")
        f.write('Training time {}'.format(total_time_str) + "\n")
        f.write('frozen_emb:{}'.format(args.frozen_emb) + "\n")
        f.write('seed:{}'.format(args.seed) + "\n")


if __name__ == '__main__':
    # Getting the arguments
    args = get_args_parser()
    # Parsing the arguments
    args = args.parse_args()
    if args.output_dir:
        os.makedirs(os.path.join(args.version, args.output_dir), exist_ok=True)
    # Calling the main function
    main(args)
