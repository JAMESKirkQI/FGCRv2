import copy

import torch
import torch.nn.functional as F


# @article{liu2022auto_lambda,
#     title={Auto-Lambda: Disentangling Dynamic Task Relationships},
#     author={Liu, Shikun and James, Stephen and Davison, Andrew J and Johns, Edward},
#     journal={Transactions on Machine Learning Research},
#     year={2022}
# }

def create_task_flags(args):
    """
    Record task and its prediction dimension.
    Noise prediction is only applied in auxiliary learning.
    """
    tasks = {'CE': args.nb_classes, 'CMSR': 1, 'AE': 1}
    return tasks


class AutoLambda:
    def __init__(self, model, device, train_tasks, pri_tasks="CE", weight_init=0.1):
        self.model = model
        self.model_ = copy.deepcopy(model)
        self.meta_weights = torch.tensor([weight_init] * len(train_tasks), requires_grad=True, device=device)
        # self.meta_weights = torch.tensor([0.1, 0.9, 0.1], requires_grad=True, device=device)
        self.train_tasks = train_tasks
        self.pri_tasks = pri_tasks

    def virtual_step(self, train_x1, train_x2, train_y, alpha, model_optim, criterion, bool_masked_pos, args):
        """
        Compute unrolled network theta' (virtual step)
        """
        # forward & compute loss
        with torch.amp.autocast("cuda"):
            if args.multi_stage:
                # swin pvt svt
                loss_rec, loss_hog, loss_fgc, outputs = self.model(train_x1, train_x2, bool_masked_pos, args)
            else:
                loss_rec, loss_hog, loss_fgc, outputs = self.model(train_x1, train_x2, args)
        predicted_class, latent_vanilla, latent = outputs if isinstance(outputs, list) else [outputs, None, None]
        loss_cls = criterion(predicted_class, train_y)

        loss_fgcr = args.fgc_lambda * loss_fgc + loss_rec

        train_loss = [loss_cls, loss_fgcr, loss_hog]
        loss = sum([w * train_loss[i] for i, w in enumerate(self.meta_weights)])

        # compute gradient
        gradients = torch.autograd.grad(loss, self.model.parameters())

        # do virtual step (update gradient): theta' = theta - alpha * sum_i lambda_i * L_i(f_theta(x_i), y_i)
        with torch.no_grad():
            for weight, weight_, grad in zip(self.model.parameters(), self.model_.parameters(), gradients):
                if 'momentum' in model_optim.param_groups[0].keys():  # used in SGD with momentum
                    m = model_optim.state[weight].get('momentum_buffer', 0.) * model_optim.param_groups[0]['momentum']
                else:
                    m = 0
                weight_.copy_(weight - alpha * (m + grad + model_optim.param_groups[0]['weight_decay'] * weight))

    def unrolled_backward(self, train_x1, train_x2, train_y, val_x, val_y, alpha, model_optim, criterion, args,
                          bool_masked_pos):
        """
        Compute un-rolled loss and backward its gradients
        """

        # do virtual step (calc theta`)
        self.virtual_step(train_x1, train_x2, train_y, alpha, model_optim, criterion, bool_masked_pos, args)
        # compute validation data loss on primary tasks
        output = self.model_.forward_test(val_x, args)
        loss_cls = criterion(output, val_y)

        # compute hessian via finite difference approximation
        model_weights_ = tuple(self.model_.parameters())
        d_model = torch.autograd.grad(loss_cls, model_weights_, allow_unused=True)
        hessian = self.compute_hessian(d_model, train_x1, train_x2, train_y, criterion, bool_masked_pos, args)

        # update final gradient = - alpha * hessian
        with torch.no_grad():
            for mw, h in zip([self.meta_weights], hessian):
                mw.grad = - alpha * h

    def compute_hessian(self, d_model, train_x1, train_x2, train_y, criterion, bool_masked_pos, args):
        norm = torch.cat([w.view(-1) for w in list(d_model) if w is not None]).norm()
        eps = 0.01 / norm

        # \theta+ = \theta + eps * d_model
        with torch.no_grad():
            for p, d in zip(self.model.parameters(), d_model):
                if d is not None:
                    p += eps * d

        with torch.amp.autocast("cuda"):
            if args.multi_stage:
                # swin pvt svt
                loss_rec, loss_hog, loss_fgc, outputs = self.model(train_x1, train_x2, bool_masked_pos, args)
            else:
                # vit
                loss_rec, loss_hog, loss_fgc, outputs = self.model(train_x1, train_x2, args)
        predicted_class, _, _ = outputs if isinstance(outputs, list) else [outputs, None, None]
        loss_cls = criterion(predicted_class, train_y)
        loss_fgcr = args.fgc_lambda * loss_fgc + loss_rec
        train_loss = [loss_cls, loss_fgcr, loss_hog]
        loss = sum([w * train_loss[i] for i, w in enumerate(self.meta_weights)])
        d_weight_p = torch.autograd.grad(loss, self.meta_weights)

        # \theta- = \theta - eps * d_model
        with torch.no_grad():
            for p, d in zip(self.model.parameters(), d_model):
                if d is not None:
                    p -= 2 * eps * d
        with torch.amp.autocast("cuda"):
            if args.multi_stage:
                # swin pvt svt
                loss_rec, loss_hog, loss_fgc, outputs = self.model(train_x1, train_x2, bool_masked_pos, args)
            else:
                # vit
                loss_rec, loss_hog, loss_fgc, outputs = self.model(train_x1, train_x2, args)
        predicted_class, _, _ = outputs if isinstance(outputs, list) else [outputs, None, None]
        loss_cls = criterion(predicted_class, train_y)
        loss_fgcr = args.fgc_lambda * loss_fgc + loss_rec
        train_loss = [loss_cls, loss_fgcr, loss_hog]
        loss = sum([w * train_loss[i] for i, w in enumerate(self.meta_weights)])
        d_weight_n = torch.autograd.grad(loss, self.meta_weights)

        # recover theta
        with torch.no_grad():
            for p, d in zip(self.model.parameters(), d_model):
                if d is not None:
                    p += eps * d

        hessian = [(p - n) / (2. * eps) for p, n in zip(d_weight_p, d_weight_n)]
        return hessian
