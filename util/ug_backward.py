import torch


def grad_balance(loss_cls, loss_fgcr, loss_hog, latent, latent_vanilla, theta):
    main_g = []
    main_u = []
    aux_g = []
    g_size = latent_vanilla.shape

    g_cls = torch.autograd.grad(loss_cls, latent_vanilla, retain_graph=True)[0].flatten()
    g_norm_cls = torch.norm(g_cls)
    main_g.append(g_norm_cls)
    main_u.append(g_cls / g_norm_cls)

    g_fgcr = torch.autograd.grad(loss_fgcr, latent, retain_graph=True)[0].flatten()
    aux_g.append(g_fgcr)
    g_hog = torch.autograd.grad(loss_hog, latent_vanilla, retain_graph=True)[0].flatten()
    aux_g.append(g_hog)

    main_norm = torch.norm(main_g[0])
    alpha = torch.ones(len(main_g), device=main_g[0].device)
    imtl_grad = main_g[0]
    aux_w = 1.0 - theta

    for i in range(len(aux_g)):
        lambda_w = main_norm.item() / torch.norm(aux_g[i]).item()
        theta[i] = lambda_w * aux_w[i].item()
        g_product = imtl_grad * aux_g[i]
        aux_g[i][g_product < 0] = 0.0

    for i in range(len(aux_g)):
        imtl_grad += aux_g[i] * theta.data[i].item()
    alpha = torch.cat((alpha, theta))

    return alpha.detach(), imtl_grad.reshape(g_size)


def grad_backward(losses, param_groups, lambda_w, z, alpha, imtl_grad):
    shared_params, task_params, balancer_params = None, None, None
    for pg in param_groups:
        if pg['type'] == 'backbone':
            shared_params = pg['params']
        if pg['type'] == 'head':
            task_params = pg['params']
    z.backward(imtl_grad, retain_graph=True, inputs=shared_params)
    loss = torch.sum(losses) + torch.sum(alpha)
    loss.backward(retain_graph=True, inputs=task_params)
    loss.backward(retain_graph=True, inputs=lambda_w)
