import model_fgcr
import transformer_models.models_fgcr_cvt as fgcr_cvt
import transformer_models.models_fgcr_swin as fgcr_swin
import transformer_models.models_fgcr_pvt as fgcr_pvt
import transformer_models.models_fgcr_cait as fgcr_cait
import transformer_models.models_fgcr_svt as fgcr_svt


def create_model(args):
    if "cvt" in args.model:
        print("cvt is activated!")
        models = fgcr_cvt
        model = models.__dict__[args.model](
            image_size=args.input_size,
            views=args.views,
            num_classes=args.nb_classes,
            pixels_per_cell=args.pixels_per_cell,
            FGCRv2=args.FGCRv2
        )
    elif "cait" in args.model:
        print("cait is activated!")
        models = fgcr_cait
        model = models.__dict__[args.model](
            img_size=args.input_size,
            views=args.views,
            num_classes=args.nb_classes,
            pixels_per_cell=args.pixels_per_cell,
            FGCRv2=args.FGCRv2
        )
    elif "swin" in args.model:
        print("swin is activated!")
        models = fgcr_swin
        model = models.__dict__[args.model](
            vis_mask_ratio=args.vis_mask_ratio,
            views=args.views,
            num_classes=args.nb_classes,
            pixels_per_cell=args.pixels_per_cell,
            FGCRv2=args.FGCRv2
        )
    elif "pvt" in args.model:
        print("pvt is activated!")
        models = fgcr_pvt
        model = models.__dict__[args.model](
            vis_mask_ratio=args.vis_mask_ratio,
            views=args.views,
            num_classes=args.nb_classes,
            pixels_per_cell=args.pixels_per_cell,
            FGCRv2=args.FGCRv2
        )
    elif "svt" in args.model:
        print("svt is activated!")
        models = fgcr_svt
        model = models.__dict__[args.model](
            vis_mask_ratio=args.vis_mask_ratio,
            views=args.views,
            num_classes=args.nb_classes,
            pixels_per_cell=args.pixels_per_cell,
            FGCRv2=args.FGCRv2
        )
    else:
        print("vit is activated!")
        models = model_fgcr
        model = models.__dict__[args.model](
            patch_size=args.patch_size,
            img_size=args.input_size,
            num_classes=args.nb_classes,
            norm_pix_loss=args.norm_pix_loss,
            frozen_emb=args.frozen_emb,
            drop_rate=args.drop_path,
            pixels_per_cell=args.pixels_per_cell,
            views=args.views,
            FGCRv2=args.FGCRv2
        )
    return model
