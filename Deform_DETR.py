import torch
import torch.nn as nn
import torch.nn.functional as F
from models.deformable_transformer import DeformableTransformer
from models.position_encoding import build_position_encoding
import copy, math
from util import box_ops
from util.misc import NestedTensor, nested_tensor_from_tensor_list, accuracy, get_world_size, interpolate, is_dist_avail_and_initialized, inverse_sigmoid
from models.backbone import build_backbone
from models.matcher import build_matcher
from models.segmentation import DETRsegm, PostProcessPanoptic, PostProcessSegm, dice_loss, sigmoid_focal_loss
from models.deformable_transformer import build_deforamble_transformer


class MLP(nn.Module):
    """Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)  # 除最後一層外都接relu
        return x


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


class DetectionHead(nn.Module):
    """
    My stupid detection head implementation, mostly from deformable_detr.py
    私自修改num class_embed=2，一個給encoder一個給decoder
    私自取消特徵投影，因為FPN做過了
    註解掉deformable_transformer中的detach，因為有不當取消梯度的疑慮
    """

    def __init__(self, two_stage=True, with_box_refine=True):
        super().__init__()
        self.transformer = DeformableTransformer(
            d_model=768,  # TODO: 因build_position_encoding有bug，目前只能768
            nhead=8,
            num_encoder_layers=3,  # encoder
            num_decoder_layers=3,  # decoder
            dim_feedforward=1024,
            dropout=0.1,  # 我討厭dropout所以設0.0
            activation="relu",
            return_intermediate_dec=False,
            num_feature_levels=3,  # 目前採32,16,8三種尺度
            dec_n_points=4,
            enc_n_points=4,
            two_stage=two_stage,  # 改成True
            two_stage_num_proposals=100,
        ).to("cuda")
        self.hidden_dim = self.transformer.d_model
        if not two_stage:
            self.query_embed = nn.Embedding(100, self.hidden_dim * 2)
        self.num_classes = 2
        self.two_stage = two_stage
        self.aux_loss = False  # 因為bug所以無用
        self.class_embed = nn.Linear(self.hidden_dim, self.num_classes)  # 2類，前景背景
        self.bbox_embed = MLP(self.hidden_dim, self.hidden_dim, 6, 3)  # 6=>dim, 3=>num_layer

        # TODO: deformable detr在這裡放了conv來投影特徵，但我想我應該不需要(?)

        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        self.class_embed.bias.data = torch.ones(self.num_classes) * bias_value
        nn.init.constant_(self.bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(self.bbox_embed.layers[-1].bias.data, 0)

        # if two-stage, the last class_embed and bbox_embed is for region proposal generation
        num_pred = (self.transformer.decoder.num_layers + 1) if two_stage else self.transformer.decoder.num_layers
        if with_box_refine:
            self.class_embed = _get_clones(self.class_embed, 2)  # num_pred->2，一個encoder，一個decoder
            self.bbox_embed = _get_clones(self.bbox_embed, num_pred)
            nn.init.constant_(self.bbox_embed[0].layers[-1].bias.data[3:], -2.0)  # 2->3
            # hack implementation for iterative bounding box refinement
            self.transformer.decoder.bbox_embed = self.bbox_embed
        else:
            # 一定要box_refine
            # nn.init.constant_(self.bbox_embed.layers[-1].bias.data[3:], -2.0) # 2->3
            # self.class_embed = nn.ModuleList([self.class_embed for _ in range(num_pred)])
            # self.bbox_embed = nn.ModuleList([self.bbox_embed for _ in range(num_pred)])
            # self.transformer.decoder.bbox_embed = None
            pass
        if two_stage:
            # hack implementation for two-stage
            self.transformer.decoder.class_embed = self.class_embed
            for box_embed in self.bbox_embed:
                nn.init.constant_(box_embed.layers[-1].bias.data[3:], 0.0)  # 2->3

    def posi_mask(self, x):
        x_fea = []
        x_posemb = []
        masks = []
        position_enc = build_position_encoding(mode="v2", hidden_dim=self.hidden_dim)
        for lvl, fea in enumerate(x):
            if lvl >= 0:
                x_fea.append(fea)
                x_posemb.append(position_enc(fea))
                masks.append(torch.zeros((fea.shape[0], fea.shape[2], fea.shape[3], fea.shape[4]), dtype=torch.bool).cuda())

        return x_fea, masks, x_posemb

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{"pred_logits": a, "pred_boxes": b} for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]

    def forward(self, srcs):
        """
        srcs: list of different level features. e.g. (1, d_model, 32, 32, 32), (1, d_model, 16, 16, 16)...
        """
        srcs, masks, pos_embeds = self.posi_mask(srcs)

        query_embeds = None
        if not self.two_stage:
            query_embeds = self.query_embed.weight
        hs, init_reference, inter_references, enc_outputs_class, enc_outputs_coord_unact = self.transformer(srcs, masks, pos_embeds, query_embeds)  # two-stage下query_embeds=None

        #########################
        #####    有bug!!    #####
        #########################
        outputs_classes = []
        outputs_coords = []
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference = inter_references  # init_reference->inter_references，用最後的reference points
            else:
                reference = inter_references[lvl - 1]  # 有bug
            outputs_class = self.class_embed[0](hs[lvl])  # self.class_embed[lvl] -> self.class_embed[-1]
            """
            [我認為]
            bbox_embed在two-stage有num_layer+1層，0~i-1給refinement用，最後一層給encoder用
            因此decoder的輸出不必再經過一次相同的0~i-1的bbox_embed
            """
            # reference = inverse_sigmoid(reference)
            # tmp = self.bbox_embed[-1](hs[lvl])  # self.bbox_embed[lvl] -> self.bbox_embed[-1]
            # if reference.shape[-1] == 6:
            #     reference = reference.squeeze(0)  # 自己squeeze，[1,100,6]->[100,6]
            #     tmp += reference
            # else:
            #     assert reference.shape[-1] == 3  # 2->3
            #     reference = reference.squeeze(0)  # 自己squeeze，[1,100,6]->[100,6]
            #     tmp[..., :3] += reference  # 2->3
            # outputs_coord = tmp.sigmoid()
            outputs_classes.append(outputs_class)
            # outputs_coords.append(outputs_coord)
        outputs_class = torch.stack(outputs_classes)
        # outputs_coord = torch.stack(outputs_coords)
        outputs_coord = reference

        out = {"pred_logits": outputs_class, "pred_boxes": outputs_coord}
        if self.aux_loss:
            out["aux_outputs"] = self._set_aux_loss(outputs_class, outputs_coord)

        if self.two_stage:
            enc_outputs_coord = enc_outputs_coord_unact.sigmoid()
            out["enc_outputs"] = {"pred_logits": enc_outputs_class, "pred_boxes": enc_outputs_coord}
        return out


class SetCriterion(nn.Module):
    """This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """

    def __init__(self, num_classes, matcher, weight_dict, losses, focal_alpha=0.25):
        """Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            losses: list of all the losses to be applied. See get_loss for list of available losses.
            focal_alpha: alpha in Focal Loss
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.losses = losses
        self.focal_alpha = focal_alpha

    def loss_labels(self, outputs, targets, indices, num_boxes, log=True):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"]

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        target_classes_onehot = torch.zeros([src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1], dtype=src_logits.dtype, layout=src_logits.layout, device=src_logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)

        target_classes_onehot = target_classes_onehot[:, :, :-1]
        loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot, num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
        losses = {"loss_ce": loss_ce}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses["class_error"] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses

    @torch.no_grad()
    def loss_cardinality(self, outputs, targets, indices, num_boxes):
        """Compute the cardinality error, ie the absolute error in the number of predicted non-empty boxes
        This is not really a loss, it is intended for logging purposes only. It doesn't propagate gradients
        """
        pred_logits = outputs["pred_logits"]
        device = pred_logits.device
        tgt_lengths = torch.as_tensor([len(v["labels"]) for v in targets], device=device)
        # Count the number of predictions that are NOT "no-object" (which is the last class)
        card_pred = (pred_logits.argmax(-1) != pred_logits.shape[-1] - 1).sum(1)
        card_err = F.l1_loss(card_pred.float(), tgt_lengths.float())
        losses = {"cardinality_error": card_err}
        return losses

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
        targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
        The target boxes are expected in format (center_x, center_y, h, w), normalized by the image size.
        """
        assert "pred_boxes" in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none")

        losses = {}
        losses["loss_bbox"] = loss_bbox.sum() / num_boxes

        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(box_ops.box_cxcyczwhd_to_xyzxyz(src_boxes), box_ops.box_cxcyczwhd_to_xyzxyz(target_boxes)))
        losses["loss_giou"] = loss_giou.sum() / num_boxes

        # 自己加的
        losses["matched_coords"] = [src_boxes, target_boxes]

        return losses

    def loss_masks(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)

        src_masks = outputs["pred_masks"]

        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list([t["masks"] for t in targets]).decompose()
        target_masks = target_masks.to(src_masks)

        src_masks = src_masks[src_idx]
        # upsample predictions to the target size
        src_masks = interpolate(src_masks[:, None], size=target_masks.shape[-2:], mode="bilinear", align_corners=False)
        src_masks = src_masks[:, 0].flatten(1)

        target_masks = target_masks[tgt_idx].flatten(1)

        losses = {
            "loss_mask": sigmoid_focal_loss(src_masks, target_masks, num_boxes),
            "loss_dice": dice_loss(src_masks, target_masks, num_boxes),
        }
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {"labels": self.loss_labels, "cardinality": self.loss_cardinality, "boxes": self.loss_boxes, "masks": self.loss_masks}
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs" and k != "enc_outputs"}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item() # 防止出現0個bbox的情況

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            kwargs = {}
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes, **kwargs))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss == "masks":
                        # Intermediate masks losses are too costly to compute, we ignore them.
                        continue
                    kwargs = {}
                    if loss == "labels":
                        # Logging is enabled only for the last layer
                        kwargs["log"] = False
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        if "enc_outputs" in outputs:
            enc_outputs = outputs["enc_outputs"]
            bin_targets = copy.deepcopy(targets)
            for bt in bin_targets:
                bt["labels"] = torch.zeros_like(bt["labels"])
            indices = self.matcher(enc_outputs, bin_targets)
            for loss in self.losses:
                if loss == "masks":
                    # Intermediate masks losses are too costly to compute, we ignore them.
                    continue
                kwargs = {}
                if loss == "labels":
                    # Logging is enabled only for the last layer
                    kwargs["log"] = False
                l_dict = self.get_loss(loss, enc_outputs, bin_targets, indices, num_boxes, **kwargs)
                l_dict = {k + f"_enc": v for k, v in l_dict.items()}
                losses.update(l_dict)

        return losses


if __name__ == "__main__":
    d_model = 768  # TODO: 因build_position_encoding有bug，目前只能768
    # [b,c,d,h,w]
    srcs = [torch.rand(1, d_model, 32, 32, 32).to("cuda"), torch.rand(1, d_model, 16, 16, 16).to("cuda"), torch.rand(1, d_model, 8, 8, 8).to("cuda")]
    detection_head = DetectionHead().to("cuda")

    """
    dict_keys(['pred_logits', 'pred_boxes', 'aux_outputs', 'enc_outputs'])
    pred_logits: [1,100, 2]
    pred_boxes: [1,100, 6]
    aux_outputs: [], empty list
    enc_outputs: if two stage,
        {
            pred_logits: [1, seq, 2],
            pred_boxes: [1, seq, 6]
        }
    """
    out_dict = detection_head(srcs)
    print("Deform DETR Done!")

    matcher = build_matcher(set_cost_class=2, set_cost_bbox=5, set_cost_giou=2)
    weight_dict = {"loss_ce": 2, "loss_bbox": 5, "loss_giou": 2}

    losses = ["labels", "boxes", "cardinality"]
    # num_classes, matcher, weight_dict, losses, focal_alpha=0.25
    N = 9
    targets = [{"labels": torch.tensor([1]).repeat(N).to("cuda"), "boxes": torch.rand(N, 6).to("cuda")}]  # TODO: 改成多小框，無大框，大框最後自己合併
    criterion = SetCriterion(2, matcher, weight_dict, losses, focal_alpha=0.25)
    criterion.to("cuda")

    loss_dict = criterion(out_dict, targets)
    losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

    print(losses)
