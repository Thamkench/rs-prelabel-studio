import colorsys
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from mmseg.structures import SegDataSample
from torchvision import transforms

from model.backbone.dinov2 import DINOv2
from model.ovcd.change_head_fdr_dino import CHead_FPN_FDR as CHead
from seg_model_sam3 import SegEarthOV3Segmentation


# =========================
# 路径配置
# =========================

IMAGE_A_PATH = "/home/wxp/dataDisksda1/Ricardo/dataset/rs_cd/内蒙古/丰镇对齐结果/切块结果/time1_patches/内蒙2020_000397.png"
IMAGE_B_PATH = "/home/wxp/dataDisksda1/Ricardo/dataset/rs_cd/内蒙古/丰镇对齐结果/切块结果/time2_patches/内蒙2021_000397.png"

OUTPUT_DIR = "./outputs/semantic_change_ZT6cls_397"
CLASSNAME_PATH = "./configs/semantic_change_ZT6cls.txt"
FEAT_CACHE_PATH = "./outputs/semantic_change_ZT6cls/cache"

CHANGE_HEAD_CKPT = "./weights/cach/best.pth"
DINO_SMALL_CKPT = "./weights/dinov2/dinov2_vits14_pretrain.pth"
DINO_BASE_CKPT = "./weights/dinov2/dinov2_vitb14_pretrain.pth"


# =========================
# 基本配置
# =========================

DEVICE = torch.device("cuda")

# 关键尺寸逻辑：
# 1. DINO_SIZE=504：给DINOv2/change_head输入，保持和官方测试脚本的crop_size=504一致。
# 2. OUT_SIZE=512：最终变化图、语义图、可视化图统一输出到512，保持和官方测试脚本F.interpolate(..., size=(512,512))一致。
DINO_SIZE = 504
OUT_SIZE = 512

SLIDE_STRIDE = 512
SLIDE_CROP = 512

PROB_THD = 0.10
ENCODER_SIZE = "base"  # small / base
DINO_FT = "frozen"
NCLASS = 2

DEBUG_SHAPES = True


# =========================
# SECOND-like：带background的六类体系
# 类别索引：
# 0 background
# 1 water
# 2 forest
# 3 low_vegetation
# 4 bare_land
# 5 impervious_surface
# 6 building
# =========================

CLASS_LINES = [
    "background",
    "water,river,lake,pond,reservoir",
    "forest,woodland,tree,trees",
    "low vegetation,grass,shrub,meadow,cropland",
    "bare land,bareland,barren,soil,sand,ground",
    "impervious surface,road,pavement,concrete,asphalt,hardscape",
    "building,roof,house",
]

CLASS_NAMES = [
    "background",
    "water",
    "forest",
    "low_vegetation",
    "bare_land",
    "impervious_surface",
    "building",
]

CLASS_COLORS = np.array(
    [
        [0, 0, 0],          # background
        [60, 150, 255],     # water
        [34, 139, 34],      # forest
        [170, 220, 110],    # low vegetation
        [210, 190, 140],    # bare land
        [140, 140, 140],    # impervious surface
        [230, 85, 60],      # building
    ],
    dtype=np.uint8,
)


TRANSFORMS = transforms.Compose([transforms.ToTensor()])

INTERMEDIATE_LAYER_IDX = {
    "small": [2, 5, 8, 11],
    "base": [2, 5, 8, 11],
    "large": [4, 11, 17, 23],
    "giant": [9, 19, 29, 39],
}


# =========================
# 基础工具函数
# =========================

def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(FEAT_CACHE_PATH, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "A"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "B"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "CM"), exist_ok=True)


def write_classname_file():
    os.makedirs(os.path.dirname(CLASSNAME_PATH), exist_ok=True)
    with open(CLASSNAME_PATH, "w", encoding="utf-8") as f:
        for idx, line in enumerate(CLASS_LINES):
            if idx:
                f.write("\n")
            f.write(line)


def load_rgb(path):
    return Image.open(path).convert("RGB")


def resize_for_dino(image):
    return image.resize((DINO_SIZE, DINO_SIZE), Image.BILINEAR)


def resize_for_output(image):
    return image.resize((OUT_SIZE, OUT_SIZE), Image.BILINEAR)


def image_to_tensor(image):
    return TRANSFORMS(image).unsqueeze(0).to(DEVICE)


def save_rgb(path, image_rgb):
    cv2.imwrite(path, cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))


def save_gray(path, gray):
    cv2.imwrite(path, gray)


def colorize_label_map(label_map):
    """
    label_map: [H, W], value in [0, len(CLASS_NAMES)-1]
    异常类别显示为黑色。
    """
    h, w = label_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    valid = (label_map >= 0) & (label_map < len(CLASS_COLORS))
    rgb[valid] = CLASS_COLORS[label_map[valid]]

    return rgb


def make_overlay(image_rgb, mask_rgb, alpha=0.45):
    image = image_rgb.astype(np.float32)
    mask = mask_rgb.astype(np.float32)

    valid = np.any(mask_rgb != 0, axis=-1, keepdims=True).astype(np.float32)
    overlay = image * (1.0 - alpha * valid) + mask * (alpha * valid)

    return np.clip(overlay, 0, 255).astype(np.uint8)


def build_data_sample(img_path, img_tensor):
    data_sample = SegDataSample()
    data_sample.set_metainfo(
        {
            "img_path": img_path,
            "ori_shape": img_tensor.shape[1:],
        }
    )
    return data_sample


def resize_label_map(label_map, out_size=OUT_SIZE):
    """
    将语义分割标签图统一到OUT_SIZE。

    支持输入：
    [H, W]
    [1, H, W]
    [1, 1, H, W]

    返回：
    [H, W]
    """
    if label_map.dim() == 4:
        label_map = label_map.squeeze(0).squeeze(0)
    elif label_map.dim() == 3:
        label_map = label_map.squeeze(0)

    if label_map.shape[-2:] == (out_size, out_size):
        return label_map.long()

    label_map = label_map.unsqueeze(0).unsqueeze(0).float()
    label_map = F.interpolate(
        label_map,
        size=(out_size, out_size),
        mode="nearest",
    )

    return label_map.squeeze(0).squeeze(0).long()


def resize_bool_mask(mask, target_size):
    """
    mask: bool tensor, shape [B, 1, H, W]
    return: bool tensor, shape [B, 1, target_h, target_w]
    """
    if mask.shape[-2:] == target_size:
        return mask.bool()

    mask = F.interpolate(mask.float(), size=target_size, mode="nearest")
    return mask.bool()


def get_cache_path():
    """
    避免不同尺寸、不同类别配置共用同一个pair_cache.pt。
    """
    a_name = os.path.splitext(os.path.basename(IMAGE_A_PATH))[0]
    b_name = os.path.splitext(os.path.basename(IMAGE_B_PATH))[0]
    cache_name = f"pair_cache_bg{len(CLASS_NAMES)}_dino{DINO_SIZE}_out{OUT_SIZE}_{a_name}_{b_name}.pt"
    return os.path.join(FEAT_CACHE_PATH, cache_name)


# =========================
# 模型相关
# =========================

def build_dino_set_finetune(dino, dino_ft):
    for name, params in dino.named_parameters():
        if dino_ft == "attention":
            if "attn.qkv.weight" in name or "pos_embed" in name:
                params.requires_grad = True
            else:
                params.requires_grad = False
        elif dino_ft == "full":
            params.requires_grad = True
        else:
            params.requires_grad = False

    return dino


def get_img_feature_dinov2(backbone, encoder_size, img_tensor):
    return backbone.get_intermediate_layers(
        img_tensor,
        INTERMEDIATE_LAYER_IDX[encoder_size],
    )


def build_seg_model():
    return SegEarthOV3Segmentation(
        type="SegEarthOV3Segmentation",
        model_type="SAM3",
        classname_path=CLASSNAME_PATH,
        prob_thd=PROB_THD,
        confidence_threshold=0.1,
        slide_stride=SLIDE_STRIDE,
        slide_crop=SLIDE_CROP,
        use_vfm=False,
        version="segearth-ov3",
        device=DEVICE,
    )


def build_dino_backbone():
    if ENCODER_SIZE == "small":
        state_dict = torch.load(DINO_SMALL_CKPT, weights_only=False)
        dino_dim = 384
    elif ENCODER_SIZE == "base":
        state_dict = torch.load(DINO_BASE_CKPT, weights_only=False)
        dino_dim = 768
    else:
        raise ValueError(f"Unsupported ENCODER_SIZE: {ENCODER_SIZE}")

    backbone = DINOv2(model_name=ENCODER_SIZE).cuda()
    backbone.load_state_dict(state_dict)
    backbone = build_dino_set_finetune(backbone, DINO_FT)
    backbone.eval()

    return backbone, dino_dim


def build_change_head(dino_dim):
    change_head = CHead(
        in_channels=dino_dim,
        hidden_dim=64,
        nclass=NCLASS,
    ).cuda()

    checkpoint = torch.load(CHANGE_HEAD_CKPT, weights_only=False)
    change_head.load_state_dict(checkpoint)
    change_head.eval()

    return change_head


# =========================
# 语义分割
# =========================

def run_full_segmentation(seg_model, img_tensor, img_path):
    torch.cuda.empty_cache()

    data_sample = build_data_sample(img_path, img_tensor)

    with torch.no_grad():
        seg_logits, seg_pred, _, _ = seg_model.predict(
            img_tensor,
            data_samples=[data_sample],
        )

    # 兼容[1,H,W]或[H,W]
    if seg_pred.dim() == 3:
        seg_pred = seg_pred.squeeze(0)

    # 统一到OUT_SIZE，避免504和512冲突。
    seg_pred = resize_label_map(seg_pred, OUT_SIZE)

    return seg_logits.float(), seg_pred


def get_class_masks(seg_pred):
    """
    带background版本：
    0是background，不参与后续变化语义约束；
    只为1~len(CLASS_NAMES)-1这些真实类别生成mask。
    """
    masks = {}

    for class_idx in range(1, len(CLASS_NAMES)):
        class_mask = (seg_pred == class_idx).unsqueeze(0)
        masks[class_idx] = class_mask.bool()

    return masks


def load_or_build_seg_cache(seg_model, img_a_tensor, img_b_tensor):
    feat_path = get_cache_path()

    if os.path.exists(feat_path):
        feats = torch.load(feat_path, weights_only=False)
        seg_pred_a = feats["seg_pred_a"].to(DEVICE)
        seg_pred_b = feats["seg_pred_b"].to(DEVICE)
        seg_logits_a = feats["seg_logits_a"].to(DEVICE)
        seg_logits_b = feats["seg_logits_b"].to(DEVICE)
    else:
        seg_logits_a, seg_pred_a = run_full_segmentation(
            seg_model,
            img_a_tensor,
            IMAGE_A_PATH,
        )
        seg_logits_b, seg_pred_b = run_full_segmentation(
            seg_model,
            img_b_tensor,
            IMAGE_B_PATH,
        )

        feats = {
            "seg_pred_a": seg_pred_a.detach().cpu(),
            "seg_pred_b": seg_pred_b.detach().cpu(),
            "seg_logits_a": seg_logits_a.detach().cpu(),
            "seg_logits_b": seg_logits_b.detach().cpu(),
        }
        torch.save(feats, feat_path)

    # 即使从缓存读取，也再次强制统一到OUT_SIZE，防止旧缓存尺寸不一致。
    seg_pred_a = resize_label_map(seg_pred_a, OUT_SIZE).to(DEVICE)
    seg_pred_b = resize_label_map(seg_pred_b, OUT_SIZE).to(DEVICE)

    class_masks_a = get_class_masks(seg_pred_a)
    class_masks_b = get_class_masks(seg_pred_b)

    return seg_logits_a, seg_pred_a, class_masks_a, seg_logits_b, seg_pred_b, class_masks_b


# =========================
# 语义变化映射
# =========================

def build_transition_table():
    transition_to_id = {}
    transition_to_color = {}
    transition_desc = {}
    transition_id = 1

    # 真实类别数量，不含background。
    valid_class_count = len(CLASS_NAMES) - 1
    total = valid_class_count * (valid_class_count - 1)

    # 从1开始，跳过background。
    for src in range(1, len(CLASS_NAMES)):
        for dst in range(1, len(CLASS_NAMES)):
            if src == dst:
                continue

            hue = (transition_id - 1) / max(total, 1)
            r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 1.0)

            transition_to_id[(src, dst)] = transition_id
            transition_to_color[(src, dst)] = np.array(
                [int(r * 255), int(g * 255), int(b * 255)],
                dtype=np.uint8,
            )
            transition_desc[transition_id] = f"{CLASS_NAMES[src]} -> {CLASS_NAMES[dst]}"
            transition_id += 1

    return transition_to_id, transition_to_color, transition_desc


def build_semantic_change_maps(seg_pred_a, seg_pred_b, binary_change_mask):
    transition_to_id, transition_to_color, transition_desc = build_transition_table()

    seg_pred_a = resize_label_map(seg_pred_a, OUT_SIZE)
    seg_pred_b = resize_label_map(seg_pred_b, OUT_SIZE)

    seg_a_np = seg_pred_a.detach().cpu().numpy().astype(np.uint8)
    seg_b_np = seg_pred_b.detach().cpu().numpy().astype(np.uint8)

    binary_change_np = binary_change_mask.detach().cpu().numpy().astype(bool)

    # 只有两期都不是background，并且类别不同，才算语义变化候选。
    valid_semantic = (seg_a_np > 0) & (seg_b_np > 0) & (seg_a_np != seg_b_np)
    semantic_change_mask = binary_change_np & valid_semantic

    transition_id_map = np.zeros_like(seg_a_np, dtype=np.uint8)
    transition_rgb = np.zeros((seg_a_np.shape[0], seg_a_np.shape[1], 3), dtype=np.uint8)
    transition_counts = []

    for (src, dst), tid in transition_to_id.items():
        mask = semantic_change_mask & (seg_a_np == src) & (seg_b_np == dst)
        count = int(mask.sum())

        if count == 0:
            continue

        transition_id_map[mask] = tid
        transition_rgb[mask] = transition_to_color[(src, dst)]
        transition_counts.append((tid, transition_desc[tid], count))

    transition_counts.sort(key=lambda item: item[2], reverse=True)

    return semantic_change_mask, transition_id_map, transition_rgb, transition_counts, transition_desc


# =========================
# 推理
# =========================

def prepare_inputs():
    raw_a = load_rgb(IMAGE_A_PATH)
    raw_b = load_rgb(IMAGE_B_PATH)

    # 504：给DINO/change_head。
    image_a_dino = resize_for_dino(raw_a)
    image_b_dino = resize_for_dino(raw_b)

    # 512：给保存和overlay。
    image_a_out = resize_for_output(raw_a)
    image_b_out = resize_for_output(raw_b)

    img_a_np = np.array(image_a_out)
    img_b_np = np.array(image_b_out)

    img_a_tensor = image_to_tensor(image_a_dino)
    img_b_tensor = image_to_tensor(image_b_dino)

    return img_a_np, img_b_np, img_a_tensor, img_b_tensor


def infer_binary_change(change_head, backbone_dino, img_a_tensor, img_b_tensor, class_masks_a, class_masks_b):
    sam_enc_feats_a = get_img_feature_dinov2(
        backbone_dino,
        ENCODER_SIZE,
        img_a_tensor,
    )
    sam_enc_feats_b = get_img_feature_dinov2(
        backbone_dino,
        ENCODER_SIZE,
        img_b_tensor,
    )

    with torch.no_grad():
        output, _, _, _, _, _ = change_head(sam_enc_feats_a, sam_enc_feats_b)

        # 关键：这里不要插值到DINO_SIZE=504，而是插值到OUT_SIZE=512。
        output = F.interpolate(
            output,
            size=(OUT_SIZE, OUT_SIZE),
            mode="bilinear",
            align_corners=True,
        )

    pred = torch.argmax(output, dim=1, keepdim=True)

    pred_mask_a = torch.zeros_like(pred, dtype=torch.bool)
    pred_mask_b = torch.zeros_like(pred, dtype=torch.bool)

    target_size = pred.shape[-2:]

    # 带background版本：跳过0，只用1~6真实地物类别约束变化区域。
    for class_idx in range(1, len(CLASS_NAMES)):
        mask_a = class_masks_a[class_idx].unsqueeze(1).to(DEVICE)
        mask_b = class_masks_b[class_idx].unsqueeze(1).to(DEVICE)

        mask_a = resize_bool_mask(mask_a, target_size)
        mask_b = resize_bool_mask(mask_b, target_size)

        pred_mask_a |= mask_a
        pred_mask_b |= mask_b

    if DEBUG_SHAPES:
        print("[DEBUG] img_a_tensor:", tuple(img_a_tensor.shape))
        print("[DEBUG] img_b_tensor:", tuple(img_b_tensor.shape))
        print("[DEBUG] change output:", tuple(output.shape))
        print("[DEBUG] pred:", tuple(pred.shape))
        print("[DEBUG] class_masks_a[1]:", tuple(class_masks_a[1].shape))
        print("[DEBUG] class_masks_b[1]:", tuple(class_masks_b[1].shape))
        print("[DEBUG] pred_mask_a:", tuple(pred_mask_a.shape))
        print("[DEBUG] pred_mask_b:", tuple(pred_mask_b.shape))

    pred_a = pred.bool() & pred_mask_a
    pred_b = pred.bool() & pred_mask_b
    pred = ((pred_a | pred_b) > 0).to(torch.uint8)

    return pred.squeeze(0).squeeze(0), output


# =========================
# 保存结果
# =========================

def save_class_masks(class_masks, prefix):
    for class_idx, mask in class_masks.items():
        mask_np = torch.where(mask.squeeze(0), 255, 0).detach().cpu().numpy().astype(np.uint8)
        filename = f"pred_mask_{CLASS_NAMES[class_idx]}.png"
        save_gray(os.path.join(OUTPUT_DIR, prefix, filename), mask_np)


def save_summary(transition_counts, transition_desc, binary_change_mask, semantic_change_mask):
    summary_path = os.path.join(OUTPUT_DIR, "CM", "semantic_change_summary.txt")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"image_A: {IMAGE_A_PATH}\n")
        f.write(f"image_B: {IMAGE_B_PATH}\n")
        f.write(f"dino_size: {DINO_SIZE}\n")
        f.write(f"out_size: {OUT_SIZE}\n")
        f.write(f"encoder_size: {ENCODER_SIZE}\n")
        f.write(f"change_head_ckpt: {CHANGE_HEAD_CKPT}\n")
        f.write(f"cache_path: {get_cache_path()}\n")
        f.write("\n")

        f.write("classes:\n")
        for idx, name in enumerate(CLASS_NAMES):
            f.write(f"  {idx}: {name}\n")
        f.write("\n")

        f.write(f"binary_changed_pixels: {int(binary_change_mask.sum())}\n")
        f.write(f"semantic_changed_pixels: {int(semantic_change_mask.sum())}\n")
        f.write(f"total_pixels: {semantic_change_mask.size}\n")
        f.write("\n")

        f.write("transition_legend:\n")
        for tid in sorted(transition_desc):
            f.write(f"  {tid}: {transition_desc[tid]}\n")
        f.write("\n")

        f.write("observed_transitions:\n")
        if transition_counts:
            for tid, desc, count in transition_counts:
                f.write(f"  {tid}: {desc}, pixels={count}\n")
        else:
            f.write("  none\n")


def save_outputs(
    img_a_np,
    img_b_np,
    seg_pred_a,
    seg_pred_b,
    class_masks_a,
    class_masks_b,
    binary_change_mask,
    transition_id_map,
    transition_rgb,
    transition_counts,
    transition_desc,
):
    seg_pred_a = resize_label_map(seg_pred_a, OUT_SIZE)
    seg_pred_b = resize_label_map(seg_pred_b, OUT_SIZE)

    seg_a_np = seg_pred_a.detach().cpu().numpy().astype(np.uint8)
    seg_b_np = seg_pred_b.detach().cpu().numpy().astype(np.uint8)

    binary_change_u8 = binary_change_mask.detach().cpu().numpy().astype(np.uint8) * 255

    seg_a_rgb = colorize_label_map(seg_a_np)
    seg_b_rgb = colorize_label_map(seg_b_np)

    save_class_masks(class_masks_a, "A")
    save_class_masks(class_masks_b, "B")

    save_rgb(os.path.join(OUTPUT_DIR, "A", "seg_A_color.png"), seg_a_rgb)
    save_rgb(os.path.join(OUTPUT_DIR, "B", "seg_B_color.png"), seg_b_rgb)

    save_gray(os.path.join(OUTPUT_DIR, "A", "seg_A_label.png"), seg_a_np)
    save_gray(os.path.join(OUTPUT_DIR, "B", "seg_B_label.png"), seg_b_np)

    save_rgb(os.path.join(OUTPUT_DIR, "A", "seg_A_overlay.png"), make_overlay(img_a_np, seg_a_rgb))
    save_rgb(os.path.join(OUTPUT_DIR, "B", "seg_B_overlay.png"), make_overlay(img_b_np, seg_b_rgb))

    save_gray(os.path.join(OUTPUT_DIR, "CM", "binary_change_mask.png"), binary_change_u8)
    save_gray(os.path.join(OUTPUT_DIR, "CM", "semantic_change_id.png"), transition_id_map)
    save_rgb(os.path.join(OUTPUT_DIR, "CM", "semantic_change_color.png"), transition_rgb)

    save_rgb(
        os.path.join(OUTPUT_DIR, "CM", "semantic_change_overlay_A.png"),
        make_overlay(img_a_np, transition_rgb),
    )
    save_rgb(
        os.path.join(OUTPUT_DIR, "CM", "semantic_change_overlay_B.png"),
        make_overlay(img_b_np, transition_rgb),
    )

    save_summary(
        transition_counts=transition_counts,
        transition_desc=transition_desc,
        binary_change_mask=binary_change_mask.detach().cpu().numpy(),
        semantic_change_mask=(transition_id_map > 0),
    )


# =========================
# 主函数
# =========================

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script.")

    ensure_dirs()
    write_classname_file()

    img_a_np, img_b_np, img_a_tensor, img_b_tensor = prepare_inputs()

    seg_model = build_seg_model()
    backbone_dino, dino_dim = build_dino_backbone()
    change_head = build_change_head(dino_dim)

    (
        _seg_logits_a,
        seg_pred_a,
        class_masks_a,
        _seg_logits_b,
        seg_pred_b,
        class_masks_b,
    ) = load_or_build_seg_cache(seg_model, img_a_tensor, img_b_tensor)

    binary_change_mask, _change_logits = infer_binary_change(
        change_head=change_head,
        backbone_dino=backbone_dino,
        img_a_tensor=img_a_tensor,
        img_b_tensor=img_b_tensor,
        class_masks_a=class_masks_a,
        class_masks_b=class_masks_b,
    )

    (
        _semantic_change_mask,
        transition_id_map,
        transition_rgb,
        transition_counts,
        transition_desc,
    ) = build_semantic_change_maps(
        seg_pred_a,
        seg_pred_b,
        binary_change_mask,
    )

    save_outputs(
        img_a_np=img_a_np,
        img_b_np=img_b_np,
        seg_pred_a=seg_pred_a,
        seg_pred_b=seg_pred_b,
        class_masks_a=class_masks_a,
        class_masks_b=class_masks_b,
        binary_change_mask=binary_change_mask,
        transition_id_map=transition_id_map,
        transition_rgb=transition_rgb,
        transition_counts=transition_counts,
        transition_desc=transition_desc,
    )

    print(f"Saved results to: {OUTPUT_DIR}")
    print(f"Cache path: {get_cache_path()}")


if __name__ == "__main__":
    main()
