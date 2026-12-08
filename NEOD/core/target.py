"""Converts YOLO labels into per-scale training targets."""
import torch


def build_targets(targets, outputs, anchors, strides, img_size, ratio_thres):
    """targets: (n, 6) = image_index, class, cx, cy, w, h (normalised 0-1).

    Each box goes to every anchor whose shape is close enough, in its centre cell
    and the two nearest neighbouring cells (more positives, faster learning).
    """
    result = []
    for i, p in enumerate(outputs):
        _, na, h, w, _ = p.shape
        stride, anc = strides[i], anchors[i]
        n = len(targets)
        t = targets.repeat(na, 1, 1)                                  # (na, n, 6)
        a = torch.arange(na, device=targets.device)[:, None].repeat(1, n)
        wh = t[..., 4:6] * img_size
        r = wh / anc[:, None, :]
        keep = torch.max(r, 1 / r.clamp(min=1e-9)).amax(-1) < ratio_thres
        t, a = t[keep], a[keep]

        gxy = t[:, 2:4] * img_size / stride
        gwh = t[:, 4:6] * img_size / stride
        frac = gxy % 1.0
        size = torch.tensor([w, h], device=targets.device)
        masks = [torch.ones(len(t), dtype=torch.bool, device=targets.device)]
        offsets = [(0, 0)]
        for axis in (0, 1):
            masks.append((frac[:, axis] < 0.5) & (gxy[:, axis] > 1))
            offsets.append((-1, 0) if axis == 0 else (0, -1))
            masks.append((frac[:, axis] > 0.5) & (gxy[:, axis] < size[axis] - 1))
            offsets.append((1, 0) if axis == 0 else (0, 1))

        parts = {k: [] for k in ("b", "a", "gj", "gi", "box", "cls", "anc")}
        for m, off in zip(masks, offsets):
            cell = gxy[m].long() + torch.tensor(off, device=targets.device)
            gi = cell[:, 0].clamp(0, w - 1)
            gj = cell[:, 1].clamp(0, h - 1)
            xy = gxy[m] - torch.stack((gi, gj), 1)
            parts["b"].append(t[m, 0].long())
            parts["a"].append(a[m])
            parts["gi"].append(gi)
            parts["gj"].append(gj)
            parts["box"].append(torch.cat((xy, gwh[m]), 1))          # grid units
            parts["cls"].append(t[m, 1].long())
            parts["anc"].append(anc[a[m]] / stride)
        result.append({k: torch.cat(v) for k, v in parts.items()})
    return result
