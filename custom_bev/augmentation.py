"""Training transforms in image pixels and in the public XYZ/LWH/CCW frame."""
import cv2
import numpy as np


def select_profile(cfg, name=None):
    """Resolve a training recipe without mutating presets or earlier checkpoints."""
    if name is None:
        name = cfg.get('aug_defaults', {}).get(cfg.get('task', 'det'))
    if name is None:  # Custom configs with explicit image_aug/bev_aug remain usable.
        return
    profiles = cfg.get('aug_profiles', {})
    if name not in profiles:
        raise ValueError(f'Unknown --aug-profile {name!r}. Available: {list(profiles)}')
    preset = profiles[name]
    cfg['aug_profile'] = name
    cfg['image_aug'] = preset['image']
    cfg['grid_mask'] = preset.get('grid')
    bev = dict(preset['bev']) if preset.get('bev') else None
    if bev and name != 'legacy':
        # A forward-only range would lose its labels when reflected around X=0.
        for axis, key in enumerate(('flip_x_prob', 'flip_y_prob')):
            if not np.isclose(cfg['pc_range'][axis], -cfg['pc_range'][axis + 3]):
                bev[key] = 0.
    cfg['bev_aug'] = bev


def resize_matrix(src_size, dst_size):
    sy, sx = dst_size[0] / src_size[0], dst_size[1] / src_size[1]
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


def image_view_transform(image, k, input_size, resize_range, bottom, rotate_deg, flip_prob):
    """BEVDet ordering in OpenCV pixel centers. Also return K before rotation."""
    if not (0 < resize_range[0] <= resize_range[1] and 0 <= bottom[0] <= bottom[1] <= 1
            and rotate_deg >= 0 and 0 <= flip_prob <= 1):
        raise ValueError('Invalid image-view augmentation range')
    h, w = input_size
    raw_h, raw_w = image.shape[:2]
    scale = w / raw_w * np.random.uniform(*resize_range)
    nh, nw = max(1, int(raw_h * scale)), max(1, int(raw_w * scale))
    top = int((1 - np.random.uniform(*bottom)) * nh) - h
    left = int(np.random.uniform(0, max(0, nw - w)))
    flip = np.random.random() < flip_prob
    angle = np.random.uniform(-rotate_deg, rotate_deg)

    # Resize once from the original, then crop. Short images get black padding.
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    cropped = np.zeros((h, w, 3), dtype=resized.dtype)
    y0, y1 = max(0, top), min(nh, top + h)
    x1 = min(nw, left + w)
    cropped[y0 - top:y1 - top, :x1 - left] = resized[y0:y1, left:x1]
    pixel = resize_matrix((raw_h, raw_w), (nh, nw))
    pixel[:2, 2] -= [left, top]
    if flip:
        cropped = cv2.flip(cropped, 1)
        pixel[0] *= -1
        pixel[0, 2] += w - 1
    crop_k = pixel @ k
    rotation = np.eye(3)
    rotation[:2] = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1.)
    result = cv2.warpAffine(cropped, rotation[:2], (w, h), flags=cv2.INTER_LINEAR)
    return result, rotation @ crop_k, crop_k


def photometric_distortion(image, brightness, contrast, saturation, hue, swap_channels):
    """SurroundOcc-style independent BGR / HSV distortions per view."""
    if not (brightness >= 0 and 0 < contrast[0] <= contrast[1]
            and 0 < saturation[0] <= saturation[1] and 0 <= hue <= 180):
        raise ValueError('Invalid photometric augmentation range')
    pixels = image.astype(np.float32)
    if np.random.random() < .5:
        pixels += np.random.uniform(-brightness, brightness)
    early = np.random.random() < .5
    if early and np.random.random() < .5:
        pixels *= np.random.uniform(*contrast)
    # Clamp before HSV so dark pixels cannot produce unbounded saturation.
    hsv = cv2.cvtColor(np.clip(pixels, 0., 255.), cv2.COLOR_BGR2HSV)
    if np.random.random() < .5:
        hsv[..., 1] *= np.random.uniform(*saturation)
    if np.random.random() < .5:
        hsv[..., 0] = (hsv[..., 0] + np.random.uniform(-hue, hue)) % 360.
    pixels = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if not early and np.random.random() < .5:
        pixels *= np.random.uniform(*contrast)
    if swap_channels and np.random.random() < .5:
        pixels = pixels[..., np.random.permutation(3)]
    return np.ascontiguousarray(np.clip(pixels, 0., 255.))


def grid_visibility(input_size, prob, ratio):
    """GridMask mode 1. True marks retained pixels, shared within one rig."""
    if not (0 <= prob <= 1 and 0 < ratio < 1):
        raise ValueError('Invalid GridMask probability or ratio')
    if np.random.random() >= prob:
        return None
    h, w = input_size
    period = np.random.randint(2, h)
    band = min(period - 1, max(1, int(period * ratio + .5)))
    y, x = np.random.randint(period, size=2)
    rows = (np.arange(h) - y) % period < band
    cols = (np.arange(w) - x) % period < band
    return rows[:, None] | cols[None, :]


def augment_image(image, k, zoom, rotate_deg, flip_prob, brightness, contrast):
    """Zoom/crop, rotate, mirror and jitter a resized BGR image. Update K in pixels."""
    if not (zoom >= 1. and rotate_deg >= 0 and 0 <= flip_prob <= 1
            and brightness >= 0 and 0 <= contrast <= 1):
        raise ValueError('Invalid image augmentation range')
    h, w = image.shape[:2]
    scale = np.random.uniform(1., zoom)
    angle = np.random.uniform(-rotate_deg, rotate_deg)
    affine = np.eye(3)
    affine[:2] = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, scale)
    affine[:2, 2] += np.random.uniform(-.5, .5, 2) * (scale - 1.) * [w, h]
    if np.random.random() < flip_prob:
        affine[0] *= -1
        affine[0, 2] += w - 1
    image = cv2.warpAffine(image, affine[:2], (w, h), flags=cv2.INTER_LINEAR,
                           borderValue=(104, 116, 124))
    gain = np.random.uniform(1. - contrast, 1. + contrast)
    delta = np.random.uniform(-brightness, brightness)
    image = np.clip((image.astype(np.float32) - 128.) * gain + 128. + delta, 0., 255.)
    return image, affine @ k


def bev_matrix(angle_deg, scale, flip_x, flip_y):
    """One origin-preserving similarity transform shared by every view and target."""
    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    matrix = np.eye(4)
    matrix[:3, :3] = scale * np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    if flip_x:
        matrix[0] *= -1
    if flip_y:
        matrix[1] *= -1
    return matrix


def sample_bev(rotate_deg, scale, flip_x_prob, flip_y_prob):
    if not (rotate_deg >= 0 and 0 < scale[0] <= scale[1]
            and 0 <= flip_x_prob <= 1 and 0 <= flip_y_prob <= 1):
        raise ValueError('Invalid BEV augmentation range')
    return bev_matrix(np.random.uniform(-rotate_deg, rotate_deg), np.random.uniform(*scale),
                      np.random.random() < flip_x_prob, np.random.random() < flip_y_prob)


def transform_points(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def transform_boxes(boxes, matrix):
    result = boxes.copy()
    result[:, :3] = transform_points(boxes[:, :3], matrix)
    result[:, 3:6] *= np.linalg.norm(matrix[:3, 0])
    # Transform the heading vector, including reflections. Unknown yaw/velocity stay NaN.
    direction = np.stack((np.cos(boxes[:, 6]), np.sin(boxes[:, 6])), axis=1)
    direction = direction @ matrix[:2, :2].T
    result[:, 6] = np.arctan2(direction[:, 1], direction[:, 0])
    result[:, 7:9] = boxes[:, 7:9] @ matrix[:2, :2].T
    return result
